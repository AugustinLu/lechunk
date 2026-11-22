"""Standalone reproducer for two stream-safety problems in FlashTP 0.1.x (SNU-ARC/flashTP), without SevenNet.

Problem 1: every FlashTP kernel is launched with <<<grid, block, smem>>>, i.e. on the legacy default stream, not on
           PyTorch's current stream.
Problem 2: before each launch, the per-instance path and Clebsch-Gordan tables are copied into __constant__ memory
           with cudaMemcpyToSymbol (legacy default stream). The __constant__ arrays are shared by every FlashTP
           instance (every layer), so whichever instance copied last decides what any later launch reads.

Each test runs in its own process (a crash cannot hide the other results) and prints one RESULT line.
  eager       default stream, no graph: FlashTP vs e3nn (control: should agree to float32 rounding)
  sidestream  same call under `with torch.cuda.stream(s)`, after a 0.2 s GPU busy-wait queued on s
  graph1      one layer captured in a CUDA graph, replayed with new inputs (forward and d/dx)
  graph2      two layers (same shapes, in2 irreps in a different order) captured in one graph, replayed
  hostblock   does a FlashTP call block the CPU while the GPU is still busy?
  compile     torch.compile(mode="reduce-overhead"), which uses CUDA graphs internally
  device      (needs 2 GPUs) module and inputs on cuda:1 while the current device is cuda:0
usage: python test_streams.py [all [--strict]|eager|sidestream|graph1|graph2|hostblock|compile|device]
FlashTP is imported from PYTHONPATH or the environment, so the same script checks a stock and a patched build.
"""
import json
import math, os, random, subprocess, sys, time

TESTS = ['eager', 'sidestream', 'graph1', 'graph2', 'hostblock', 'compile', 'device']
N_NODE, K_NEIGH = 256, 32          # 8,192 edges, grouped by destination as in FlashTP's own example
SLEEP_CYCLES = 500_000_000         # torch.cuda._sleep: about 0.2 s on a 2-3 GHz GPU


def emit(test, **kw):
    print('RESULT ' + json.dumps(dict(test=test, **kw)), flush=True)


def setup(dev='cuda'):
    import torch, e3nn.o3 as o3, flashTP_e3nn
    torch.manual_seed(0); random.seed(0)

    def layer(in2):
        irr1, irr2 = o3.Irreps('32x0e+32x1o'), o3.Irreps(in2)
        out, ins = [], []
        for i1, (m1, ir1) in enumerate(irr1):
            for i2, (_, ir2) in enumerate(irr2):
                for ir in ir1 * ir2:
                    if ir.l <= 2:
                        out.append((m1, ir)); ins.append((i1, i2, len(out) - 1, 'uvu', True))
        irro = o3.Irreps(out)
        ref = o3.TensorProduct(irr1, irr2, irro, ins, shared_weights=False, internal_weights=False).to(dev)
        ftp = flashTP_e3nn.uvu_TP(irr1, irr2, irro, ins, device=dev, dtype=torch.float32)
        return dict(ref=ref, ftp=ftp, d1=irr1.dim, d2=irr2.dim, do=irro.dim, nw=ref.weight_numel)

    A, B = layer('1x0e+1x1o+1x2e'), layer('1x2e+1x1o+1x0e')
    src, dst = [], []
    for i in range(N_NODE):
        for _ in range(K_NEIGH):
            j = i
            while j == i:
                j = random.randint(0, N_NODE - 1)
            src.append(j); dst.append(i)
    src = torch.tensor(src, dtype=torch.int32, device=dev)
    dst = torch.tensor(dst, dtype=torch.int32, device=dev)
    return torch, flashTP_e3nn, A, B, src, dst


def make_inputs(torch, L, n_edge, seed, dev='cuda'):
    g = torch.Generator(device=dev).manual_seed(seed)
    return (torch.randn(N_NODE, L['d1'], generator=g, device=dev),
            torch.randn(n_edge, L['d2'], generator=g, device=dev),
            torch.randn(n_edge, L['nw'], generator=g, device=dev))


def reference(torch, L, x, sh, w, src, dst):
    y = L['ref'](x[src.long()], sh, w)
    return torch.zeros(N_NODE, L['do'], device=x.device).index_add_(0, dst.long(), y)


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def run(test):
    if test == 'device':
        import torch
        if torch.cuda.device_count() < 2:
            return emit(test, skipped='needs 2 GPUs')
        torch.cuda.set_device(0)
        torch_, ftp_mod, A, B, src, dst = setup('cuda:1')
        x, s_, w = make_inputs(torch, A, src.numel(), 2, 'cuda:1')
        out = A['ftp'](x, s_, w, src, dst); torch.cuda.synchronize(1)
        return emit(test, gpu=torch.cuda.get_device_name(1), current_device=torch.cuda.current_device(),
                    relerr=rel(out, reference(torch, A, x, s_, w, src, dst)))
    torch, ftp_mod, A, B, src, dst = setup()
    E = src.numel()
    env = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
               flashTP=os.path.dirname(ftp_mod.__file__))
    fA = lambda x, sh, w: A['ftp'](x, sh, w, src, dst)
    fB = lambda x, sh, w: B['ftp'](x, sh, w, src, dst)
    x1, s1, w1 = make_inputs(torch, A, E, 1)
    x2, s2, w2 = make_inputs(torch, A, E, 2)
    refA1, refA2 = reference(torch, A, x1, s1, w1, src, dst), reference(torch, A, x2, s2, w2, src, dst)
    refB2 = reference(torch, B, x2, s2, w2, src, dst)
    for _ in range(3):                              # warm-up (also loads the kernels)
        fA(x1, s1, w1); fB(x1, s1, w1)
    torch.cuda.synchronize()

    if test == 'eager':
        xg = x2.clone().requires_grad_()
        c = torch.randn(N_NODE, A['do'], device='cuda')
        gx = torch.autograd.grad((fA(xg, s2, w2) * c).sum(), xg)[0]
        xr = x2.clone().requires_grad_()
        gx_ref = torch.autograd.grad((reference(torch, A, xr, s2, w2, src, dst) * c).sum(), xr)[0]
        emit(test, **env, relerr_A=rel(fA(x2, s2, w2), refA2), relerr_B=rel(fB(x2, s2, w2), refB2),
             relerr_dA_dx=rel(gx, gx_ref), layers_differ=rel(refA2, refB2))

    elif test == 'sidestream':
        xs = torch.zeros_like(x2); torch.cuda.synchronize()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            torch.cuda._sleep(SLEEP_CYCLES)         # the caller's stream is busy for ~0.2 s ...
            xs.copy_(x2)                            # ... then writes the input ...
            out = fA(xs, s2, w2)                    # ... then calls FlashTP on the same stream
        torch.cuda.synchronize()
        emit(test, **env, relerr=rel(out, refA2), max_abs_out=float(out.abs().max()),
             max_abs_ref=float(refA2.abs().max()))

    elif test in ('graph1', 'graph2'):
        xs, ss, ws = x1.clone(), s1.clone(), w1.clone()
        c = torch.randn(N_NODE, A['do'], device='cuda')
        xs_g = xs.clone().requires_grad_() if test == 'graph1' else None

        def step():
            if test == 'graph1':
                o = fA(xs_g, ss, ws)
                return o.detach(), torch.autograd.grad((o * c).sum(), xs_g)[0]
            return fA(xs, ss, ws), fB(xs, ss, ws)

        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):               # warm-up on a side stream, as the PyTorch docs prescribe
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            o1, o2 = step()
        xs.copy_(x2); ss.copy_(s2); ws.copy_(w2)    # new inputs, then replay
        if xs_g is not None:
            with torch.no_grad():
                xs_g.copy_(x2)
        g.replay(); torch.cuda.synchronize()
        if test == 'graph1':
            xr = x2.clone().requires_grad_()
            gx_ref = torch.autograd.grad((reference(torch, A, xr, s2, w2, src, dst) * c).sum(), xr)[0]
            emit(test, **env, relerr_out=rel(o1, refA2), relerr_dout_dx=rel(o2, gx_ref),
                 max_abs_out=float(o1.abs().max()), relerr_vs_capture_inputs=rel(o1, refA1))
        else:
            emit(test, **env, relerr_layerA=rel(o1, refA2), relerr_layerB=rel(o2, refB2))

    elif test == 'hostblock':
        t = time.perf_counter(); torch.cuda._sleep(SLEEP_CYCLES); torch.cuda.synchronize()
        sleep_ms = 1e3 * (time.perf_counter() - t)
        res = {}
        for name, f in (('flashtp', lambda: fA(x2, s2, w2)), ('e3nn', lambda: reference(torch, A, x2, s2, w2, src, dst))):
            torch.cuda.synchronize(); torch.cuda._sleep(SLEEP_CYCLES)
            t = time.perf_counter(); f(); res[name + '_call_ms_while_gpu_busy'] = 1e3 * (time.perf_counter() - t)
            torch.cuda.synchronize()
        emit(test, **env, gpu_busy_ms=sleep_ms, **res)

    elif test == 'compile':
        f = torch.compile(lambda x, sh, w: A['ftp'](x, sh, w, src, dst), mode='reduce-overhead')
        for _ in range(3):
            f(x1, s1, w1)
        o = f(x2, s2, w2).clone(); torch.cuda.synchronize()
        emit(test, **env, relerr=rel(o, refA2), max_abs_out=float(o.abs().max()))


def main():
    """`all` reports every test (stock FlashTP is expected to fail several: this is the reproducer). `all --strict`
    exits with status 1 if any test failed to run, exited with an error, or has an error against e3nn above 1e-5
    or not finite (skipped tests pass)."""
    args = [a for a in sys.argv[1:] if a != '--strict']
    test = args[0] if args else 'all'
    if test != 'all':
        return run(test)
    bad = []
    for t in TESTS:
        try:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), t], capture_output=True, text=True,
                               timeout=900)
            lines = [l for l in p.stdout.splitlines() if l.startswith('RESULT ')]
            if lines:
                print(lines[-1], flush=True)
                d = json.loads(lines[-1][7:])
                errs = {k: v for k, v in d.items() if k.startswith('relerr') and k != 'relerr_vs_capture_inputs'}
                # NaN or a non-number fails (NaN > 1e-5 is False); so does a child that printed a result and then
                # exited with an error
                nonfinite = any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in errs.values())
                if d.get('failed') or nonfinite or any(v > 1e-5 for v in errs.values() if not nonfinite) \
                        or p.returncode != 0:
                    bad.append(t)
            else:
                err = [l for l in p.stderr.splitlines() if l.strip()]
                emit(t, failed=True, returncode=p.returncode, last_error=' | '.join(err[-3:])[-600:])
                bad.append(t)
        except subprocess.TimeoutExpired:
            emit(t, failed=True, last_error='timeout 900 s')
            bad.append(t)
    print(f'{len(bad)} test(s) failed or above 1e-5: {bad}', flush=True)
    if '--strict' in sys.argv and bad:
        sys.exit(1)


if __name__ == '__main__':
    main()
