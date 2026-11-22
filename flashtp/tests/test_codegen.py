"""Tests of the generated kernels (flashTP_e3nn.codegen) against e3nn, on one GPU.

  * flashtp_gen::tp through GeneratedUvuTP: output, first derivatives (in1, in2, weights) and second derivatives
    (a force-loss-like double backward, including the derivative with respect to the output cotangent, which force
    training uses), against e3nn's TensorProduct + index_add_ in float64, for several irreps (l up to 3, 32 and 64
    channels), random graphs with unsorted and sorted destinations;
  * TorchScript: torch.jit.script(GeneratedUvuTP) gives the eager result;
  * channel counts that are not multiples of 32 and run lengths outside 1-64 are refused (ValueError), calls with
    wrong shapes raise, and FLASHTP_GEN_CHECK_INDICES=1 refuses out-of-range edge indices;
  * flashtp_gen::radial_tp against tp(x, y, s * h @ W): output and gradients for x, y, h, W, chunk sizes from 1 edge
    to all edges, with and without the W gradient requested; an empty edge list (forward and backward); refusal of
    a second derivative;
  * flashtp_gen::radial_mlp_tp (whole radial network per chunk) against tp(x, y, e3nn FullyConnectedNet(basis)),
    and against a float64 e3nn reference for a network with non-power-of-two constants, unsorted destinations,
    partial gradient requests and an empty edge list; flashtp_gen::radial_mlp_tp_out (output limited to the local
    rows of a parallel model) against radial_mlp_tp cut to those rows; the one-chunk fallback of radial_mlp_tp against
    the same call with the fallback off;
  * the register-cache-off and single-kernel code paths (cache_k=0, split=True/False) against e3nn.
Run: python tests/test_codegen.py   (or pytest tests/test_codegen.py). Exit status 1 on any failure."""
import functools
import math
import os
import subprocess
import sys

import torch
from e3nn import o3

from flashTP_e3nn import codegen

DEV = 'cuda'
CASES = [  # (irreps in1, irreps in2, filter lmax of outputs, N, E)
    ('32x0e+32x1o', '1x0e+1x1o+1x2e', 2, 64, 1000),
    ('64x0e+32x1o+32x2e', '1x0e+1x1o+1x2e+1x3o', 3, 50, 900),
    ('32x0e+32x1o+32x2e+32x3o', '1x0e+1x1o+1x2e+1x3o', 3, 40, 700),
]


def uvu(i1, i2, lmax):
    """SevenNet-style uvu instructions: every in1 x in2 -> out irrep with l <= lmax; outputs sorted and the
    instructions remapped, as SevenNet's convolution does."""
    i1, i2 = o3.Irreps(i1), o3.Irreps(i2)
    outs, ins = [], []
    for a, (m1, r1) in enumerate(i1):
        for b, (_, r2) in enumerate(i2):
            for r in r1 * r2:
                if r.l <= lmax:
                    ins.append((a, b, len(outs), 'uvu', True)); outs.append((m1, r))
    io, perm, _ = o3.Irreps(outs).sort()
    return i1, i2, io, [(a, b, perm[k], m, t) for a, b, k, m, t in ins]


def reference(i1, i2, io, ins):
    return o3.TensorProduct(i1, i2, io, ins, shared_weights=False, internal_weights=False).to(DEV)


def graph(N, E, sort, g):
    src = torch.randint(0, N, (E,), generator=g, device=DEV)
    dst = torch.randint(0, N, (E,), generator=g, device=DEV)
    if sort:
        dst = dst.sort().values
    return src.int(), dst.int()


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


failures = []


def check(name, value, tol):
    ok = value <= tol
    print(f'{"ok  " if ok else "FAIL"} {name}: {value:.1e} (tol {tol:.0e})', flush=True)
    if not ok:
        failures.append(name)


def enforced(fn):
    """A test function fails (AssertionError, so pytest reports it) if any of its checks failed."""
    @functools.wraps(fn)
    def run():
        n = len(failures)
        fn()
        assert len(failures) == n, f'failed checks: {failures[n:]}'
    return run


def raises(fn, exc, text):
    """True if fn() raises exc with `text` in its message."""
    try:
        fn()
    except exc as e:
        return text in str(e)
    return False


@enforced
def test_tp_against_e3nn():
    g = torch.Generator(device=DEV).manual_seed(0)
    for i1s, i2s, lmax, N, E in CASES:
        i1, i2, io, ins = uvu(i1s, i2s, lmax)
        mod = codegen.GeneratedUvuTP(i1, i2, io, ins).to(DEV)
        ref = reference(i1, i2, io, ins).double()
        for sort in (False, True):
            src, dst = graph(N, E, sort, g)
            r = lambda *s: torch.randn(*s, generator=g, device=DEV, dtype=torch.float64)
            x, y, w = r(N, i1.dim), r(E, i2.dim), r(E, ref.weight_numel)
            gout, v, u = r(N, io.dim), r(N, i1.dim), r(N, io.dim)
            outs = {}
            for tag, fn, dt in (('gen', lambda a, b, c: mod(a, b, c, src, dst), torch.float32),
                                ('e3nn', lambda a, b, c: torch.zeros(N, io.dim, dtype=a.dtype, device=DEV).index_add(
                                    0, dst.long(), ref(a[src.long()], b, c)), torch.float64)):
                a, b, c, go = (t.to(dt).clone().requires_grad_() for t in (x, y, w, gout))
                o = fn(a, b, c)
                ga, gb, gc = torch.autograd.grad(o, (a, b, c), go, create_graph=True)
                loss = (ga * v.to(dt)).sum() + gb.square().sum() + gc.square().sum() + (o * u.to(dt)).sum()
                ha, hb, hc, hg = torch.autograd.grad(loss, (a, b, c, go))
                outs[tag] = [t.detach().double() for t in (o, ga, gb, gc, ha, hb, hc, hg)]
            tag = f'{i1s} x {i2s}, sorted={sort}'
            for k, nm in enumerate(('out', 'd/din1', 'd/din2', 'd/dw', 'dd/din1', 'dd/din2', 'dd/dw', 'dd/dgout')):
                check(f'tp vs e3nn {nm} [{tag}]', rel(outs['gen'][k], outs['e3nn'][k]), 2e-6)


@enforced
def test_uncached_and_unsplit():
    """The code paths the default thresholds never select for SevenNet layers: dL/dO reloaded per path instead of
    kept in registers (cache_k=0), and one kernel for all irreps (split=False) or one per irrep for every op (split=True); compared with e3nn like above."""
    g = torch.Generator(device=DEV).manual_seed(3)
    i1s, i2s, lmax, N, E = CASES[2]
    i1, i2, io, ins = uvu(i1s, i2s, lmax)
    ref = reference(i1, i2, io, ins).double()
    src, dst = graph(N, E, True, g)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV, dtype=torch.float64)
    x, y, w = r(N, i1.dim), r(E, i2.dim), r(E, ref.weight_numel)
    gout, v, u = r(N, io.dim), r(N, i1.dim), r(N, io.dim)

    def run(fn, dt):
        a, b, c, go = (t.to(dt).clone().requires_grad_() for t in (x, y, w, gout))
        o = fn(a, b, c)
        ga, gb, gc = torch.autograd.grad(o, (a, b, c), go, create_graph=True)
        loss = (ga * v.to(dt)).sum() + gb.square().sum() + gc.square().sum() + (o * u.to(dt)).sum()
        return [t.detach().double() for t in (o, ga, gb, gc) + torch.autograd.grad(loss, (a, b, c, go))]

    want = run(lambda a, b, c: torch.zeros(N, io.dim, dtype=a.dtype, device=DEV).index_add(
        0, dst.long(), ref(a[src.long()], b, c)), torch.float64)
    for tag, kw in (('cache_k=0', dict(cache_k=0)), ('split=False', dict(split=False)), ('split=True', dict(split=True)),
                    ('cache_k=0, split=False', dict(cache_k=0, split=False))):
        mod = codegen.GeneratedUvuTP(i1, i2, io, ins, **kw).to(DEV)
        got = run(lambda a, b, c: mod(a, b, c, src, dst), torch.float32)
        for k, nm in enumerate(('out', 'd/din1', 'd/din2', 'd/dw', 'dd/din1', 'dd/din2', 'dd/dw', 'dd/dgout')):
            check(f'{tag} vs e3nn {nm}', rel(got[k], want[k]), 2e-6)


@enforced
def test_torchscript():
    i1, i2, io, ins = uvu(*CASES[1][:3])
    mod = codegen.GeneratedUvuTP(i1, i2, io, ins).to(DEV)
    sm = torch.jit.script(mod)
    g = torch.Generator(device=DEV).manual_seed(1)
    src, dst = graph(50, 900, True, g)
    x = torch.randn(50, i1.dim, generator=g, device=DEV)
    y = torch.randn(900, i2.dim, generator=g, device=DEV)
    w = torch.randn(900, reference(i1, i2, io, ins).weight_numel, generator=g, device=DEV)
    check('TorchScript vs eager (atomics: last-bit differences)', rel(sm(x, y, w, src, dst), mod(x, y, w, src, dst)), 1e-6)


@enforced
def test_radial_tp():
    g = torch.Generator(device=DEV).manual_seed(2)
    i1, i2, io, ins = uvu(*CASES[1][:3])
    key = codegen.build(i1, i2, io, ins)[1].key
    P = reference(i1, i2, io, ins).weight_numel
    N, E, H = 50, 900, 16
    src, dst = graph(N, E, True, g)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV)
    x, y, h, W, gout = r(N, i1.dim), r(E, i2.dim), r(E, H), r(H, P), r(N, io.dim)
    s = 0.3   # not a power of two, so s * (h @ W) and h @ (s * W) round differently

    def grads(fn, E_=E):
        t = [a.clone().requires_grad_() for a in (x, y[:E_], h[:E_], W)]
        o = fn(*t)
        return [o.detach()] + list(torch.autograd.grad(o, t, gout))

    ref = grads(lambda a, b, c, d: torch.ops.flashtp_gen.tp(key, a, b, s * c @ d, src, dst))
    for chunk in (1, 7, 128, 899, 900, 10 ** 9):
        got = grads(lambda a, b, c, d: torch.ops.flashtp_gen.radial_tp(key, a, b, c, d, s, src, dst, chunk))
        for k, nm in enumerate(('out', 'd/dx', 'd/dy', 'd/dh', 'd/dW')):
            check(f'radial_tp vs tp {nm} [chunk {chunk}]', rel(got[k], ref[k]), 2e-6)
    # W without requires_grad (inference): the other gradients unchanged
    t = [a.clone().requires_grad_() for a in (x, y, h)]
    o = torch.ops.flashtp_gen.radial_tp(key, t[0], t[1], t[2], W, s, src, dst, 128)
    gx, gy, gh = torch.autograd.grad(o, t, gout)
    for k, (nm, val) in enumerate((('d/dx', gx), ('d/dy', gy), ('d/dh', gh))):
        check(f'radial_tp, W frozen, {nm}', rel(val, ref[k + 1]), 2e-6)
    # empty edge list: zero output, every gradient defined and zero
    t = [a.clone().requires_grad_() for a in (x, y[:0], h[:0], W)]
    e0 = torch.ops.flashtp_gen.radial_tp(key, t[0], t[1], t[2], t[3], s, src[:0], dst[:0], 64)
    g0 = torch.autograd.grad(e0, t, gout)
    check('radial_tp, no edges: every gradient defined', float(sum(q is None for q in g0)), 0.0)
    check('radial_tp, no edges: zero output and gradients',
          max([float(e0.abs().max())] + [float(q.abs().max()) for q in g0 if q.numel()]), 0.0)
    # a second derivative is refused with the operator's message, not silently wrong
    t = [a.clone().requires_grad_() for a in (x, y, h, W)]
    o = torch.ops.flashtp_gen.radial_tp(key, t[0], t[1], t[2], t[3], s, src, dst, 128)
    ok = raises(lambda: torch.autograd.grad(o, t, gout, create_graph=True), RuntimeError, 'first derivatives only')
    check('radial_tp refuses create_graph', 0.0 if ok else 1.0, 0.0)
    # wrong shapes raise (another layer's weight count)
    ok = raises(lambda: torch.ops.flashtp_gen.radial_tp(key, x, y, h, W[:, :-1].contiguous(), s, src, dst, 128),
                RuntimeError, 'wl must be')
    check('radial_tp refuses a wrong weight count', 0.0 if ok else 1.0, 0.0)


def mlp_args(fc):
    """(w1, w2, wl, a1, b1, a2, b2, scale) of an e3nn FullyConnectedNet [nb, k1, k2, nw] with SiLU hidden layers."""
    h1, h2, last = list(fc.children())
    ab = []
    for L in (h1, h2):
        ab += [(L.h_in * L.var_in) ** -0.5, (1.0 if L.act._is_id else L.act.cst) * L.var_out ** 0.5]
    return h1.weight, h2.weight, last.weight, *ab, (last.h_in * last.var_in / last.var_out) ** -0.5


@enforced
def test_radial_mlp_tp():
    """flashtp_gen::radial_mlp_tp (the whole radial network inside the operator) against tp(x, y, fc(basis)) with
    e3nn's FullyConnectedNet: output and gradients for x, y, basis and the three weight matrices, chunk sizes from 1
    edge to all edges; frozen weights; refusal of a second derivative."""
    from e3nn.nn import FullyConnectedNet
    g = torch.Generator(device=DEV).manual_seed(4)
    torch.manual_seed(4)
    i1, i2, io, ins = uvu(*CASES[1][:3])
    key = codegen.build(i1, i2, io, ins)[1].key
    P = reference(i1, i2, io, ins).weight_numel
    N, E, NB = 50, 900, 8
    fc = FullyConnectedNet([NB, 64, 64, P], torch.nn.functional.silu).to(DEV)
    src, dst = graph(N, E, True, g)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV)
    x, y, basis, gout = r(N, i1.dim), r(E, i2.dim), r(E, NB), r(N, io.dim)
    params = list(fc.parameters())

    def grads(fn):
        t = [a.clone().requires_grad_() for a in (x, y, basis)]
        o = fn(*t)
        return [o.detach()] + list(torch.autograd.grad(o, t + params, gout))

    ref = grads(lambda a, b, c: torch.ops.flashtp_gen.tp(key, a, b, fc(c), src, dst))
    w1, w2, wl, a1, b1, a2, b2, sc = mlp_args(fc)
    for chunk in (1, 7, 128, 899, 900, 10 ** 9):
        got = grads(lambda a, b, c: torch.ops.flashtp_gen.radial_mlp_tp(key, a, b, c, w1, w2, wl, a1, b1, a2, b2, sc,
                                                                          src, dst, chunk))
        for k, nm in enumerate(('out', 'd/dx', 'd/dy', 'd/dbasis', 'd/dW1', 'd/dW2', 'd/dWlast')):
            check(f'radial_mlp_tp vs tp(fc) {nm} [chunk {chunk}]', rel(got[k], ref[k]), 2e-6)
    # frozen weights (inference): the input gradients unchanged
    t = [a.clone().requires_grad_() for a in (x, y, basis)]
    o = torch.ops.flashtp_gen.radial_mlp_tp(key, t[0], t[1], t[2], w1.detach(), w2.detach(), wl.detach(), a1, b1, a2,
                                            b2, sc, src, dst, 128)
    for k, (nm, val) in enumerate(zip(('d/dx', 'd/dy', 'd/dbasis'), torch.autograd.grad(o, t, gout))):
        check(f'radial_mlp_tp, weights frozen, {nm}', rel(val, ref[k + 1]), 2e-6)
    o = torch.ops.flashtp_gen.radial_mlp_tp(key, t[0], t[1], t[2], w1, w2, wl, a1, b1, a2, b2, sc, src, dst, 128)
    ok = raises(lambda: torch.autograd.grad(o, t, gout, create_graph=True), RuntimeError, 'first derivatives only')
    check('radial_mlp_tp refuses create_graph', 0.0 if ok else 1.0, 0.0)
    ok = raises(lambda: torch.ops.flashtp_gen.radial_mlp_tp(key, x, y, basis, w1, w2, wl[:, :-1].contiguous(), a1, b1,
                                                            a2, b2, sc, src, dst, 128), RuntimeError, 'wl must be')
    check('radial_mlp_tp refuses a wrong weight count', 0.0 if ok else 1.0, 0.0)


@enforced
def test_radial_mlp_tp_fallback():
    """One-chunk fallback of flashtp_gen::radial_mlp_tp: when all edges fit in one chunk, the forward keeps the
    activations and the backward does not recompute them. Against the same call with FLASHTP_RADIAL_FALLBACK=0 (always
    recompute): output and every gradient, with the weights trainable or frozen, for one chunk (fallback used) and
    several chunks (fallback not used); a second derivative is still refused; the cap
    (FLASHTP_RADIAL_FALLBACK_BYTES): the kept bytes are held between forward and backward only when under the cap."""
    from e3nn.nn import FullyConnectedNet
    g = torch.Generator(device=DEV).manual_seed(5)
    torch.manual_seed(5)
    i1, i2, io, ins = uvu(*CASES[0][:3])
    key = codegen.build(i1, i2, io, ins)[1].key
    P = reference(i1, i2, io, ins).weight_numel
    N, E, NB = 64, 1000, 8
    fc = FullyConnectedNet([NB, 64, 64, P], torch.nn.functional.silu).to(DEV)
    src, dst = graph(N, E, True, g)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV)
    x, y, basis, gout = r(N, i1.dim), r(E, i2.dim), r(E, NB), r(N, io.dim)
    w1, w2, wl, a1, b1, a2, b2, sc = mlp_args(fc)

    def run(chunk, frozen):
        ws = [w.detach() for w in (w1, w2, wl)] if frozen else [w1, w2, wl]
        t = [a.clone().requires_grad_() for a in (x, y, basis)]
        o = torch.ops.flashtp_gen.radial_mlp_tp(key, t[0], t[1], t[2], ws[0], ws[1], ws[2], a1, b1, a2, b2, sc, src,
                                                dst, chunk)
        wrt = t + ([] if frozen else ws)
        return [o.detach()] + list(torch.autograd.grad(o, wrt, gout))

    old = os.environ.get('FLASHTP_RADIAL_FALLBACK')
    try:
        for chunk in (E, 10 ** 9, 333):
            for frozen in (False, True):
                os.environ['FLASHTP_RADIAL_FALLBACK'] = '1'
                a = run(chunk, frozen)
                os.environ['FLASHTP_RADIAL_FALLBACK'] = '0'
                b = run(chunk, frozen)
                names = ('out', 'd/dx', 'd/dy', 'd/dbasis', 'd/dW1', 'd/dW2', 'd/dWlast')
                for k, (u, v) in enumerate(zip(a, b)):
                    check(f'radial_mlp_tp fallback on vs off, {names[k]} [chunk {chunk}, '
                          f'{"frozen" if frozen else "trainable"}]', rel(u, v), 1e-6)
        os.environ['FLASHTP_RADIAL_FALLBACK'] = '1'
        t = [a.clone().requires_grad_() for a in (x, y, basis)]
        o = torch.ops.flashtp_gen.radial_mlp_tp(key, t[0], t[1], t[2], w1, w2, wl, a1, b1, a2, b2, sc, src, dst, E)
        ok = raises(lambda: torch.autograd.grad(o, t, gout, create_graph=True), RuntimeError, 'first derivatives only')
        check('radial_mlp_tp fallback refuses create_graph', 0.0 if ok else 1.0, 0.0)
        # the cap: memory held between forward and backward grows by the kept bytes only when they are under the cap
        kept = 4 * E * (2 * w1.shape[1] + 2 * w2.shape[1] + P)

        def held(cap):
            os.environ['FLASHTP_RADIAL_FALLBACK_BYTES'] = str(cap)
            t = [a.clone().requires_grad_() for a in (x, y, basis)]
            torch.cuda.synchronize(); m0 = torch.cuda.memory_allocated()
            o = torch.ops.flashtp_gen.radial_mlp_tp(key, t[0], t[1], t[2], w1, w2, wl, a1, b1, a2, b2, sc, src, dst, E)
            torch.cuda.synchronize(); m1 = torch.cuda.memory_allocated()
            g = torch.autograd.grad(o, t, gout)
            return m1 - m0, [o.detach()] + list(g)
        big, rb = held(10 ** 15)
        small, rs = held(kept - 1)
        exact, _ = held(kept)
        check('fallback cap: kept bytes held when under the cap', abs((big - small) - kept) / kept, 0.05)
        check('fallback cap: a cap of exactly the kept bytes keeps them', abs((exact - small) - kept) / kept, 0.05)
        for k, (u, v) in enumerate(zip(rb, rs)):
            check(f'fallback cap: same results kept or recomputed [{k}]', rel(u, v), 1e-6)
    finally:
        os.environ.pop('FLASHTP_RADIAL_FALLBACK_BYTES', None)
        if old is None:
            os.environ.pop('FLASHTP_RADIAL_FALLBACK', None)
        else:
            os.environ['FLASHTP_RADIAL_FALLBACK'] = old


@enforced
def test_radial_mlp_tp_general():
    """radial_mlp_tp against an independent float64 reference (e3nn TensorProduct + index_add and FullyConnectedNet,
    all in float64) for a network whose constants are not powers of two ([7, 48, 56, P], variance_in 0.7,
    variance_out 1.3), unsorted destinations; partial gradient requests; an empty edge list."""
    import copy
    from e3nn.nn import FullyConnectedNet
    g = torch.Generator(device=DEV).manual_seed(5)
    torch.manual_seed(5)
    i1, i2, io, ins = uvu(*CASES[1][:3])
    key = codegen.build(i1, i2, io, ins)[1].key
    tp64 = reference(i1, i2, io, ins).double()
    P = tp64.weight_numel
    N, E, NB = 50, 900, 7
    fc = FullyConnectedNet([NB, 48, 56, P], torch.nn.functional.silu, variance_in=0.7, variance_out=1.3).to(DEV)
    fc64 = copy.deepcopy(fc).double()
    src, dst = graph(N, E, False, g)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV, dtype=torch.float64)
    x, y, basis, gout = r(N, i1.dim), r(E, i2.dim), r(E, NB), r(N, io.dim)
    w1, w2, wl, a1, b1, a2, b2, sc = mlp_args(fc)
    check('general network: constants are not powers of two',
          0.0 if all(abs(math.log2(c) - round(math.log2(c))) > 1e-6 for c in (a1, a2, sc)) else 1.0, 0.0)

    def run64(req):
        t = [v.clone().requires_grad_(q) for v, q in zip((x, y, basis), req[:3])]
        ps = [p_.requires_grad_(q) for p_, q in zip(fc64.parameters(), req[3:])]
        o = torch.zeros(N, io.dim, dtype=torch.float64, device=DEV).index_add(0, dst.long(),
                                                                              tp64(t[0][src.long()], t[1], fc64(t[2])))
        want = [v for v, q in zip(t + ps, req) if q]
        return [o.detach()] + [q.detach() for q in torch.autograd.grad(o, want, gout)]

    def run32(req, chunk):
        t = [v.float().clone().requires_grad_(q) for v, q in zip((x, y, basis), req[:3])]
        ws = [w.detach().clone().requires_grad_(q) for w, q in zip((w1, w2, wl), req[3:])]
        o = torch.ops.flashtp_gen.radial_mlp_tp(key, t[0], t[1], t[2], ws[0], ws[1], ws[2], a1, b1, a2, b2, sc,
                                                src, dst, chunk)
        want = [v for v, q in zip(t + ws, req) if q]
        return [o.detach().double()] + [q.detach().double() for q in torch.autograd.grad(o, want, gout.float())]

    names = ('d/dx', 'd/dy', 'd/dbasis', 'd/dW1', 'd/dW2', 'd/dWlast')
    for req, tag in (((True,) * 6, 'all'), ((False, False, True, False, False, True), 'basis + Wlast'),
                     ((False, False, False, True, False, False), 'W1 only'),
                     ((True, True, True, False, False, False), 'inputs only')):
        ref = run64(req)
        for chunk in (7, 333, 10 ** 9):
            got = run32(req, chunk)
            sel = ['out'] + [n for n, q in zip(names, req) if q]
            for k, nm in enumerate(sel):
                check(f'radial_mlp_tp vs float64 e3nn, {tag}, {nm} [chunk {chunk}]', rel(got[k], ref[k]), 2e-6)
    # empty edge list: zero output; every requested gradient defined and zero
    t = [x.float().clone().requires_grad_(), y[:0].float().clone().requires_grad_(),
         basis[:0].float().clone().requires_grad_()]
    ws = [w.detach().clone().requires_grad_() for w in (w1, w2, wl)]
    o = torch.ops.flashtp_gen.radial_mlp_tp(key, t[0], t[1], t[2], ws[0], ws[1], ws[2], a1, b1, a2, b2, sc,
                                            src[:0], dst[:0], 64)
    gr = torch.autograd.grad(o, t + ws, gout.float())
    check('radial_mlp_tp, no edges: every gradient defined', float(sum(q is None for q in gr)), 0.0)
    check('radial_mlp_tp, no edges: zero output and gradients',
          max([float(o.abs().max())] + [float(q.abs().max()) for q in gr if q.numel()]), 0.0)


@enforced
def test_radial_mlp_tp_out():
    """flashtp_gen::radial_mlp_tp_out (output limited to the first n_out rows, as for the local atoms of a parallel
    model whose ghost atoms are sources only) against radial_mlp_tp's full output cut to those rows: output and
    gradients for x (all rows, ghosts included), y, basis and the three weights, with the cotangent zero on the other
    rows; n_out larger than the node count and a destination outside n_out (with FLASHTP_GEN_CHECK_INDICES=1) refused."""
    from e3nn.nn import FullyConnectedNet
    g = torch.Generator(device=DEV).manual_seed(6)
    torch.manual_seed(6)
    i1, i2, io, ins = uvu(*CASES[1][:3])
    key = codegen.build(i1, i2, io, ins)[1].key
    P = reference(i1, i2, io, ins).weight_numel
    N, NL, E, NB = 50, 31, 900, 8
    fc = FullyConnectedNet([NB, 64, 64, P], torch.nn.functional.silu).to(DEV)
    w1, w2, wl, a1, b1, a2, b2, sc = mlp_args(fc)
    src = torch.randint(0, N, (E,), generator=g, device=DEV).int()
    dst = torch.randint(0, NL, (E,), generator=g, device=DEV).sort().values.int()
    r = lambda *s: torch.randn(*s, generator=g, device=DEV)
    x, y, basis, gl = r(N, i1.dim), r(E, i2.dim), r(E, NB), r(NL, io.dim)
    gfull = torch.cat([gl, torch.zeros(N - NL, io.dim, device=DEV)])
    params = [w1, w2, wl]

    def grads(fn, gout):
        t = [a.clone().requires_grad_() for a in (x, y, basis)]
        o = fn(*t)
        return [o.detach()] + list(torch.autograd.grad(o, t + params, gout))

    ref = grads(lambda a, b, c: torch.ops.flashtp_gen.radial_mlp_tp(key, a, b, c, w1, w2, wl, a1, b1, a2, b2, sc,
                                                                      src, dst, 128), gfull)
    check('radial_mlp_tp: rows beyond the destinations are zero', float(ref[0][NL:].abs().max()), 0.0)
    ref[0] = ref[0][:NL]
    for chunk in (7, 128, 10 ** 9):
        got = grads(lambda a, b, c: torch.ops.flashtp_gen.radial_mlp_tp_out(key, a, b, c, w1, w2, wl, a1, b1, a2, b2,
                                                                              sc, src, dst, chunk, NL), gl)
        check(f'radial_mlp_tp_out shape [chunk {chunk}]', 0.0 if tuple(got[0].shape) == (NL, io.dim) else 1.0, 0.0)
        for k, nm in enumerate(('out', 'd/dx', 'd/dy', 'd/dbasis', 'd/dW1', 'd/dW2', 'd/dWlast')):
            check(f'radial_mlp_tp_out vs radial_mlp_tp {nm} [chunk {chunk}]', rel(got[k], ref[k]), 2e-6)
    ok = raises(lambda: torch.ops.flashtp_gen.radial_mlp_tp_out(key, x, y, basis, w1, w2, wl, a1, b1, a2, b2, sc,
                                                                src, dst, 128, N + 1), RuntimeError, 'exceeds')
    check('radial_mlp_tp_out refuses n_out > nodes', 0.0 if ok else 1.0, 0.0)
    code = ("import torch, sys; sys.path.insert(0, %r); import test_codegen as t; from e3nn.nn import FullyConnectedNet; "
            "i1, i2, io, ins = t.uvu(*t.CASES[1][:3]); key = t.codegen.build(i1, i2, io, ins)[1].key; "
            "P = t.reference(i1, i2, io, ins).weight_numel; fc = FullyConnectedNet([8, 64, 64, P], torch.nn.functional.silu).cuda(); "
            "a = t.mlp_args(fc); E = 100; src = torch.zeros(E, dtype=torch.int32, device='cuda'); dst = src.clone(); dst[5] = 20; "
            "torch.ops.flashtp_gen.radial_mlp_tp_out(key, torch.randn(50, i1.dim, device='cuda'), torch.randn(E, i2.dim, device='cuda'), "
            "torch.randn(E, 8, device='cuda'), a[0], a[1], a[2], *a[3:], src, dst, 64, 10)") % os.path.dirname(
                os.path.abspath(__file__))
    rr = subprocess.run([sys.executable, '-c', code], env=dict(os.environ, FLASHTP_GEN_CHECK_INDICES='1'),
                        capture_output=True, text=True)
    check('radial_mlp_tp_out refuses a destination >= n_out with FLASHTP_GEN_CHECK_INDICES=1',
          0.0 if (rr.returncode != 0 and 'outside the' in rr.stderr) else 1.0, 0.0)


@enforced
def test_refusals():
    i1, i2, io, ins = uvu('40x0e+8x1o', '1x0e+1x1o', 1)
    ok = raises(lambda: codegen.GeneratedUvuTP(i1, i2, io, ins), ValueError, 'multiple')
    check('channels not multiple of 32 refused', 0.0 if ok else 1.0, 0.0)
    i1, i2, io, ins = uvu(*CASES[0][:3])
    ok = raises(lambda: codegen.GeneratedUvuTP(i1, i2, io, ins, run=0), ValueError, 'run must be')
    check('run = 0 refused', 0.0 if ok else 1.0, 0.0)
    ok = raises(lambda: codegen.GeneratedUvuTP(i1, i2, io, ins, run=65), ValueError, 'run must be')
    check('run = 65 refused', 0.0 if ok else 1.0, 0.0)


@enforced
def test_guards():
    """Malformed fallback settings are refused (not read as 0); edges without nodes are refused; an empty layer is
    refused at generation; the shared op library's name carries the toolchain fingerprint."""
    from e3nn.nn import FullyConnectedNet
    i1, i2, io, ins = uvu(*CASES[0][:3])
    ok = raises(lambda: codegen.generate(i1, i2, io, []), ValueError, 'no tensor-product path')
    check('empty layer refused', 0.0 if ok else 1.0, 0.0)
    key = codegen.build(i1, i2, io, ins)[1].key
    reg = os.path.basename(codegen.loaded_libraries()[0])
    check('op library name carries a fingerprint hash', 0.0 if reg.startswith('flashtp_gen_registry_') else 1.0, 0.0)
    P = reference(i1, i2, io, ins).weight_numel
    g = torch.Generator(device=DEV).manual_seed(7)
    N, E, NB = 16, 50, 8
    fc = FullyConnectedNet([NB, 16, 16, P], torch.nn.functional.silu).to(DEV)
    src, dst = graph(N, E, True, g)
    r = lambda *sh: torch.randn(*sh, generator=g, device=DEV)
    x, y, basis = r(N, i1.dim), r(E, i2.dim), r(E, NB)
    w1, w2, wl, a1, b1, a2, b2, sc = mlp_args(fc)
    call = lambda xx=x: torch.ops.flashtp_gen.radial_mlp_tp(key, xx, y, basis, w1, w2, wl, a1, b1, a2, b2, sc, src, dst,
                                                            10 ** 6)
    saved = {k: os.environ.pop(k, None) for k in ('FLASHTP_RADIAL_FALLBACK', 'FLASHTP_RADIAL_FALLBACK_BYTES',
                                                    'FLASHTP_RADIAL_FALLBACK_FRACTION')}
    try:
        for var, val in (('FLASHTP_RADIAL_FALLBACK', 'yes'), ('FLASHTP_RADIAL_FALLBACK_BYTES', '1G'),
                         ('FLASHTP_RADIAL_FALLBACK_BYTES', '-5'), ('FLASHTP_RADIAL_FALLBACK_FRACTION', '5%'),
                         ('FLASHTP_RADIAL_FALLBACK_FRACTION', 'nan'), ('FLASHTP_RADIAL_FALLBACK_FRACTION', '2')):
            os.environ[var] = val
            check(f'{var}={val} refused', 0.0 if raises(call, RuntimeError, var) else 1.0, 0.0)
            del os.environ[var]
        unset = call()
        os.environ['FLASHTP_RADIAL_FALLBACK_FRACTION'] = ''          # empty = unset: the default applies
        check('empty FLASHTP_RADIAL_FALLBACK_FRACTION = unset', rel(call(), unset), 1e-6)
        del os.environ['FLASHTP_RADIAL_FALLBACK_FRACTION']
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    ok = raises(lambda: call(x[:0]), RuntimeError, 'no nodes')
    check('edges without nodes refused', 0.0 if ok else 1.0, 0.0)


@enforced
def test_index_check():
    """With FLASHTP_GEN_CHECK_INDICES=1 an out-of-range edge index raises (checked in a fresh process: the setting
    is read once)."""
    code = ("import torch, sys; sys.path.insert(0, %r); import test_codegen as t; i1, i2, io, ins = t.uvu(*t.CASES[0][:3]); "
            "m = t.codegen.GeneratedUvuTP(i1, i2, io, ins).to('cuda'); N, E = 64, 100; "
            "src = torch.zeros(E, dtype=torch.int32, device='cuda'); dst = src.clone(); dst[5] = N; "
            "m(torch.randn(N, i1.dim, device='cuda'), torch.randn(E, i2.dim, device='cuda'), "
            "torch.randn(E, t.reference(i1, i2, io, ins).weight_numel, device='cuda'), src, dst)") % os.path.dirname(
                os.path.abspath(__file__))
    r = subprocess.run([sys.executable, '-c', code], env=dict(os.environ, FLASHTP_GEN_CHECK_INDICES='1'),
                       capture_output=True, text=True)
    check('out-of-range index refused with FLASHTP_GEN_CHECK_INDICES=1',
          0.0 if (r.returncode != 0 and 'out of range' in r.stderr) else 1.0, 0.0)


@enforced
def test_audit_20261120():
    """Non-contiguous int32 edge indices (e.g. a transposed E x 2 tensor) give the same output and gradients in the
    four differentiable ops; a malformed fallback setting is refused also when the edges need several chunks, or there
    are none; run=True and an unknown backend are refused; an empty FLASHTP_CODEGEN_RUN means the default."""
    from e3nn.nn import FullyConnectedNet
    from flashTP_e3nn import flashTP
    g = torch.Generator(device=DEV).manual_seed(8)
    i1, i2, io, ins = uvu(*CASES[0][:3])
    key = codegen.build(i1, i2, io, ins)[1].key
    P = reference(i1, i2, io, ins).weight_numel
    N, E, NB = 16, 100, 8
    fc = FullyConnectedNet([NB, 16, 24, P], torch.nn.functional.silu).to(DEV)
    w1, w2, wl, a1, b1, a2, b2, sc = mlp_args(fc)
    src, dst = graph(N, E, False, g)
    pairs = torch.stack([src, dst], 1)                          # E x 2: its columns are strided
    s_, d_ = pairs[:, 0], pairs[:, 1]
    check('test indices are non-contiguous', 1.0 if s_.is_contiguous() else 0.0, 0.0)
    r = lambda *sh: torch.randn(*sh, generator=g, device=DEV)
    x, y, basis, w, h = r(N, i1.dim), r(E, i2.dim), r(E, NB), r(E, P), r(E, 24)
    gout = r(N, io.dim)
    o = torch.ops.flashtp_gen
    ops = dict(tp=((x, y, w), lambda a, b, c, s, d: o.tp(key, a, b, c, s, d)),
               radial_tp=((x, y, h), lambda a, b, c, s, d: o.radial_tp(key, a, b, c, wl, sc, s, d, 32)),
               radial_mlp_tp=((x, y, basis), lambda a, b, c, s, d: o.radial_mlp_tp(
                   key, a, b, c, w1, w2, wl, a1, b1, a2, b2, sc, s, d, 32)),
               radial_mlp_tp_out=((x, y, basis), lambda a, b, c, s, d: o.radial_mlp_tp_out(
                   key, a, b, c, w1, w2, wl, a1, b1, a2, b2, sc, s, d, 32, N)))
    for name, (inp, fn) in ops.items():
        def both(s, d):
            t = [v.clone().requires_grad_() for v in inp]
            out = fn(*t, s, d)
            return [out.detach()] + list(torch.autograd.grad(out, t, gout))
        want = both(src, dst)
        try:
            got = both(s_, d_)
            check(f'{name}: non-contiguous indices, same output and gradients', max(map(rel, got, want)), 1e-6)
        except RuntimeError as e:
            check(f'{name}: non-contiguous indices accepted ({str(e).splitlines()[0][:80]})', 1.0, 0.0)
    many = lambda: o.radial_mlp_tp(key, x, y, basis, w1, w2, wl, a1, b1, a2, b2, sc, src, dst, 32)
    none = lambda: o.radial_mlp_tp(key, x, y[:0], basis[:0], w1, w2, wl, a1, b1, a2, b2, sc, src[:0], dst[:0], 32)
    names = ('FLASHTP_RADIAL_FALLBACK', 'FLASHTP_RADIAL_FALLBACK_BYTES', 'FLASHTP_RADIAL_FALLBACK_FRACTION',
             'FLASHTP_BACKEND', 'FLASHTP_CODEGEN_RUN')
    saved = {k: os.environ.pop(k, None) for k in names}
    try:
        for var, val in ((names[0], 'false'), (names[1], '1G'), (names[2], '5%')):
            os.environ[var] = val
            for what, fn in (('several chunks', many), ('no edges', none)):
                check(f'{var}={val} refused, {what}', 0.0 if raises(fn, RuntimeError, var) else 1.0, 0.0)
            del os.environ[var]
        ok = raises(lambda: codegen.generate(i1, i2, io, ins, run=True), ValueError, 'run must be')
        check('run=True refused', 0.0 if ok else 1.0, 0.0)
        os.environ['FLASHTP_BACKEND'] = 'codgen'
        ok = raises(lambda: flashTP.uvu_TP(i1, i2, io, ins, device=DEV), ValueError, 'FLASHTP_BACKEND')
        check('unknown backend refused', 0.0 if ok else 1.0, 0.0)
        os.environ['FLASHTP_BACKEND'], os.environ['FLASHTP_CODEGEN_RUN'] = 'codegen', ''
        try:
            flashTP.uvu_TP(i1, i2, io, ins, device=DEV)
            ok = True
        except ValueError:
            ok = False
        check('empty FLASHTP_CODEGEN_RUN = default', 0.0 if ok else 1.0, 0.0)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


if __name__ == '__main__':
    for t in (test_tp_against_e3nn, test_uncached_and_unsplit, test_torchscript, test_radial_tp, test_radial_mlp_tp,
              test_radial_mlp_tp_fallback, test_radial_mlp_tp_general, test_radial_mlp_tp_out, test_refusals,
              test_guards, test_audit_20261120, test_index_check):
        try:
            t()
        except AssertionError as e:
            print('FAIL', t.__name__, e)
    print(f'{len(failures)} failure(s)')
    sys.exit(1 if failures else 0)
