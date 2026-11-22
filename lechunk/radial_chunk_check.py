"""Check the chunked radial network (radial_chunk_patch.py) on one GPU: energy, forces and stress against the same
model with the plain generated kernels, peak GPU memory and time of a model call, for growing tZrO2 supercells
(K x K x K copies of payload/tZrO2_12atom.extxyz or of --cell, rattled). The two variants alternate on the same model object
(A B B A per size); each call is compared with the other variant's first call at that size.
Default: only the last radial layer chunked (radial_tp). --whole-mlp: the whole radial network (radial_mlp_tp, LeChunk).
--wgrad: after the sizes, the gradients of the energy with respect to the chunked radial weights at the first size.
--empty: a structure without edges (two atoms far apart): energy, and the same set of radial-weight gradients defined.
Pass/fail: every comparison must be finite and within the tolerances (--tol-f eV/A for forces, --tol-e relative for
the energy, --tol-s relative to the largest stress component, --tol-g relative for the weight gradients). A size at
which either variant runs out of memory is reported as skipped. Exit status 1 if a comparison fails or if energy,
forces and stress were never compared with more than one chunk (--wgrad and --empty do not count as that comparison).
--modal M: the head of a multi-modal model (e.g. mpa for 7net-omni). --cell FILE: another unit cell (any ASE format).
MODEL: a checkpoint file or a SevenNet pretrained name (7net-0, ...).
usage: python radial_chunk_check.py MODEL K [K ...] [--modal M] [--cell FILE] [--chunk 131072] [--reps 5]
                                                    [--whole-mlp] [--wgrad] [--empty]"""
import argparse, json, math, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['FLASHTP_BACKEND'] = 'codegen'
import torch
from ase.io import read
import sevenn._keys as KEY
import sevenn.train.dataload as dl
from sevenn.atom_graph_data import AtomGraphData
from sevenn.nn.convolution import IrrepsScatterGatterFusedConvolution
from sevenn.util import model_from_checkpoint, pretrained_name_to_path
import radial_chunk_patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELL = os.path.join(ROOT, 'payload', 'tZrO2_12atom.extxyz')
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('ks', nargs='+', type=int)
ap.add_argument('--chunk', type=int, default=131072); ap.add_argument('--reps', type=int, default=5)
ap.add_argument('--wgrad', action='store_true', help='also compare d(energy)/d(radial weights) at the first size')
ap.add_argument('--whole-mlp', action='store_true'); ap.add_argument('--empty', action='store_true')
ap.add_argument('--tol-f', type=float, default=5e-5); ap.add_argument('--tol-e', type=float, default=1e-6)
ap.add_argument('--tol-s', type=float, default=1e-4); ap.add_argument('--tol-g', type=float, default=1e-4)
ap.add_argument('--modal', default=None, help='head of a multi-modal model')
ap.add_argument('--cell', default=CELL, help='unit cell (default: payload/tZrO2_12atom.extxyz)')
args = ap.parse_args()
dev = torch.device('cuda')
ckpt = args.model if os.path.isfile(args.model) else pretrained_name_to_path(args.model)
model, cfg = model_from_checkpoint(ckpt, enable_flash=True, enable_cueq=False)
modals = list(getattr(model, 'modal_map', None) or {})
if modals and args.modal not in modals:
    sys.exit(f'CHECK FAILED: {args.model} is multi-modal: give --modal, one of {", ".join(modals)}')
if args.modal and not modals:
    sys.exit(f'CHECK FAILED: --modal {args.modal} given, but {args.model} has no modals')
model.to(dev).eval(); model.set_is_batch_data(False)
n = radial_chunk_patch.convert(model, args.chunk, None, args.whole_mlp)
CHUNKED = radial_chunk_patch.ChunkedRadialMLPConvolution if args.whole_mlp else radial_chunk_patch.ChunkedRadialConvolution
convs = [m for m in model.modules() if isinstance(m, radial_chunk_patch.ChunkedRadialConvolution)]
if n == 0 or not convs:
    print(f'CHECK FAILED: no convolution of {args.model} was converted (is FlashTP with the generated kernels '
          f'installed and a GPU available?); nothing to compare')
    sys.exit(1)
failed, skipped, no_comparison = [], [], []
physics, multi, aux = 0, 0, 0   # E/F/S comparisons, those of them with several chunks, the weight and no-edge tests
print(f'model {args.model} ({ckpt}): {n} convolutions converted, chunk {args.chunk} edges', flush=True)


def use(chunked):
    for m in convs:
        m.__class__ = CHUNKED if chunked else IrrepsScatterGatterFusedConvolution


def call(base):
    out = model(base.clone())
    return [out[k].detach() for k in (KEY.PRED_TOTAL_ENERGY, KEY.PRED_FORCE, KEY.PRED_STRESS)]


def to_graph(at):
    base = AtomGraphData.from_numpy_dict(dl.unlabeled_atoms_to_graph(at, cfg[KEY.CUTOFF]))
    if args.modal:
        base[KEY.DATA_MODALITY] = args.modal
    base.to(dev)
    return base


def graph(k):
    at = read(args.cell).repeat((k, k, k)); at.rattle(0.05, seed=1)
    return to_graph(at)


def judge(rec, ok, what):
    rec['pass'] = bool(ok)
    if not ok:
        failed.append(what)


for k in args.ks:
    base = graph(k)
    N, E = int(base[KEY.POS].shape[0]), int(base[KEY.EDGE_IDX].shape[1])
    res, before = {}, physics
    for tag in ('plain', 'chunked', 'chunked', 'plain'):
        use(tag == 'chunked')
        rec = dict(model=args.model, K=k, N=N, E=E, tag=tag, chunk=args.chunk, whole_mlp=args.whole_mlp,
                   gpu=torch.cuda.get_device_name())
        try:
            torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            out = [o.cpu() for o in call(base)]; torch.cuda.synchronize()
            rec['peak_MB'] = torch.cuda.max_memory_allocated() / 2**20
            ts = []
            for _ in range(args.reps):
                torch.cuda.synchronize(); t = time.perf_counter(); call(base); torch.cuda.synchronize()
                ts.append(1e3 * (time.perf_counter() - t))
            rec['call_ms'] = statistics.median(ts) if ts else None
            res.setdefault(tag, out)
            other = 'plain' if tag == 'chunked' else 'chunked'
            if other in res:
                p, c = (res[other], out) if tag == 'chunked' else (out, res[other])
                dE, dF, dS = (float((a - b).abs().max()) for a, b in zip(p, c))
                e_ref, s_ref = float(p[0].abs().max()), float(p[2].abs().max())
                rec.update(dE=dE, dF=dF, dS=dS)
                finite = all(math.isfinite(v) for v in (dE, dF, dS)) and all(bool(torch.isfinite(o).all()) for o in out)
                physics += 1; multi += E > args.chunk
                judge(rec, finite and dE <= args.tol_e * max(e_ref, 1.0) and dF <= args.tol_f and
                      dS <= args.tol_s * max(s_ref, 1e-6), f'K={k} {tag}')
        except torch.cuda.OutOfMemoryError as e:
            rec['oom'] = str(e)[:80]
            skipped.append(f'K={k} {tag}: out of memory')
        print('RESULT ' + json.dumps(rec), flush=True)
        del rec
    if physics == before:
        no_comparison.append(f'{N} atoms (K={k})')
    del base
if args.wgrad or args.empty:
    if 'force_output' in model._modules:
        # the force module differentiates the energy itself and frees the graph: drop it for the weight gradients
        model.delete_module_by_key('force_output')
    ws = [w for m in convs for w in ((m.w_1, m.w_2, m.w_last) if args.whole_mlp else (m.w_last,))]
if args.wgrad:
    base = graph(args.ks[0])
    g = {}
    for tag in ('plain', 'chunked'):
        use(tag == 'chunked')
        out = model(base.clone())
        g[tag] = torch.autograd.grad(out[KEY.PRED_TOTAL_ENERGY].sum(), ws)
    rels = [float((a - b).abs().max() / a.abs().max().clamp_min(1e-30)) for a, b in zip(g['plain'], g['chunked'])]
    finite = all(math.isfinite(r) for r in rels) and all(bool(torch.isfinite(q).all()) for t in g.values() for q in t)
    rel = max(rels) if finite else math.nan     # max() alone hides a NaN that is not the first
    rec = dict(model=args.model, K=args.ks[0], check='dE/dW_radial' if args.whole_mlp else 'dE/dW_last',
               whole_mlp=args.whole_mlp, max_rel=rel)
    aux += 1
    judge(rec, finite and rel <= args.tol_g, 'radial-weight gradients')
    print('RESULT ' + json.dumps(rec), flush=True)
    del base
if args.empty:
    from ase import Atoms
    syms = read(args.cell).get_chemical_symbols()
    at = Atoms([syms[0], syms[-1]], positions=[[1.0, 1.0, 1.0], [31.0, 31.0, 31.0]], cell=[60.0, 60.0, 60.0], pbc=True)
    base = to_graph(at)
    res = {}
    for tag in ('plain', 'chunked'):
        use(tag == 'chunked')
        out = model(base.clone())
        gs = torch.autograd.grad(out[KEY.PRED_TOTAL_ENERGY].sum(), ws, allow_unused=True)
        mags = [float(q.abs().max()) for q in gs if q is not None]
        res[tag] = (float(out[KEY.PRED_TOTAL_ENERGY].sum()), sum(q is None for q in gs),
                    max(mags, default=0.0) if all(math.isfinite(v) for v in mags) else math.nan)
    rec = dict(model=args.model, check='no edges', E=int(base[KEY.EDGE_IDX].shape[1]), whole_mlp=args.whole_mlp,
               energy_plain=res['plain'][0], energy_chunked=res['chunked'][0], undefined_grads_plain=res['plain'][1],
               undefined_grads_chunked=res['chunked'][1], max_grad_chunked=res['chunked'][2])
    aux += 1
    judge(rec, abs(res['plain'][0] - res['chunked'][0]) <= args.tol_e * max(abs(res['plain'][0]), 1.0) and
          res['plain'][1] == res['chunked'][1] and res['chunked'][2] == 0.0, 'no-edge structure')
    print('RESULT ' + json.dumps(rec), flush=True)
for s in skipped:
    print('SKIPPED', s)
for s in no_comparison:
    print(f'SKIPPED size {s}: energy, forces and stress not compared')
if not physics:
    failed.append('energy, forces and stress were not compared at any size')
elif not multi:
    failed.append(f'no compared size has more than {args.chunk} edges, so one chunk was all that ran (smaller --chunk)')
if failed:
    print(f'CHECK FAILED: {", ".join(failed)}')
    sys.exit(1)
print(f'CHECK passed: {physics} comparisons of energy, forces and stress ({multi} with several chunks) and {aux} of '
      f'weight gradients or no edges within tolerance'
      f'{f", {len(skipped)} calls skipped (out of memory)" if skipped else ""}')
