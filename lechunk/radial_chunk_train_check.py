"""Check radial_chunk_train.py: a training step's loss gradients with chunked convolutions against the unchunked model.
Loss = energy + force + stress terms (SevenNet's training outputs: forces and stress through create_graph), so the
parameter gradients go through the double backward. Both variants run on the same model object and structure.
usage: python radial_chunk_train_check.py MODEL UNITCELL.extxyz --rep 2 2 1 --chunk 500 [--device cpu|cuda]
       [--double] [--reps 3] [--mem]
MODEL: a checkpoint path or a pretrained name (7net-0). --double runs in float64 (CPU, e3nn path: exact check).
Each variant runs one untimed warm-up step first; every chunked result is compared with the latest unchunked one
(and back). Exit status 1 if a comparison exceeds the tolerance (--tol, default 1e-12 in float64, 1e-5 in float32),
a value is not finite, or a gradient is defined in one variant only. Memory is reported in MiB.
On CUDA the model uses FlashTP's path (set FLASHTP_BACKEND=codegen for the generated kernels); --mem also reports
peak memory and median step time for both variants."""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from ase.io import read

import sevenn._keys as KEY
import sevenn.train.dataload as dl
from sevenn.atom_graph_data import AtomGraphData
from sevenn.util import model_from_checkpoint, pretrained_name_to_path

import radial_chunk_train

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('unitcell')
ap.add_argument('--rep', type=int, nargs=3, default=[2, 2, 1]); ap.add_argument('--chunk', type=int, default=500)
ap.add_argument('--device', default='cpu'); ap.add_argument('--double', action='store_true')
ap.add_argument('--reps', type=int, default=3); ap.add_argument('--mem', action='store_true')
ap.add_argument('--batch', type=int, default=0, help='a batch of this many rattled structures (as sevenn train feeds them)')
ap.add_argument('--tol', type=float, default=None)
args = ap.parse_args()
dev = torch.device(args.device)
path = args.model if os.path.exists(args.model) else pretrained_name_to_path(args.model)
model, cfg = model_from_checkpoint(path, enable_flash=dev.type == 'cuda', enable_cueq=False)
if args.double:
    # e3nn compiles its modules for the default dtype at construction: rebuild in float64 with the same weights
    from sevenn.model_build import build_E3_equivariant_model
    sd = {k: v.double() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.set_default_dtype(torch.float64)
    model = build_E3_equivariant_model(cfg)
    model.load_state_dict(sd)
    from sevenn.nn.node_embedding import OnehotEmbedding   # its forward casts the one-hot to float32

    def _onehot64(self, data):
        inp = data[self.key_x]
        embd = torch.nn.functional.one_hot(inp, self.num_classes).double()
        data[self.key_output] = embd
        if self.key_additional_output is not None:
            data[self.key_additional_output] = embd
        if self.key_save is not None:
            data[self.key_save] = inp
        return data
    OnehotEmbedding.forward = _onehot64
model.to(dev)
model.train(); model.set_is_batch_data(args.batch > 0)

if args.batch:
    from torch_geometric.data import Batch
    gs = []
    for i in range(args.batch):
        at = read(args.unitcell).repeat(tuple(args.rep)); at.rattle(0.05, seed=1 + i)
        gs.append(AtomGraphData.from_numpy_dict(dl.unlabeled_atoms_to_graph(at, cfg[KEY.CUTOFF])))
    base = Batch.from_data_list(gs); base.to(dev)
else:
    at = read(args.unitcell).repeat(tuple(args.rep)); at.rattle(0.05, seed=1)
    base = AtomGraphData.from_numpy_dict(dl.unlabeled_atoms_to_graph(at, cfg[KEY.CUTOFF])); base.to(dev)
if args.double:
    for k in base.keys():
        if torch.is_tensor(base[k]) and base[k].is_floating_point():
            base[k] = base[k].double()
N, E = int(base[KEY.POS].shape[0]), int(base[KEY.EDGE_IDX].shape[1])
params = [p for p in model.parameters() if p.requires_grad]
names = [n for n, p in model.named_parameters() if p.requires_grad]
torch.manual_seed(0)
dt = torch.float64 if args.double else torch.float32
F0 = torch.randn(N, 3, dtype=dt, device=dev) * 0.1
S0 = torch.randn(max(args.batch, 1) * 6, dtype=dt, device=dev) * 0.01


def step():
    out = model(base.clone())
    e, f, s = out[KEY.PRED_TOTAL_ENERGY], out[KEY.PRED_FORCE], out[KEY.PRED_STRESS]
    loss = (e.sum() / N + 1.0) ** 2 + ((f - F0) ** 2).mean() + 0.01 * ((s.reshape(-1) - S0) ** 2).mean()
    g = torch.autograd.grad(loss, params, allow_unused=True)
    return [t.detach() for t in (e, f, s, loss)], [None if q is None else q.detach() for q in g]


convs = radial_chunk_train.convert(model, args.chunk)
radial_chunk_train.revert(model)
TOL = args.tol if args.tol is not None else (1e-12 if args.double else 1e-5)
res, failed, compared, oom = {}, [], 0, []
for tag in ('plain', 'chunked', 'chunked', 'plain'):
    (radial_chunk_train.convert(model, args.chunk) if tag == 'chunked' else radial_chunk_train.revert(model))
    rec = dict(model=args.model, N=N, E=E, chunk=args.chunk, n_chunks=-(-E // args.chunk), convs=convs, tag=tag,
               device=str(dev), dtype=str(dt))
    try:
        step()   # warm-up (first call of a variant: allocator, kernels)
        if dev.type == 'cuda':
            torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        outs, g = step()
        if dev.type == 'cuda':
            torch.cuda.synchronize(); rec['peak_MiB'] = torch.cuda.max_memory_allocated() / 2 ** 20
        if args.mem:
            ts = []
            for _ in range(args.reps):
                if dev.type == 'cuda':
                    torch.cuda.synchronize()
                t = time.perf_counter(); step()
                if dev.type == 'cuda':
                    torch.cuda.synchronize()
                ts.append(1e3 * (time.perf_counter() - t))
            rec['step_ms'] = statistics.median(ts)
        res[tag] = (outs, g)   # the latest result of each variant
        if 'plain' in res and 'chunked' in res:
            (po, pg), (co, cg) = res['plain'], res['chunked']
            rec['dE'] = float((po[0] - co[0]).abs().max()); rec['dF'] = float((po[1] - co[1]).abs().max())
            rec['dS'] = float((po[2] - co[2]).abs().max()); rec['dloss'] = float((po[3] - co[3]).abs().max())
            worst, wname, nnone = 0.0, '', 0
            for n, a, b in zip(names, pg, cg):
                if (a is None) != (b is None):
                    nnone += 1; continue
                if a is None:
                    continue
                r = float((a - b).abs().max() / a.abs().max().clamp_min(1e-30))
                if r > worst:
                    worst, wname = r, n
            finite = all(bool(torch.isfinite(v).all()) for v in [*po, *co, *(q for q in [*pg, *cg] if q is not None)])
            rec.update(grad_max_rel=worst, grad_worst=wname, grad_defined_mismatch=nnone, finite=finite,
                       n_params=len(names), grad_norm=float(torch.sqrt(sum((q ** 2).sum() for q in pg if q is not None))))
            compared += 1
            if not finite or nnone or not (worst <= TOL):
                failed.append(tag)
    except torch.cuda.OutOfMemoryError as e:
        rec['oom'] = str(e)[:80]; oom.append(tag)
    print('RESULT ' + json.dumps(rec), flush=True)
if oom:
    print(f'SKIPPED (out of memory): {",".join(oom)}', flush=True)
if not compared:
    failed.append('nothing compared')
print('CHECK ' + ('FAILED ' + ','.join(failed) if failed else f'passed (tolerance {TOL:g}, {compared} comparisons)'),
      flush=True)
sys.exit(1 if failed else 0)
