"""Small CPU tests of radial_chunk_train.py's guards (after the audits of 18 Nov 2026):
  1. a structure without edges: same energy and same set of defined parameter gradients as the unchunked model;
  2. a third derivative raises (already when the second is asked with create_graph=True); plain training works;
  3. convert refuses chunk <= 0, a radial network that is not e3nn's FullyConnectedNet, and one whose activation is
     not one of SevenNet's pointwise activations (here a row-coupling one);
  4. autocast (mixed precision) raises;
  5. converting again with another chunk size raises; with the same one it changes nothing;
  6. a hook or an instance-level forward on the radial network is refused;
  7. (0.0.7, per-chunk slices) in float64, the same energies, forces, stress and parameter gradients as the unchunked
     model (largest difference at most 1e-12 of the largest value, and elementwise within 1e-6 relative: float64 rounding
     alone reaches 1e-9 on elements a million times smaller than the largest, even with one chunk; a lost or doubled
     contribution gives order 1) for a batch
     of five structures with atoms that have no neighbour at the start of the batch, inside a structure in the middle
     and at the end, and a one-atom structure without edges between two others: chunk sizes 1, 7 and 40 (below the
     largest degree, 45, so a destination's edges are split across two chunks), 100, exactly the number of edges and
     larger, and the same batch with its edges in a shuffled order (not sorted by destination).
usage: python radial_chunk_train_tests.py   (needs SevenNet on PYTHONPATH; exit status 1 on failure)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from ase import Atoms

import sevenn._keys as KEY
import sevenn.train.dataload as dl
from sevenn.atom_graph_data import AtomGraphData
from sevenn.util import model_from_checkpoint, pretrained_name_to_path

import radial_chunk_train as rct

ok = True
model, cfg = model_from_checkpoint(pretrained_name_to_path('7net-0'), enable_flash=False, enable_cueq=False)
model.train(); model.set_is_batch_data(False)
params = [p for p in model.parameters() if p.requires_grad]


def graph(at):
    return AtomGraphData.from_numpy_dict(dl.unlabeled_atoms_to_graph(at, cfg[KEY.CUTOFF]))


# 1. no edges
far = Atoms('ZrO', positions=[[1, 1, 1], [31, 31, 31]], cell=[60, 60, 60], pbc=True)
res = {}
for tag in ('plain', 'chunked'):
    (rct.convert(model, 100) if tag == 'chunked' else rct.revert(model))
    out = model(graph(far))
    loss = out[KEY.PRED_TOTAL_ENERGY].sum() + (out[KEY.PRED_FORCE] ** 2).sum()
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    res[tag] = (float(out[KEY.PRED_TOTAL_ENERGY].sum()), [q is None for q in gs])
same = res['plain'][0] == res['chunked'][0] and res['plain'][1] == res['chunked'][1]
print(f'1. no edges: energy {res["plain"][0]:.6f} / {res["chunked"][0]:.6f}, undefined gradients '
      f'{sum(res["plain"][1])} / {sum(res["chunked"][1])} -> {"ok" if same else "FAILED"}')
ok &= same

# 2. third derivative refused
rct.convert(model, 100)
at = Atoms('Zr4O8', cell=[5.1, 5.1, 5.2], pbc=True,
           scaled_positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]] +
           [[x, y, z] for x in (0.25, 0.75) for y in (0.25, 0.75) for z in (0.25, 0.75)])
at.rattle(0.05, seed=3)
out = model(graph(at))
loss = (out[KEY.PRED_FORCE] ** 2).sum()
try:   # the double backward with create_graph=True could only serve a third derivative: refused there
    g = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
    k = next(i for i, q in enumerate(g) if q is not None and q.requires_grad)
    torch.autograd.grad(g[k].sum(), params, allow_unused=True)
    print('2. third derivative: no error raised -> FAILED'); ok = False
except RuntimeError as e:
    hit = 'beyond the second' in str(e)
    print(f'2. third derivative: RuntimeError ({"expected message" if hit else str(e)[:80]}) -> {"ok" if hit else "FAILED"}')
    ok &= hit
g2 = torch.autograd.grad((model(graph(at))[KEY.PRED_FORCE] ** 2).sum(), params, allow_unused=True)
print(f'2b. ordinary training gradient (no create_graph): {sum(q is not None for q in g2)} defined -> ok')
rct.revert(model)

# 3. refusals at conversion
for what, fn in [('chunk 0', lambda: rct.convert(model, 0))]:
    try:
        fn(); print(f'3. {what}: accepted -> FAILED'); ok = False
    except ValueError:
        print(f'3. {what}: refused -> ok')
conv = next(m for m in model.modules() if type(m).__name__ == 'IrrepsConvolution')
saved = conv.weight_nn
conv.weight_nn = torch.nn.Sequential(torch.nn.Linear(8, 8))
try:
    rct.convert(model, 100); print('3. non-e3nn radial network: accepted -> FAILED'); ok = False
except ValueError:
    print('3. non-e3nn radial network: refused -> ok')
conv.weight_nn = saved
from e3nn.nn import FullyConnectedNet
conv.weight_nn = FullyConnectedNet([saved.hs[0], 4, saved.hs[-1]], act=lambda t: t - t.mean(dim=0))   # couples rows
try:
    rct.convert(model, 100); print('3. row-coupling activation: accepted -> FAILED'); ok = False
except ValueError:
    print('3. row-coupling activation: refused -> ok')
conv.weight_nn = saved

# 4. autocast refused (the backward recomputation would run outside it): one converted convolution is called directly
# under autocast with the inputs it received in a normal call, so the result does not depend on how other SevenNet
# layers behave under autocast
rct.convert(model, 100)
conv0 = next(m for m in model.modules() if isinstance(m, rct._ChunkedTrainMixin))
seen = {}
hook = conv0.register_forward_pre_hook(lambda mod, inp: seen.setdefault('data', {k: inp[0][k] for k in inp[0].keys()}))
model(graph(at))
hook.remove()
try:
    with torch.autocast('cpu', dtype=torch.bfloat16):
        conv0(dict(seen['data']))
    print('4. autocast: accepted -> FAILED'); ok = False
except RuntimeError as e:
    hit = 'autocast' in str(e)
    print(f'4. autocast: RuntimeError -> {"ok" if hit else "FAILED: " + str(e)[:80]}'); ok &= hit
rct.revert(model)

# 5. converting again
rct.convert(model, 100)
try:
    rct.convert(model, 128); print('5. another chunk size: accepted -> FAILED'); ok = False
except ValueError:
    print('5. another chunk size: refused -> ok')
again = rct.convert(model, 100) == 0
print(f'5. same chunk size: nothing converted again -> {"ok" if again else "FAILED"}'); ok &= again
rct.revert(model)

# 6. hooks and overridden forwards
net = next(m for m in model.modules() if type(m).__name__ == 'IrrepsConvolution').weight_nn
for what in ('forward hook', 'forward override'):
    if what == 'forward hook':
        h = net.register_forward_hook(lambda mod, inp, out: out - out.mean(0))
    else:
        net.forward = net.forward
    try:
        rct.convert(model, 100); print(f'6. {what}: accepted -> FAILED'); ok = False
        rct.revert(model)
    except ValueError:
        print(f'6. {what}: refused -> ok')
    if what == 'forward hook':
        h.remove()
    else:
        del net.forward
# 7. float64: chunked (slices) == unchunked, batch with isolated atoms and an edgeless structure, several chunk sizes
# (destinations split across chunks), shuffled edges
from torch_geometric.data import Batch
from sevenn.model_build import build_E3_equivariant_model
from sevenn.nn.node_embedding import OnehotEmbedding

sd = {k: v.double() if v.is_floating_point() else v for k, v in model.state_dict().items()}
torch.set_default_dtype(torch.float64)
m64 = build_E3_equivariant_model(cfg); m64.load_state_dict(sd)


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
m64.train(); m64.set_is_batch_data(True)
p64 = [q for q in m64.parameters() if q.requires_grad]
def _alone(sym):   # a one-atom structure: no edges
    return Atoms(sym, positions=[[5, 5, 5]], cell=[30, 30, 30], pbc=True)


def _cluster(rep, seed, far_at):   # a rattled cluster with one Zr far from it (no neighbour), at index far_at
    a = at.repeat(rep); a.rattle(0.05, seed=seed)
    a = a.copy(); a.set_cell([30, 30, 30], scale_atoms=False)
    far_zr = Atoms('Zr', positions=[[20, 20, 20]])
    return a[:far_at] + far_zr + a[far_at:]


# isolated atoms: the first atom of the batch, one inside structure 2 (index 3), the last atom of the batch; structure
# 3 has no edges at all
alln = [_alone('O'), _cluster((1, 1, 1), 10, 3), _alone('Zr'), at.repeat((2, 1, 1)), _cluster((1, 1, 1), 12, len(at))]
alln[3].rattle(0.05, seed=11)
structs = [graph(a) for a in alln]
data0 = Batch.from_data_list(structs)
for k in data0.keys():   # the graphs are built in float32: cast as radial_chunk_train_check.py does
    if torch.is_tensor(data0[k]) and data0[k].is_floating_point():
        data0[k] = data0[k].double()
E = int(data0[KEY.EDGE_IDX].shape[1])
_dst = data0[KEY.EDGE_IDX][1]
_deg = torch.bincount(_dst, minlength=int(data0[KEY.NODE_FEATURE].shape[0]))
_iso = torch.nonzero(_deg == 0).flatten().tolist()
print(f'7. batch: {int(_deg.numel())} atoms, {E} edges, degree {int(_deg[_deg > 0].min())}-{int(_deg.max())}, '
      f'atoms without edges {_iso}')


def shuffled(d):
    perm = torch.randperm(E, generator=torch.Generator().manual_seed(7))
    d = d.clone()
    for k in d.keys():
        v = d[k]
        if torch.is_tensor(v) and k == KEY.EDGE_IDX:
            d[k] = v[:, perm]
        elif torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == E and k != KEY.POS:
            d[k] = v[perm]
    return d


def step64(d):
    out = m64(d.clone())
    loss = out[KEY.PRED_TOTAL_ENERGY].sum() + (out[KEY.PRED_FORCE] ** 2).sum() + (out[KEY.PRED_STRESS] ** 2).sum()
    gs = torch.autograd.grad(loss, p64, allow_unused=True)
    return [out[KEY.PRED_TOTAL_ENERGY].detach(), out[KEY.PRED_FORCE].detach(), out[KEY.PRED_STRESS].detach()], gs


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def elem(a, b):   # elementwise relative difference; values below 1e-12 of the largest are compared absolutely
    floor = 1e-12 * float(b.abs().max().clamp_min(1e-300))
    return float(((a - b).abs() / b.abs().clamp_min(floor)).max())


rct.revert(m64)
ref, gref = step64(data0)
iso_f = ref[1][_iso].abs().max()
print(f'7. unchunked: largest force on an atom without edges {float(iso_f):.1e}')
ds = shuffled(data0)
for tag, chunk, d in [('chunk 1', 1, data0), ('chunk 7', 7, data0), ('chunk 40', 40, data0),
                      ('chunk 100', 100, data0), (f'chunk = {E} edges', E, data0), (f'chunk = {E + 5}', E + 5, data0),
                      ('chunk 7, shuffled edges', 7, ds), ('chunk 40, shuffled edges', 40, ds)]:
    rct.revert(m64); rct.convert(m64, chunk)
    pred, gs = step64(d)
    pairs_g = [(q, r) for q, r in zip(gs, gref) if q is not None and r is not None]
    worst_out = max(rel(a, b) for a, b in zip(pred, ref))
    worst_g = max(rel(q, r) for q, r in pairs_g)
    el = max([elem(a, b) for a, b in zip(pred, ref)] + [elem(q, r) for q, r in pairs_g])
    undefined = sum((q is None) != (r is None) for q, r in zip(gs, gref))
    good = worst_out < 1e-12 and worst_g < 1e-12 and el < 1e-6 and undefined == 0
    print(f'7. {tag:26}: outputs {worst_out:.1e}, gradients {worst_g:.1e}, elementwise {el:.1e}, '
          f'{undefined} defined in one only -> {"ok" if good else "FAILED"}')
    ok &= good
rct.revert(m64)
print('TESTS', 'passed' if ok else 'FAILED')
sys.exit(0 if ok else 1)
