"""Small CPU tests of radial_chunk_train.py's guards (after the audits of 18 Nov 2026):
  1. a structure without edges: same energy and same set of defined parameter gradients as the unchunked model;
  2. a third derivative raises (already when the second is asked with create_graph=True); plain training works;
  3. convert refuses chunk <= 0, a radial network that is not e3nn's FullyConnectedNet, and one whose activation is
     not one of SevenNet's pointwise activations (here a row-coupling one);
  4. autocast (mixed precision) raises;
  5. converting again with another chunk size raises; with the same one it changes nothing;
  6. a hook or an instance-level forward on the radial network is refused.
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
print('TESTS', 'passed' if ok else 'FAILED')
sys.exit(0 if ok else 1)
