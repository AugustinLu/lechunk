"""Study prototype: SevenNet convolutions whose last radial layer runs inside flashtp_gen::radial_tp, chunk by chunk.

The per-edge tensor-product weights (edges x weights, 960 floats per edge for PM-S's last layer) are then never stored
for the whole system: only the radial hidden features (edges x 64) are. Inference only (energy, forces, stress).
Needs the FlashTP branch with backend codegen (FLASHTP_BACKEND=codegen) on PYTHONPATH.

    import radial_chunk_patch; radial_chunk_patch.convert(model)      # an already built SevenNet model
    python deploy_chunked.py CHECKPOINT OUT [--parallel] [--chunk N]  # sevenn deploy with the patch applied

Whole radial network (convert(..., whole_mlp=True), deploy_chunked.py --whole-mlp): the operator
flashtp_gen::radial_mlp_tp also runs the two SiLU hidden layers per chunk, so only the radial basis (edges x 8) is
kept for the backward pass instead of the hidden activations. Only SevenNet's standard radial network is accepted
(checked by type, not by name): e3nn FullyConnectedNet layers [nb, k1, k2, P] whose two hidden layers use e3nn's
normalize2mom of plain SiLU (torch.nn.functional.silu or torch.nn.SiLU) and hold no parameter but their weight, and
a last linear layer without activation. Anything else raises ValueError.

Chunk size: by default chosen per convolution from a byte budget, chunk = budget / (4 (P + extra)), at least 32,768
edges (FLASHTP_RADIAL_CHUNK_BYTES, default 2 GiB); an explicit edge count overrides it. extra = 0 for the last-layer
operator and 2 (k1 + k2) for the whole-network operator (its hidden pre-activations and activations). The budget is
not the peak: in the backward pass the chunk's weights and their gradient are both alive, so the peak workspace is
about 4 (2 P + extra) bytes per edge, 1.8-2x the budget (PM-S last layer: 3.6 GiB for the 2 GiB default).

Notes: convert() is meant to run just before scripting (deploy). The converted module registers the radial
network's parameters under more paths, as aliases of the same Parameters in `weight_nn`: `weight_nn_hidden.*` (the
hidden layers) and `w_last` (last layer), or with whole_mlp `w_1`, `w_2` and `w_last`; its state dict has these
extra keys, so load checkpoints before converting. Converting again with the same settings changes nothing; with
other settings (mode, chunk, local_out) it raises ValueError, as does a convolution with hooks or an instance-level
forward on itself, its radial network or its tensor product (they would be dropped or act differently). Second
derivatives (training) are refused by the operator.
"""
# The convolution forward below is adapted from SevenNet (sevenn/nn/convolution.py), Copyright (c) 2024 Yutack
# Park, MIT licence: see LICENSE.SevenNet. The rest is LeChunk, MIT licence: see LICENSE.
import os
from typing import Dict

import torch

import sevenn._keys as KEY
from sevenn.nn.convolution import IrrepsScatterGatterFusedConvolution


class ChunkedRadialConvolution(IrrepsScatterGatterFusedConvolution):
    tp_key: str
    w_last_scale: float
    radial_chunk: int

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = data[self.key_x]
        h = self.weight_nn_hidden(data[self.key_weight_input])

        if self.is_parallel:
            x = torch.cat([x, data[KEY.NODE_FEATURE_GHOST]])

        edge_src = data[self.key_edge_idx][1]
        edge_dst = data[self.key_edge_idx][0]
        edge_filter = data[self.key_filter]

        if edge_src.numel() == 0:
            # keep the node features, filter and radial weights in the autograd graph (zero gradients)
            x = x.new_zeros(x.shape[0], self._out_dim) + (x.sum() + edge_filter.sum() + h.sum() + self.w_last.sum()) * 0
        else:
            x = torch.ops.flashtp_gen.radial_tp(
                self.tp_key, x, edge_filter, h, self.w_last, self.w_last_scale,
                edge_src.to(torch.int32), edge_dst.to(torch.int32), self.radial_chunk,
            )

        x = x.div(self.denominator)

        if self.is_parallel:
            x = torch.tensor_split(x, data[KEY.NLOCAL])[0]
        data[self.key_x] = x
        return data


class ChunkedRadialMLPConvolution(ChunkedRadialConvolution):
    w_a1: float
    w_b1: float
    w_a2: float
    w_b2: float
    local_out: bool

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = data[self.key_x]
        basis = data[self.key_weight_input]

        if self.is_parallel:
            x = torch.cat([x, data[KEY.NODE_FEATURE_GHOST]])

        edge_src = data[self.key_edge_idx][1]
        edge_dst = data[self.key_edge_idx][0]
        edge_filter = data[self.key_filter]

        if edge_src.numel() == 0:
            # keep the node features, filter, basis and all three radial weights in the autograd graph (zero gradients)
            x = x.new_zeros(x.shape[0], self._out_dim) + (
                x.sum() + edge_filter.sum() + basis.sum() + self.w_1.sum() + self.w_2.sum() + self.w_last.sum()) * 0
        elif self.is_parallel and self.local_out:
            # destinations are local atoms (edges are built around local centres), ghosts are sources only: write
            # only the nlocal output rows instead of rows for every graph node that the split below would discard
            x = torch.ops.flashtp_gen.radial_mlp_tp_out(
                self.tp_key, x, edge_filter, basis, self.w_1, self.w_2, self.w_last,
                self.w_a1, self.w_b1, self.w_a2, self.w_b2, self.w_last_scale,
                edge_src.to(torch.int32), edge_dst.to(torch.int32), self.radial_chunk,
                int(data[KEY.NLOCAL].item()),
            )
        else:
            x = torch.ops.flashtp_gen.radial_mlp_tp(
                self.tp_key, x, edge_filter, basis, self.w_1, self.w_2, self.w_last,
                self.w_a1, self.w_b1, self.w_a2, self.w_b2, self.w_last_scale,
                edge_src.to(torch.int32), edge_dst.to(torch.int32), self.radial_chunk,
            )

        x = x.div(self.denominator)

        if self.is_parallel:
            x = torch.tensor_split(x, data[KEY.NLOCAL])[0]
        data[self.key_x] = x
        return data


MIN_CHUNK = 32768


def chunk_for(P: int, chunk: int = None, chunk_bytes: int = None, extra: int = 0) -> int:
    """Edges per chunk for a layer with P weights per edge: explicit `chunk`, else budget / (4 (P + extra))
    (>= MIN_CHUNK); extra = per-edge floats of the hidden layers when they are recomputed too."""
    if chunk is not None:
        if int(chunk) <= 0:
            raise ValueError(f'radial_chunk_patch: chunk must be a positive number of edges, got {chunk}')
        return int(chunk)
    if chunk_bytes is None:
        env = os.environ.get('FLASHTP_RADIAL_CHUNK_BYTES', '')
        chunk_bytes = int(env) if env.strip() else 2 ** 31
    if int(chunk_bytes) <= 0:
        raise ValueError(f'radial_chunk_patch: the chunk budget must be a positive number of bytes, got {chunk_bytes}')
    return max(MIN_CHUNK, int(chunk_bytes) // (4 * (P + extra)))


_HOOKS = ('_forward_pre_hooks', '_forward_hooks', '_backward_pre_hooks', '_backward_hooks')
_GLOBAL_HOOKS = ('_global_forward_pre_hooks', '_global_forward_hooks', '_global_backward_pre_hooks',
                 '_global_backward_hooks')


def global_hooks() -> list:
    """Process-wide module hooks (torch.nn.modules.module.register_module_*_hook) that are registered now."""
    from torch.nn.modules import module as tm
    return [h.strip('_') for h in _GLOBAL_HOOKS if getattr(tm, h, None)]


def refuse_hooks(m: torch.nn.Module, who: str) -> None:
    """ValueError if a convolution, its radial network or its tensor product has hooks or a forward of its own. The
    chunked forwards bypass these modules or call them once per chunk, and replace the class's forward: such hooks
    and overrides would be lost, or would see chunks instead of the whole. Hooks added after converting are not seen."""
    for o in (m, *m.weight_nn.modules(), *m.convolution.modules()):
        found = [h.strip('_') for h in _HOOKS if getattr(o, h, None)]
        own = getattr(o, '__dict__', {}).get('forward')
        # a TorchScript module (e.g. e3nn 0.5's compiled tensor product) keeps its own forward there: that is no override
        if own is not None and not (isinstance(o, torch.jit.ScriptModule) and isinstance(own, torch.ScriptMethod)):
            found.append('a forward set on the instance')
        if found:
            raise ValueError(f'{who}: {type(o).__name__} has {", ".join(found)}; chunking would drop it or change what '
                             f'it does. Remove it before converting')
    g = global_hooks()
    if g:   # a warning, not a refusal: profilers and debuggers register such hooks
        import warnings
        warnings.warn(f'{who}: process-wide module hooks are registered ({", ".join(g)}): in the converted convolutions '
                      'they see the radial network once per chunk, or not at all', stacklevel=2)


def _plain_layer(L, act: bool) -> bool:
    """An e3nn FullyConnectedNet layer whose only parameter is its 2-D weight; with act, the activation is e3nn's
    normalize2mom of plain SiLU without parameters; without, no activation."""
    from e3nn.math import normalize2mom
    from e3nn.nn._fc import _Layer
    if type(L) is not _Layer or L.weight.dim() != 2 or [p for p in L.parameters() if p is not L.weight]:
        return False
    if not act:
        return L.act is None
    a = L.act
    return (type(a) is normalize2mom and not list(a.parameters()) and
            (a.f is torch.nn.functional.silu or type(a.f) is torch.nn.SiLU))


def convert(model: torch.nn.Module, chunk: int = None, chunk_bytes: int = None, whole_mlp: bool = False,
            local_out: bool = False) -> int:
    """Turn every fused convolution of model (codegen backend) into a ChunkedRadialConvolution (or, with whole_mlp,
    a ChunkedRadialMLPConvolution), in place. Returns the number converted; each converted module records its chunk
    in `radial_chunk`. local_out (whole_mlp only; used by parallel models): the operator writes only the local rows
    (flashtp_gen::radial_mlp_tp_out), not rows for the ghost atoms that the parallel model discards."""
    if local_out and not whole_mlp:
        raise ValueError('radial_chunk_patch: local_out needs whole_mlp')
    from e3nn.nn import FullyConnectedNet
    plans = []   # every module is checked before any is changed
    for m in model.modules():
        if isinstance(m, ChunkedRadialConvolution):
            if isinstance(m, ChunkedRadialMLPConvolution) != whole_mlp:
                raise ValueError(f'radial_chunk_patch: {type(m).__name__} already converted in the other mode')
            extra = 2 * (m.w_1.shape[1] + m.w_2.shape[1]) if whole_mlp else 0
            want = chunk_for(m.w_last.shape[1], chunk, chunk_bytes, extra)
            if want != m.radial_chunk or (whole_mlp and bool(local_out) != m.local_out):
                raise ValueError(
                    f'radial_chunk_patch: already converted with chunk={m.radial_chunk}, '
                    f'local_out={getattr(m, "local_out", False)}; cannot convert again with chunk={want}, '
                    f'local_out={bool(local_out)}: build the model again')
            continue
        if type(m) is not IrrepsScatterGatterFusedConvolution:
            if isinstance(m, IrrepsScatterGatterFusedConvolution) and not isinstance(m, ChunkedRadialConvolution):
                import warnings
                warnings.warn(f'radial_chunk_patch: subclass {type(m).__name__} left unchanged')
            continue
        if not hasattr(m.convolution, 'key'):
            raise ValueError('radial_chunk_patch: needs the generated kernels (FLASHTP_BACKEND=codegen)')
        if type(m.weight_nn) is not FullyConnectedNet:
            raise ValueError(f'radial_chunk_patch: the radial network must be e3nn\'s FullyConnectedNet, got '
                             f'{type(m.weight_nn).__name__}')
        refuse_hooks(m, 'radial_chunk_patch')
        layers = list(m.weight_nn.children())
        if not layers or not _plain_layer(layers[-1], False):
            raise ValueError(f'radial_chunk_patch: the radial network must end in a plain e3nn linear layer (weight '
                             f'only, no activation), got {layers[-1] if layers else "no layer"}')
        last = layers[-1]
        plan = dict(w_last=last.weight, w_last_scale=float((last.h_in * last.var_in / last.var_out) ** -0.5),
                    tp_key=m.convolution.key)
        if whole_mlp:
            ok = (len(layers) == 3 and _plain_layer(layers[0], True) and _plain_layer(layers[1], True) and
                  layers[0].weight.shape[1] == layers[1].weight.shape[0] and
                  layers[1].weight.shape[1] == last.weight.shape[0])
            if not ok:
                raise ValueError(f'radial_chunk_patch: whole_mlp needs SevenNet\'s radial network (e3nn layers '
                                 f'[nb, k1, k2, P], normalised plain SiLU, weights only), got {layers}')
            h1, h2 = layers[:2]
            (a1, b1), (a2, b2) = [
                (float((L.h_in * L.var_in) ** -0.5), float((1.0 if L.act._is_id else L.act.cst) * L.var_out ** 0.5))
                for L in (h1, h2)]
            plan.update(w_1=h1.weight, w_2=h2.weight, w_a1=a1, w_b1=b1, w_a2=a2, w_b2=b2,   # same Parameters
                        radial_chunk=chunk_for(last.weight.shape[1], chunk, chunk_bytes,
                                               2 * (h1.weight.shape[1] + h2.weight.shape[1])),
                        local_out=bool(local_out))
            cls = ChunkedRadialMLPConvolution
        else:
            plan.update(weight_nn_hidden=torch.nn.Sequential(*layers[:-1]),
                        radial_chunk=chunk_for(last.weight.shape[1], chunk, chunk_bytes))
            cls = ChunkedRadialConvolution
        plans.append((m, plan, cls))
    for m, plan, cls in plans:
        for k, v in plan.items():
            setattr(m, k, v)            # w_last, w_1, w_2: the same Parameters as weight_nn's layers
        m.__class__ = cls
    return len(plans)
