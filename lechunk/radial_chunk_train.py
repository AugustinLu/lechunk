"""Study prototype: SevenNet convolutions chunked over edges for TRAINING (energy, force and stress losses).

The inference operators (radial_chunk_patch.py, flashtp_gen::radial_tp / radial_mlp_tp) refuse second derivatives,
so training kept the per-edge radial weights (edges x P floats) and the radial network's activations for the whole
system. Here each convolution is an autograd Function pair that never keeps them:
  forward          output = sum over chunks of edges of conv(x, filter_c, weight_nn(basis_c)), computed without a graph;
                   saved: x, filter, basis and the radial network's parameters (all alive anyway);
  first backward   (forces and stress; also the energy loss) a second Function: each chunk is recomputed with a local
                   graph, differentiated, and the graph freed; saved: the same inputs and dL/d(output);
  double backward  (the force and stress losses, through create_graph) each chunk is recomputed once more, its first
                   derivatives built with create_graph, and those differentiated again; again one chunk at a time.
Peak memory per convolution is then one chunk's weights and activations (plus their graph), not the whole system's.
The cost: the convolution and the radial network run once in the forward, twice in the first backward pass (forward
of the chunk + its backward) and three times in the double backward.

Any backend whose convolution is differentiable twice works, because each chunk calls the module's own submodules:
e3nn (IrrepsConvolution: TensorProduct on gathered edges + scatter) or the fused path
(IrrepsScatterGatterFusedConvolution: FlashTP's uvu_TP or the generated kernels with FLASHTP_BACKEND=codegen).
Parameters stay the module's own (weight_nn's), so the state dict and checkpoints are unchanged.

    import radial_chunk_train; radial_chunk_train.convert(model, chunk=32768)   # in place; returns the count
Serial models only (no ghost atoms). Python only (not TorchScript): deploy with radial_chunk_patch.py instead.
Refused at conversion: trainable parameters inside the convolution, a radial network that is not e3nn's
FullyConnectedNet of plain layers with one of SevenNet's pointwise activations, or has buffers, parallel models,
chunk <= 0, hooks or an instance-level forward on the convolution, its radial network or its tensor
product. Autocast (mixed precision) raises. Third derivatives raise. Edge indices go through
save_for_backward, so changing them in place between passes raises PyTorch's version error.
"""
# The convolution forward below is adapted from SevenNet (sevenn/nn/convolution.py), Copyright (c) 2024 Yutack
# Park, MIT licence: see LICENSE.SevenNet. The rest is LeChunk, MIT licence: see LICENSE.
from typing import List

import torch
from torch.func import functional_call

import sevenn._keys as KEY
from sevenn.nn.convolution import IrrepsConvolution, IrrepsScatterGatterFusedConvolution

from radial_chunk_patch import refuse_hooks


def _chunk_out(mod, names, x, filt, basis, params, src, dst):
    """One chunk's contribution to the convolution output (rows = all nodes), with the module's own submodules."""
    w = functional_call(mod.weight_nn, dict(zip(names, params)), (basis,))
    if mod._fused:
        return mod.convolution(x, filt, w, src.to(torch.int32), dst.to(torch.int32))
    msg = mod.convolution(x[src], filt, w)
    return torch.zeros(x.shape[0], msg.shape[1], dtype=msg.dtype, device=msg.device).index_add(0, dst, msg)


def _ranges(E, chunk):
    return [(a, min(a + chunk, E)) for a in range(0, E, chunk)]


def _leaf(t):
    return t.detach().requires_grad_(True)


class _Fwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mod, names, src, dst, chunk, x, filt, basis, *params):
        out = None
        with torch.no_grad():
            for a, b in _ranges(src.shape[0], chunk):
                o = _chunk_out(mod, names, x, filt[a:b], basis[a:b], params, src[a:b], dst[a:b])
                out = o if out is None else out.add_(o)
        ctx.mod, ctx.names, ctx.chunk = mod, names, chunk
        ctx.save_for_backward(src, dst, x, filt, basis, *params)   # indices too: in-place changes raise
        return out

    @staticmethod
    def backward(ctx, gout):
        src, dst, x, filt, basis, *params = ctx.saved_tensors
        grads = _Bwd.apply(ctx.mod, ctx.names, src, dst, ctx.chunk, gout, x, filt, basis, *params)
        return (None, None, None, None, None) + tuple(grads)


class _Bwd(torch.autograd.Function):
    """First derivatives of _Fwd's output (given dL/dout) with respect to x, filter, basis and the parameters."""

    @staticmethod
    def forward(ctx, mod, names, src, dst, chunk, gout, x, filt, basis, *params):
        gx = torch.zeros_like(x)
        gf = torch.zeros_like(filt)
        gb = torch.zeros_like(basis)
        gp = [torch.zeros_like(p) for p in params]
        for a, b in _ranges(src.shape[0], chunk):
            with torch.enable_grad():
                xl, fl, bl = _leaf(x), _leaf(filt[a:b]), _leaf(basis[a:b])
                pl = [_leaf(p) for p in params]
                o = _chunk_out(mod, names, xl, fl, bl, pl, src[a:b], dst[a:b])
                g = torch.autograd.grad(o, [xl, fl, bl, *pl], gout, allow_unused=True)
            if g[0] is not None:
                gx.add_(g[0])
            if g[1] is not None:
                gf[a:b] = g[1]
            if g[2] is not None:
                gb[a:b] = g[2]
            for acc, q in zip(gp, g[3:]):
                if q is not None:
                    acc.add_(q)
        ctx.mod, ctx.names, ctx.chunk = mod, names, chunk
        ctx.save_for_backward(src, dst, gout, x, filt, basis, *params)
        return (gx, gf, gb, *gp)

    @staticmethod
    def backward(ctx, ggx, ggf, ggb, *ggp):
        if torch.is_grad_enabled():   # called with create_graph=True: a third derivative was requested
            raise RuntimeError('radial_chunk_train: derivatives beyond the second are not implemented')
        src, dst, gout, x, filt, basis, *params = ctx.saved_tensors
        mod, names = ctx.mod, ctx.names
        d_gout = torch.zeros_like(gout)
        dx = torch.zeros_like(x)
        df = torch.zeros_like(filt)
        db = torch.zeros_like(basis)
        dp = [torch.zeros_like(p) for p in params]
        for a, b in _ranges(src.shape[0], ctx.chunk):
            incoming = [ggx, None if ggf is None else ggf[a:b], None if ggb is None else ggb[a:b], *ggp]
            if all(t is None for t in incoming):
                continue
            with torch.enable_grad():
                gl, xl, fl, bl = _leaf(gout), _leaf(x), _leaf(filt[a:b]), _leaf(basis[a:b])
                pl = [_leaf(p) for p in params]
                ins = [xl, fl, bl, *pl]
                o = _chunk_out(mod, names, xl, fl, bl, pl, src[a:b], dst[a:b])
                g = torch.autograd.grad(o, ins, gl, create_graph=True, allow_unused=True)
                outs, gos = [], []
                for gi, ti in zip(g, incoming):
                    if gi is not None and ti is not None and gi.requires_grad:
                        outs.append(gi); gos.append(ti)
                if not outs:
                    continue
                h = torch.autograd.grad(outs, [gl, *ins], gos, allow_unused=True)
            if h[0] is not None:
                d_gout.add_(h[0])
            if h[1] is not None:
                dx.add_(h[1])
            if h[2] is not None:
                df[a:b] += h[2]
            if h[3] is not None:
                db[a:b] += h[3]
            for acc, q in zip(dp, h[4:]):
                if q is not None:
                    acc.add_(q)
        return (None, None, None, None, None, d_gout, dx, df, db, *dp)


def _autocast_on() -> bool:
    for dev in ('cuda', 'cpu'):
        try:
            if torch.is_autocast_enabled(dev):
                return True
        except TypeError:                       # PyTorch before 2.4: no device argument
            return bool(torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled())
    return False


class _ChunkedTrainMixin:
    def forward(self, data):
        x = data[self.key_x]
        if self.is_parallel:
            raise NotImplementedError('radial_chunk_train: serial models only')
        if _autocast_on():
            raise RuntimeError('radial_chunk_train: autocast (mixed precision) is not supported: the backward pass '
                               'recomputes each chunk outside the autocast context; train in float32 or float64')
        edge_src = data[self.key_edge_idx][1]
        edge_dst = data[self.key_edge_idx][0]
        filt = data[self.key_filter]
        basis = data[self.key_weight_input]
        names: List[str] = [n for n, _ in self.weight_nn.named_parameters()]
        params = [p for _, p in self.weight_nn.named_parameters()]
        if edge_src.numel() == 0:
            out = x.new_zeros(x.shape[0], self._chunk_out_dim)
            out = out + (x.sum() + filt.sum() + basis.sum() + sum(p.sum() for p in params)) * 0
        else:
            out = _Fwd.apply(self, names, edge_src, edge_dst, self.train_chunk, x, filt, basis, *params)
        data[self.key_x] = out.div(self.denominator)
        return data


class ChunkedTrainFusedConvolution(_ChunkedTrainMixin, IrrepsScatterGatterFusedConvolution):
    pass


class ChunkedTrainConvolution(_ChunkedTrainMixin, IrrepsConvolution):
    pass


def _check(m):
    """Refuse what the chunked Functions cannot reproduce: hooks and overridden forwards (they would act on chunks,
    or be lost), parameters inside the convolution (they would get no
    gradient across the Function boundary), buffers or row-coupling layers in the radial network (recomputing a
    chunk must give exactly the rows of the whole), and a parallel model."""
    refuse_hooks(m, 'radial_chunk_train')
    if any(p.requires_grad for p in m.convolution.parameters()):
        raise ValueError(f'radial_chunk_train: {type(m.convolution).__name__} has trainable parameters of its own')
    if list(m.weight_nn.buffers()):
        raise ValueError('radial_chunk_train: the radial network has buffers (e.g. BatchNorm); not supported')
    from e3nn.math import normalize2mom
    from e3nn.nn import FullyConnectedNet
    from e3nn.nn._fc import _Layer
    import sevenn._const as _C
    if type(m.weight_nn) is not FullyConnectedNet:
        raise ValueError(f'radial_chunk_train: radial network {type(m.weight_nn).__name__} is not e3nn FullyConnectedNet')
    # every layer must act row by row, deterministically: e3nn's layer with its weight only, and no activation or
    # e3nn's normalize2mom of one of SevenNet's pointwise activations (a custom activation could couple rows)
    pointwise = list(_C.ACTIVATION.values())
    for L in m.weight_nn.children():
        a = L.act if type(L) is _Layer else None
        f = getattr(a, 'f', None)
        ok = (type(L) is _Layer and not [p for p in L.parameters() if p is not L.weight] and
              (a is None or (type(a) is normalize2mom and not list(a.parameters()) and
                             (any(f is g for g in pointwise) or
                              type(f) in (torch.nn.SiLU, torch.nn.ReLU, torch.nn.Tanh, torch.nn.Sigmoid)))))
        if not ok:
            raise ValueError(f'radial_chunk_train: radial layer {L} is not one of SevenNet\'s standard layers '
                             f'(e3nn layer, weight only, pointwise activation); not supported')
    if m.is_parallel:
        raise ValueError('radial_chunk_train: serial models only')


def convert(model: torch.nn.Module, chunk: int = 32768) -> int:
    """Turn every SevenNet convolution of model (e3nn or fused) into its chunked training version, in place."""
    if int(chunk) <= 0:
        raise ValueError(f'radial_chunk_train: chunk must be a positive number of edges, got {chunk}')
    todo = [m for m in model.modules() if type(m) in (IrrepsScatterGatterFusedConvolution, IrrepsConvolution)]
    other = {m.train_chunk for m in model.modules()
             if isinstance(m, _ChunkedTrainMixin) and m.train_chunk != int(chunk)}
    if other:
        raise ValueError(f'radial_chunk_train: already converted with {sorted(other)} edges per chunk; call revert() '
                         f'before converting with {int(chunk)}')
    for m in todo:
        _check(m)
    n = 0
    for m in todo:
        if type(m) is IrrepsScatterGatterFusedConvolution:
            m._fused, m.__class__ = True, ChunkedTrainFusedConvolution
            m._chunk_out_dim = m._out_dim
        elif type(m) is IrrepsConvolution:
            m._fused, m.__class__ = False, ChunkedTrainConvolution
            m._chunk_out_dim = m.convolution.irreps_out.dim
        else:
            continue
        m.train_chunk = int(chunk)
        n += 1
    return n


def revert(model: torch.nn.Module) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, ChunkedTrainFusedConvolution):
            m.__class__ = IrrepsScatterGatterFusedConvolution; n += 1
        elif isinstance(m, ChunkedTrainConvolution):
            m.__class__ = IrrepsConvolution; n += 1
    return n


__all__ = ['convert', 'revert', 'KEY']
