"""Experimental: per-layer generated CUDA kernels for FlashTP's uvu tensor product (forward, backward, double backward).

Same math, layouts and parallel decomposition as FlashTP's sptp_exp_opt_large kernels (one warp per edge run and
exec = (in1 irrep, 32-channel chunk), lane = channel), but generated for one layer at construction time:
  * path structure, Clebsch-Gordan values and path weights are compiled in as literals, so every per-lane value
    (in1 slice, in2, accumulators) lives in registers: no shared memory, no __constant__ uploads, no per-call setup;
  * a warp handles RUN consecutive edges; with edges ordered by destination (SevenNet's order) the output and dF/dO
    sums for one destination stay in registers and are written once per destination run instead of once per edge,
    and dL/dO at the destination is loaded once per run;
  * dL/din2 of every exec is added into one (edges, in2) array (no (edges, execs*in2) buffer and no extra sum).
Any edge order is correct; destination order only makes it faster.
Kernels are compiled with torch.utils.cpp_extension.load_inline (cached by layer signature).
"""
import hashlib
import os
import threading

import torch
from e3nn import o3

WARP = 32


def _f(x):
    return '%.9ef' % float(torch.tensor(float(x), dtype=torch.float32))


class _Layer:
    """Everything the generator needs, in FlashTP's conventions (uvu, in2 multiplicity 1)."""

    def __init__(self, irreps_in1, irreps_in2, irreps_out, instructions):
        self.i1, self.i2, self.io = o3.Irreps(irreps_in1), o3.Irreps(irreps_in2), o3.Irreps(irreps_out)
        tp = o3.TensorProduct(self.i1, self.i2, self.io, instructions, shared_weights=False, internal_weights=False)
        s1, s2, so = self.i1.slices(), self.i2.slices(), self.io.slices()
        self.paths = []      # per instruction
        woff = 0
        for ins in tp.instructions:
            if not (ins.connection_mode == 'uvu' and ins.has_weight):
                raise ValueError(f'codegen: only weighted uvu instructions are supported, got {ins}')
            mul, ir1 = self.i1[ins.i_in1]
            mul2, ir2 = self.i2[ins.i_in2]
            mulo, iro = self.io[ins.i_out]
            if not (mul2 == 1 and mulo == mul and mul % WARP == 0):
                raise ValueError(f'codegen: needs in2 multiplicity 1, out multiplicity = in1 multiplicity and a multiple '
                                 f'of {WARP} channels; got {mul}x{ir1} x {mul2}x{ir2} -> {mulo}x{iro}')
            cg = o3.wigner_3j(ir1.l, ir2.l, iro.l)
            terms = [(int(i), int(j), int(k), float(cg[i, j, k])) for i, j, k in cg.nonzero()]
            self.paths.append(dict(i1=ins.i_in1, mul=mul, iv=ir1.dim, jstart=s2[ins.i_in2].start, jv=ir2.dim,
                                   kstart=so[ins.i_out].start, kv=iro.dim, pw=float(ins.path_weight),
                                   woff=woff, terms=terms))
            woff += mul
        if woff != tp.weight_numel:
            raise ValueError(f'codegen: weight count {woff} != e3nn weight_numel {tp.weight_numel}')
        self.nw = woff
        self.execs = []      # (in1 irrep index, chunk)
        for a, (mul, ir) in enumerate(self.i1):
            for c in range(mul // WARP):
                if any(p['i1'] == a for p in self.paths):
                    self.execs.append((a, c))
        self.in1_start = [s.start for s in s1]
        self.d1, self.d2, self.do = self.i1.dim, self.i2.dim, self.io.dim

    def exec_paths(self, a):
        return [p for p in self.paths if p['i1'] == a]


def _atomic_vec(ptr, base, vals, stage):
    """add per-lane values vals[m] to ptr[base + lane*n + m]; staged through shared memory -> 32 consecutive floats
    per atomic instruction (base is the start of the warp's 32*n chunk, without the lane offset)."""
    n = len(vals)
    if not stage or n == 1:
        return ' '.join(f'atomicAdd({ptr} + {base} + lane * {n} + {m}, {v});' for m, v in enumerate(vals))
    return ('{ ' + ' '.join(f'S[lane * {n} + {m}] = {v};' for m, v in enumerate(vals)) + ' __syncwarp(); '
            + ' '.join(f'atomicAdd({ptr} + {base} + {32 * t} + lane, S[{32 * t} + lane]);' for t in range(n))
            + ' __syncwarp(); }')


def _uv_expr(p, k, A, B):
    """sum over (i, j) of C[i,j,k] A[i] B[j]  for fixed k (A, B: name prefixes or callables)."""
    t = [f"{_f(c)}*{A(i)}*{B(p['jstart'] + j)}" for i, j, kk, c in p['terms'] if kk == k]
    return ' + '.join(t) if t else '0.0f'


def _header(L, a, c, p_list):
    iv = L.i1[a].ir.dim
    off = L.in1_start[a] + iv * WARP * c
    used_j = sorted({p['jstart'] + j for p in p_list for _, j, _, _ in p['terms']})
    return iv, off, used_j


def _gen_fwd(L, RUN):
    cases = []
    for x, (a, c) in enumerate([L.execs[i] for i in SEL]):
        P = L.exec_paths(a); iv, off, used_j = _header(L, a, c, P)
        acc = [f'o{q}_{k}' for q, p in enumerate(P) for k in range(p['kv'])]
        s = [f'    case {x}: {{', '      float ' + ', '.join(f'{v} = 0.f' for v in acc) + ';',
             '      int cur = dst[e0];',
             '      for (int e = e0; e < e1; ++e) {',
             '        const int d = dst[e];',
             '        if (d != cur) { FLUSH; cur = d; }',
             f'        const float* A = in1 + (size_t)src[e] * {L.d1} + {off} + lane * {iv};',
             '        ' + ' '.join(f'const float a{i} = A[{i}];' for i in range(iv)),
             f'        const float* B = in2 + (size_t)e * {L.d2};',
             '        ' + ' '.join(f'const float b{j} = __ldg(B + {j});' for j in used_j),
             f'        const float* W = w + (size_t)e * {L.nw} + {32 * c} + lane;']
        flush = []
        for q, p in enumerate(P):
            s.append(f"        {{ const float ww = W[{p['woff']}] * {_f(p['pw'])};")
            for k in range(p['kv']):
                s.append(f"          o{q}_{k} += ww * ({_uv_expr(p, k, lambda i: f'a{i}', lambda j: f'b{j}')});")
            s.append('        }')
            base = f"(size_t)cur * {L.do} + {p['kstart'] + p['kv'] * WARP * c}"
            flush.append(_atomic_vec('out', base, [f'o{q}_{k}' for k in range(p['kv'])], STAGE))
            flush.append(' '.join(f'o{q}_{k} = 0.f;' for k in range(p['kv'])))
        s += ['      }', '      FLUSH;', '    } break;']
        cases.append('\n'.join(s).replace('FLUSH', '{ ' + ' '.join(flush) + ' }'))
    return f'''
__global__ void __launch_bounds__(128) fwd_kernel{SUF}(const float* __restrict__ in1, const float* __restrict__ in2,
    const float* __restrict__ w, const int* __restrict__ src, const int* __restrict__ dst, float* __restrict__ out,
    const int E) {{
  const int lane = threadIdx.x & 31;
  __shared__ float S_all[4][32 * {MAXV}];
  float* S = S_all[threadIdx.x >> 5];
  const int e0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * {RUN};
  if (e0 >= E) return;
  const int e1 = min(e0 + {RUN}, E);
  switch (blockIdx.y) {{
{chr(10).join(cases)}
  }}
}}'''


def _reduce_store_din2(used_j, L, name='db'):
    """warp-reduce the per-lane dL/din2 partials and add them into (edges, in2) (lane j%32 writes j)."""
    out = []
    for n, j in enumerate(used_j):
        out.append(f'{{ float v = {name}{j}; v += __shfl_xor_sync(0xffffffff, v, 16); '
                   f'v += __shfl_xor_sync(0xffffffff, v, 8); v += __shfl_xor_sync(0xffffffff, v, 4); '
                   f'v += __shfl_xor_sync(0xffffffff, v, 2); v += __shfl_xor_sync(0xffffffff, v, 1); '
                   f'if (lane == {n % 32}) atomicAdd(dIn2 + (size_t)e * {L.d2} + {j}, v); }}')
    return out


def _gen_bwd(L, RUN):
    cases = []
    for x, (a, c) in enumerate([L.execs[i] for i in SEL]):
        P = L.exec_paths(a); iv, off, used_j = _header(L, a, c, P)
        g = [f'g{q}_{k}' for q, p in enumerate(P) for k in range(p['kv'])]
        cached = len(g) <= CACHE_K   # keep dL/dO of the destination in registers across the edge run
        gload = lambda q, p: ' '.join(f"{'' if cached else 'const float '}g{q}_{k} = gout[(size_t)d * {L.do} + "
                                      f"{p['kstart'] + p['kv'] * WARP * c} + lane * {p['kv']} + {k}];" for k in range(p['kv']))
        s = [f'    case {x}: {{'] + (['      float ' + ', '.join(g) + ';'] if cached else []) + ['      int cur = -1;',
             '      for (int e = e0; e < e1; ++e) {', '        const int d = dst[e];']
        if cached:
            s += ['        if (d != cur) {', '          cur = d;'] + ['          ' + gload(q, p) for q, p in enumerate(P)] + ['        }']
        s += ['        const int sidx = src[e];',
              f'        const float* A = in1 + (size_t)sidx * {L.d1} + {off} + lane * {iv};',
              '        ' + ' '.join(f'const float a{i} = A[{i}];' for i in range(iv)),
              f'        const float* B = in2 + (size_t)e * {L.d2};',
              '        ' + ' '.join(f'const float b{j} = __ldg(B + {j});' for j in used_j),
              f'        const float* W = w + (size_t)e * {L.nw} + {32 * c} + lane;',
              f'        float* DW = dW + (size_t)e * {L.nw} + {32 * c} + lane;',
              '        ' + ' '.join(f'float da{i} = 0.f;' for i in range(iv)),
              '        ' + ' '.join(f'float db{j} = 0.f;' for j in used_j)]
        for q, p in enumerate(P):
            s.append(f"        {{ const float ww = W[{p['woff']}] * {_f(p['pw'])};")
            if not cached:
                s.append('          ' + gload(q, p))
            dw = []
            for k in range(p['kv']):
                s.append(f"          const float uv{k} = {_uv_expr(p, k, lambda i: f'a{i}', lambda j: f'b{j}')};")
                s.append(f'          const float t{k} = g{q}_{k} * ww;')
                dw.append(f'g{q}_{k} * uv{k}')
            s.append(f"          DW[{p['woff']}] = {_f(p['pw'])} * ({' + '.join(dw)});")
            for i, j, k, cg in p['terms']:
                jj = p['jstart'] + j
                s.append(f'          da{i} += {_f(cg)} * t{k} * b{jj}; db{jj} += {_f(cg)} * t{k} * a{i};')
            s.append('        }')
        # plain (lane-strided) atomics in the backward: staging measured 6% slower there (2080 Ti)
        s.append('        ' + _atomic_vec('dIn1', f'(size_t)sidx * {L.d1} + {off}', [f'da{i}' for i in range(iv)], False))
        s += ['        ' + x_ for x_ in _reduce_store_din2(used_j, L)]
        s += ['      }', '    } break;']
        cases.append('\n'.join(s))
    return f'''
__global__ void __launch_bounds__(128) bwd_kernel{SUF}(const float* __restrict__ in1, const float* __restrict__ in2,
    const float* __restrict__ w, const float* __restrict__ gout, const int* __restrict__ src,
    const int* __restrict__ dst, float* __restrict__ dIn1, float* __restrict__ dIn2, float* __restrict__ dW,
    const int E) {{
  const int lane = threadIdx.x & 31;
  __shared__ float S_all[4][32 * {MAXV}];
  float* S = S_all[threadIdx.x >> 5];
  const int e0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * {RUN};
  if (e0 >= E) return;
  const int e1 = min(e0 + {RUN}, E);
  switch (blockIdx.y) {{
{chr(10).join(cases)}
  }}
}}'''


def _gen_bwdbwd(L, RUN):
    cases = []
    for x, (a, c) in enumerate([L.execs[i] for i in SEL]):
        P = L.exec_paths(a); iv, off, used_j = _header(L, a, c, P)
        g = [f'g{q}_{k}' for q, p in enumerate(P) for k in range(p['kv'])]
        acc = [f'o{q}_{k}' for q, p in enumerate(P) for k in range(p['kv'])]
        cached = len(g) <= CACHE_K   # dL/dO and the dF/dO sums of the destination stay in registers across the run
        gload = lambda q, p: ' '.join(f"{'' if cached else 'const float '}g{q}_{k} = gout[(size_t)d * {L.do} + "
                                      f"{p['kstart'] + p['kv'] * WARP * c} + lane * {p['kv']} + {k}];" for k in range(p['kv']))
        s = [f'    case {x}: {{']
        flush = []
        if cached:
            s += ['      float ' + ', '.join(g) + ';', '      float ' + ', '.join(f'{v} = 0.f' for v in acc) + ';']
        s += ['      int cur = dst[e0];', '      bool have = false;',
              '      for (int e = e0; e < e1; ++e) {', '        const int d = dst[e];']
        if cached:
            s += ['        if (d != cur || !have) {', '          if (have) FLUSH;', '          cur = d; have = true;']
            for q, p in enumerate(P):
                s.append('          ' + gload(q, p))
                fb = f"(size_t)cur * {L.do} + {p['kstart'] + p['kv'] * WARP * c}"
                flush.append(_atomic_vec('dFdO', fb, [f'o{q}_{k}' for k in range(p['kv'])], STAGE))
                flush.append(' '.join(f'o{q}_{k} = 0.f;' for k in range(p['kv'])))
            s += ['        }']
        s += ['        const int sidx = src[e];',
              f'        const size_t ao = (size_t)sidx * {L.d1} + {off} + lane * {iv};',
              '        ' + ' '.join(f'const float a{i} = in1[ao + {i}]; const float fa{i} = dFa[ao + {i}];'
                                    for i in range(iv)),
              f'        const size_t bo = (size_t)e * {L.d2};',
              '        ' + ' '.join(f'const float b{j} = __ldg(in2 + bo + {j}); const float fb{j} = __ldg(dFb + bo + {j});'
                                    for j in used_j),
              f'        const size_t wo = (size_t)e * {L.nw} + {32 * c} + lane;',
              '        ' + ' '.join(f'float da{i} = 0.f;' for i in range(iv)),
              '        ' + ' '.join(f'float db{j} = 0.f;' for j in used_j)]
        for q, p in enumerate(P):
            pw = _f(p['pw'])
            s.append(f"        {{ const float ww = w[wo + {p['woff']}] * {pw}; const float fw = dFw[wo + {p['woff']}] * {pw};")
            if not cached:
                s.append('          ' + gload(q, p))
            dw = []
            for k in range(p['kv']):
                s.append(f"          const float uv{k} = {_uv_expr(p, k, lambda i: f'a{i}', lambda j: f'b{j}')};")
                s.append(f"          const float fuv{k} = {_uv_expr(p, k, lambda i: f'fa{i}', lambda j: f'b{j}')}"
                         f" + {_uv_expr(p, k, lambda i: f'a{i}', lambda j: f'fb{j}')};")
                if cached:
                    s.append(f'          o{q}_{k} += fuv{k} * ww + uv{k} * fw;')
                dw.append(f'g{q}_{k} * fuv{k}')
            s.append(f"          dLdW[wo + {p['woff']}] = {pw} * ({' + '.join(dw)});")
            if not cached:   # per-edge dF/dO, added at the destination right away
                fb = f"(size_t)d * {L.do} + {p['kstart'] + p['kv'] * WARP * c}"
                s.append('          ' + _atomic_vec('dFdO', fb, [f'(fuv{k} * ww + uv{k} * fw)' for k in range(p['kv'])], STAGE))
            for i, j, k, cg in p['terms']:
                jj = p['jstart'] + j
                s.append(f'          {{ const float t = {_f(cg)} * g{q}_{k};'
                         f' da{i} += t * (fw * b{jj} + ww * fb{jj}); db{jj} += t * (fw * a{i} + ww * fa{i}); }}')
            s.append('        }')
        s.append('        ' + _atomic_vec('dIn1', f'(size_t)sidx * {L.d1} + {off}', [f'da{i}' for i in range(iv)], STAGE))
        s += ['        ' + x_ for x_ in _reduce_store_din2(used_j, L)]
        s += ['      }'] + (['      if (have) FLUSH;'] if cached else []) + ['    } break;']
        cases.append('\n'.join(s).replace('FLUSH', '{ ' + ' '.join(flush) + ' }'))
    return f'''
__global__ void __launch_bounds__(128) bwdbwd_kernel{SUF}(const float* __restrict__ dFa, const float* __restrict__ dFb,
    const float* __restrict__ dFw, const float* __restrict__ gout, const float* __restrict__ in1,
    const float* __restrict__ in2, const float* __restrict__ w, const int* __restrict__ src,
    const int* __restrict__ dst, float* __restrict__ dFdO, float* __restrict__ dLdW, float* __restrict__ dIn1,
    float* __restrict__ dIn2, const int E) {{
  const int lane = threadIdx.x & 31;
  __shared__ float S_all[4][32 * {MAXV}];
  float* S = S_all[threadIdx.x >> 5];
  const int e0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * {RUN};
  if (e0 >= E) return;
  const int e1 = min(e0 + {RUN}, E);
  switch (blockIdx.y) {{
{chr(10).join(cases)}
  }}
}}'''


# The .cu file holds only the kernels and plain launch functions; it does not include torch/extension.h (load_inline
# only prepends the light torch/types.h), so nvcc takes about 10 s instead of about 2 min. Kernels have internal linkage and the launchers carry the layer key and hidden
# visibility, so many layer libraries can be loaded into one process (LD_PRELOAD in LAMMPS) without clashes.
_CU = r"""
#include <cuda_runtime.h>
#define HIDDEN __attribute__((visibility("hidden")))
namespace {
KERNELS
dim3 grid_of(long long E, int nexec) { const long long warps = (E + RUN - 1) / RUN; return dim3((unsigned)((warps + 3) / 4), nexec); }
}
extern "C" HIDDEN void launch_fwd_KEYH(const float* in1, const float* in2, const float* w, const int* src,
    const int* dst, float* out, int E, cudaStream_t st) { LAUNCH_fwd(in1, in2, w, src, dst, out, E) }
extern "C" HIDDEN void launch_bwd_KEYH(const float* in1, const float* in2, const float* w, const float* gout,
    const int* src, const int* dst, float* dIn1, float* dIn2, float* dW, int E, cudaStream_t st) {
  LAUNCH_bwd(in1, in2, w, gout, src, dst, dIn1, dIn2, dW, E) }
extern "C" HIDDEN void launch_bwdbwd_KEYH(const float* dFa, const float* dFb, const float* dFw, const float* gout,
    const float* in1, const float* in2, const float* w, const int* src, const int* dst,
    float* dFdO, float* dLdW, float* dIn1, float* dIn2, int E, cudaStream_t st) {
  LAUNCH_bwdbwd(dFa, dFb, dFw, gout, in1, in2, w, src, dst, dFdO, dLdW, dIn1, dIn2, E) }
"""

# The layer library's C++ file only registers its launchers with the shared registry (no PyTorch headers).
_CPP = r"""
#include <cstdint>
#define HIDDEN __attribute__((visibility("hidden")))
typedef struct CUstream_st* cudaStream_t;
extern "C" HIDDEN void launch_fwd_KEYH(const float*, const float*, const float*, const int*, const int*, float*, int,
                                       cudaStream_t);
extern "C" HIDDEN void launch_bwd_KEYH(const float*, const float*, const float*, const float*, const int*, const int*,
                                       float*, float*, float*, int, cudaStream_t);
extern "C" HIDDEN void launch_bwdbwd_KEYH(const float*, const float*, const float*, const float*, const float*,
                                          const float*, const float*, const int*, const int*, float*, float*, float*,
                                          float*, int, cudaStream_t);
extern "C" void flashtp_gen_register_v2(const char* key, void* f, void* b, void* bb, int64_t d1, int64_t d2,
                                        int64_t nw, int64_t dout);
namespace {
struct Reg { Reg() { flashtp_gen_register_v2("KEYH", (void*)&launch_fwd_KEYH, (void*)&launch_bwd_KEYH,
                                            (void*)&launch_bwdbwd_KEYH, D1, D2, NW, DOUT); } };
Reg reg_;
}
"""

# Shared library, compiled once: the registry of loaded layers and the TorchScript ops
#   flashtp_gen::fwd / bwd / bwdbwd(str key, ...)  raw ops (no autograd), as the Python benchmarks call them
#   flashtp_gen::tp(str key, in1, in2, w, src, dst) differentiable twice (C++ autograd: forward -> backward ->
#                                                   double backward), so a scripted model (LAMMPS) and training share it
#   flashtp_gen::radial_tp(str key, in1, in2, h, wl, scale, src, dst, chunk)  w = scale * h @ wl computed per chunk of
#                                                   edges and recomputed in the backward pass: memory O(edges x hidden)
#                                                   instead of O(edges x weights); first derivatives only (inference)
#   flashtp_gen::radial_mlp_tp(str key, in1, in2, basis, w1, w2, wl, a1, b1, a2, b2, scale, src, dst, chunk)
#                                                   the whole radial network (two SiLU hidden layers and the last
#                                                   linear layer) per chunk: memory O(edges x basis); inference only.
#                                                   When all edges fit in one chunk and what is kept is under 5% of the
#                                                   GPU's memory, the activations are kept for the backward pass instead
#                                                   of recomputed (FLASHTP_RADIAL_FALLBACK=0: off;
#                                                   FLASHTP_RADIAL_FALLBACK_FRACTION / _BYTES: the cap)
#   flashtp_gen::radial_mlp_tp_out(..., chunk, n_out) the same, with an output of n_out rows (every dst < n_out): in a
#                                                   parallel model the ghost atoms are sources only, so the output
#                                                   (and what follows it) needs only the local rows
_REGISTRY_CPP = r"""
#include <torch/script.h>
#include <torch/autograd.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <mutex>
#include <unordered_map>
namespace flashtp_gen_impl {
using torch::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::tensor_list;
typedef void (*fwd_t)(const float*, const float*, const float*, const int*, const int*, float*, int, cudaStream_t);
typedef void (*bwd_t)(const float*, const float*, const float*, const float*, const int*, const int*, float*, float*,
                      float*, int, cudaStream_t);
typedef void (*bwdbwd_t)(const float*, const float*, const float*, const float*, const float*, const float*,
                         const float*, const int*, const int*, float*, float*, float*, float*, int, cudaStream_t);
struct Entry { fwd_t f; bwd_t b; bwdbwd_t bb; int64_t d1, d2, nw, dout; };
std::unordered_map<std::string, Entry>& table() { static std::unordered_map<std::string, Entry> t; return t; }
std::mutex& mtx() { static std::mutex m; return m; }
Entry get(const std::string& key) {
  std::lock_guard<std::mutex> g(mtx());
  auto it = table().find(key);
  TORCH_CHECK(it != table().end(), "flashtp_gen: kernels of layer ", key, " are not loaded (load flashtp_gen_", key,
              ".so, e.g. with LD_PRELOAD)");
  return it->second;
}
void chk_f(const Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kFloat, "flashtp_gen: ", name,
              " must be a contiguous float32 CUDA tensor");
}
void chk_i(const Tensor& t, const char* name, int64_t E, const Tensor& ref) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kInt && t.dim() == 1 && t.size(0) == E,
              "flashtp_gen: ", name, " must be a contiguous int32 CUDA vector with one entry per edge (", E, ")");
  TORCH_CHECK(t.device() == ref.device(), "flashtp_gen: ", name, " is on another device than in1");
}
void chk_2d(const Tensor& t, const char* name, int64_t rows, int64_t cols, const Tensor& ref) {
  chk_f(t, name);
  TORCH_CHECK(t.dim() == 2 && t.size(0) == rows && t.size(1) == cols, "flashtp_gen: ", name, " must be (", rows, ", ",
              cols, "), got ", t.sizes());
  TORCH_CHECK(t.device() == ref.device(), "flashtp_gen: ", name, " is on another device than in1");
}
// shapes of a call against the layer the key names; returns the edge count
int64_t chk_call(const Entry& e, const Tensor& in1, const Tensor& in2, const Tensor& src, const Tensor& dst) {
  chk_f(in1, "in1"); chk_f(in2, "in2");
  TORCH_CHECK(in1.dim() == 2 && in1.size(1) == e.d1, "flashtp_gen: in1 must be (nodes, ", e.d1, "), got ", in1.sizes());
  const int64_t E = in2.size(0);
  TORCH_CHECK(E <= INT_MAX - 1024, "flashtp_gen: too many edges for 32-bit edge indices (", E, ")");
  chk_2d(in2, "in2", E, e.d2, in1);
  chk_i(src, "src", E, in1); chk_i(dst, "dst", E, in1);
  TORCH_CHECK(E == 0 || in1.size(0) > 0, "flashtp_gen: ", E, " edges but no nodes");
  // Contract: 0 <= src, dst < in1.size(0). Checking the values costs a device-to-host copy, so it is done only with
  // FLASHTP_GEN_CHECK_INDICES=1 (debugging); out-of-range indices otherwise give out-of-bounds device accesses.
  static const bool check_idx = [] { const char* v = std::getenv("FLASHTP_GEN_CHECK_INDICES"); return v && v[0] == '1'; }();
  if (check_idx && E > 0) {
    const int64_t n = in1.size(0);
    for (const Tensor* t : {&src, &dst}) {
      const int64_t lo = t->min().item<int64_t>(), hi = t->max().item<int64_t>();
      TORCH_CHECK(lo >= 0 && hi < n, "flashtp_gen: edge index out of range [", lo, ", ", hi, "] for ", n, " nodes");
    }
  }
  return E;
}
Tensor op_fwd(std::string key, Tensor in1, Tensor in2, Tensor w, Tensor src, Tensor dst) {
  const Entry e = get(key);
  const int64_t E = chk_call(e, in1, in2, src, dst);
  chk_2d(w, "w", E, e.nw, in1);
  const at::cuda::OptionalCUDAGuard g(in1.device());
  auto out = torch::zeros({in1.size(0), e.dout}, in1.options());
  if (E > 0) {
    e.f(in1.data_ptr<float>(), in2.data_ptr<float>(), w.data_ptr<float>(), src.data_ptr<int>(), dst.data_ptr<int>(),
        out.data_ptr<float>(), (int)E, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
std::vector<Tensor> op_bwd(std::string key, Tensor in1, Tensor in2, Tensor w, Tensor gout, Tensor src, Tensor dst) {
  const Entry e = get(key);
  const int64_t E = chk_call(e, in1, in2, src, dst);
  chk_2d(w, "w", E, e.nw, in1); chk_2d(gout, "gout", in1.size(0), e.dout, in1);
  const at::cuda::OptionalCUDAGuard g(in1.device());
  auto dIn1 = torch::zeros_like(in1); auto dIn2 = torch::zeros_like(in2); auto dW = torch::empty_like(w);
  if (E > 0) {
    e.b(in1.data_ptr<float>(), in2.data_ptr<float>(), w.data_ptr<float>(), gout.data_ptr<float>(), src.data_ptr<int>(),
        dst.data_ptr<int>(), dIn1.data_ptr<float>(), dIn2.data_ptr<float>(), dW.data_ptr<float>(), (int)E,
        at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dIn1, dIn2, dW};
}
std::vector<Tensor> op_bwdbwd(std::string key, Tensor dFa, Tensor dFb, Tensor dFw, Tensor gout, Tensor in1,
                              Tensor in2, Tensor w, Tensor src, Tensor dst) {
  const Entry e = get(key);
  const int64_t E = chk_call(e, in1, in2, src, dst);
  chk_2d(w, "w", E, e.nw, in1); chk_2d(gout, "gout", in1.size(0), e.dout, in1);
  chk_2d(dFa, "dFa", in1.size(0), e.d1, in1); chk_2d(dFb, "dFb", E, e.d2, in1); chk_2d(dFw, "dFw", E, e.nw, in1);
  const at::cuda::OptionalCUDAGuard g(in1.device());
  auto dFdO = torch::zeros({in1.size(0), e.dout}, in1.options()); auto dLdW = torch::empty_like(w);
  auto dIn1 = torch::zeros_like(in1); auto dIn2 = torch::zeros_like(in2);
  if (E > 0) {
    e.bb(dFa.data_ptr<float>(), dFb.data_ptr<float>(), dFw.data_ptr<float>(), gout.data_ptr<float>(),
         in1.data_ptr<float>(), in2.data_ptr<float>(), w.data_ptr<float>(), src.data_ptr<int>(), dst.data_ptr<int>(),
         dFdO.data_ptr<float>(), dLdW.data_ptr<float>(), dIn1.data_ptr<float>(), dIn2.data_ptr<float>(), (int)E,
         at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dIn1, dIn2, dLdW, dFdO};
}
class TpBwd : public torch::autograd::Function<TpBwd> {
 public:
  static tensor_list forward(AutogradContext* ctx, std::string key, Tensor in1, Tensor in2, Tensor w, Tensor gout,
                             Tensor src, Tensor dst) {
    ctx->saved_data["key"] = key;
    ctx->save_for_backward({in1, in2, w, gout, src, dst});
    return op_bwd(key, in1, in2, w, gout, src, dst);
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list g) {
    // third derivatives are not implemented: refuse rather than return a graph-less (silently zero) result
    TORCH_CHECK(!at::GradMode::is_enabled(), "flashtp_gen::tp: derivatives beyond the second are not implemented");
    auto s = ctx->get_saved_variables();
    const std::string key = ctx->saved_data["key"].toStringRef();
    auto z = [](const Tensor& t, const Tensor& like) { return t.defined() ? t.contiguous() : torch::zeros_like(like); };
    auto r = op_bwdbwd(key, z(g[0], s[0]), z(g[1], s[1]), z(g[2], s[2]), s[3].contiguous(), s[0], s[1], s[2], s[4],
                       s[5]);
    return {Tensor(), r[0], r[1], r[2], r[3], Tensor(), Tensor()};
  }
};
class Tp : public torch::autograd::Function<Tp> {
 public:
  static Tensor forward(AutogradContext* ctx, std::string key, Tensor in1, Tensor in2, Tensor w, Tensor src,
                        Tensor dst) {
    ctx->saved_data["key"] = key;
    ctx->save_for_backward({in1, in2, w, src, dst});
    return op_fwd(key, in1, in2, w, src, dst);
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list g) {
    if (!g[0].defined()) return {Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};   // no gradient flows in
    auto s = ctx->get_saved_variables();
    const std::string key = ctx->saved_data["key"].toStringRef();
    auto r = TpBwd::apply(key, s[0], s[1], s[2], g[0].contiguous(), s[3], s[4]);
    return {Tensor(), r[0], r[1], r[2], Tensor(), Tensor()};
  }
};
Tensor op_tp(std::string key, Tensor in1, Tensor in2, Tensor w, Tensor src, Tensor dst) {
  return Tp::apply(key, in1.contiguous(), in2.contiguous(), w.contiguous(), src.contiguous(), dst.contiguous());
}
// Last radial layer and tensor product over chunks of edges: the per-edge weights w = scale * h @ wl exist only for
// one chunk at a time (forward), and are recomputed chunk by chunk in the backward pass, so memory holds h (edges x
// hidden) instead of w (edges x weights). First derivatives only (inference: energy, forces, stress).
class RadialTp : public torch::autograd::Function<RadialTp> {
 public:
  static Tensor forward(AutogradContext* ctx, std::string key, Tensor in1, Tensor in2, Tensor h, Tensor wl,
                        double scale, Tensor src, Tensor dst, int64_t chunk) {
    TORCH_CHECK(chunk > 0, "radial_tp: chunk must be positive");
    const Entry e = get(key);
    const int64_t E = chk_call(e, in1, in2, src, dst), d2 = e.d2;
    chk_2d(h, "h", E, h.dim() == 2 ? h.size(1) : -1, in1);
    chk_2d(wl, "wl", h.size(1), e.nw, in1);
    const at::cuda::OptionalCUDAGuard g(in1.device());
    auto st = at::cuda::getCurrentCUDAStream();
    auto out = torch::zeros({in1.size(0), e.dout}, in1.options());
    auto wls = wl.detach().mul(scale);                     // scale folded into the (hidden x weights) matrix once
    for (int64_t s = 0; s < E; s += chunk) {
      const int64_t n = std::min(chunk, E - s);
      auto wc = at::mm(h.narrow(0, s, n), wls);
      e.f(in1.data_ptr<float>(), in2.data_ptr<float>() + s * d2, wc.data_ptr<float>(), src.data_ptr<int>() + s,
          dst.data_ptr<int>() + s, out.data_ptr<float>(), (int)n, st);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    ctx->saved_data["key"] = key; ctx->saved_data["scale"] = scale; ctx->saved_data["chunk"] = chunk;
    ctx->save_for_backward({in1, in2, h, wl, src, dst});
    return out;
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list g) {
    // the backward runs raw kernels: refuse to be differentiated again (training needs second derivatives)
    TORCH_CHECK(!at::GradMode::is_enabled(), "flashtp_gen::radial_tp: first derivatives only (energy, forces, "
                "stress); use flashtp_gen::tp for training");
    if (!g[0].defined()) return tensor_list(9);   // no gradient flows in: none flows out
    auto s_ = ctx->get_saved_variables();
    Tensor in1 = s_[0], in2 = s_[1], h = s_[2], wl = s_[3], src = s_[4], dst = s_[5];
    const std::string key = ctx->saved_data["key"].toStringRef();
    const double scale = ctx->saved_data["scale"].toDouble();
    const int64_t chunk = ctx->saved_data["chunk"].toInt();
    // forces and stress need d/dh only; the weight-matrix gradient (an extra edges x hidden x weights product) is
    // computed only when autograd asks for it. needs_input_grad indexes the tensor arguments: in1, in2, h, wl.
    const bool wgrad = ctx->needs_input_grad(3);
    const Entry e = get(key);
    const at::cuda::OptionalCUDAGuard gd(in1.device());
    auto st = at::cuda::getCurrentCUDAStream();
    Tensor gout = g[0].contiguous();
    chk_2d(gout, "gout", in1.size(0), e.dout, in1);
    auto dIn1 = torch::zeros_like(in1); auto dIn2 = torch::zeros_like(in2); auto dh = torch::empty_like(h);
    Tensor dWl = wgrad ? torch::zeros_like(wl) : Tensor();
    const int64_t E = in2.size(0), d2 = in2.size(1);
    auto wls = wl.mul(scale);
    auto wlsT = wls.t().contiguous();
    for (int64_t s = 0; s < E; s += chunk) {
      const int64_t n = std::min(chunk, E - s);
      auto hc = h.narrow(0, s, n);
      auto wc = at::mm(hc, wls);
      auto dwc = torch::empty_like(wc);
      e.b(in1.data_ptr<float>(), in2.data_ptr<float>() + s * d2, wc.data_ptr<float>(), gout.data_ptr<float>(),
          src.data_ptr<int>() + s, dst.data_ptr<int>() + s, dIn1.data_ptr<float>(), dIn2.data_ptr<float>() + s * d2,
          dwc.data_ptr<float>(), (int)n, st);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      auto dhc = dh.narrow(0, s, n);
      at::mm_out(dhc, dwc, wlsT);
      if (wgrad) dWl.addmm_(hc.t(), dwc, 1.0, scale);
    }
    return {Tensor(), dIn1, dIn2, dh, dWl, Tensor(), Tensor(), Tensor(), Tensor()};
  }
};
Tensor op_radial_tp(std::string key, Tensor in1, Tensor in2, Tensor h, Tensor wl, double scale, Tensor src,
                    Tensor dst, int64_t chunk) {
  return RadialTp::apply(key, in1.contiguous(), in2.contiguous(), h.contiguous(), wl.contiguous(), scale,
                         src.contiguous(), dst.contiguous(), chunk);
}
// The whole radial network (e3nn FullyConnectedNet [nb, k1, k2, nw] with SiLU hidden layers, as SevenNet builds it)
// and the tensor product over chunks of edges: only the radial basis (edges x nb) is kept for the backward pass;
// both hidden layers and the per-edge weights are recomputed chunk by chunk. Hidden layer i: x -> silu(x @ (a_i w_i))
// * b_i (a_i = (h_in var_in)^-1/2, b_i = normalize2mom constant * var_out^1/2); last layer: x @ (scale wl).
// First derivatives only (inference: energy, forces, stress).
static inline const char* env_value(const char* name) {   // unset or empty: nullptr
  const char* v = std::getenv(name);
  return (v && v[0]) ? v : nullptr;
}
static inline bool fallback_enabled() {   // read per call, so tests can compare both paths in one process
  const char* v = env_value("FLASHTP_RADIAL_FALLBACK");
  if (!v) return true;
  const std::string s(v);
  TORCH_CHECK(s == "0" || s == "1", "flashtp_gen: FLASHTP_RADIAL_FALLBACK must be 0 or 1, got '", s, "'");
  return s == "1";
}
// Largest number of bytes one convolution may keep for the one-chunk fallback: a fraction of the GPU's total memory
// (FLASHTP_RADIAL_FALLBACK_FRACTION, default 0.05), or a fixed number of bytes (FLASHTP_RADIAL_FALLBACK_BYTES, which
// takes precedence). Total, not free, memory, so the choice is the same at every step of a run. Read per call.
static inline int64_t fallback_cap_bytes(const c10::Device& dev) {
  if (const char* v = env_value("FLASHTP_RADIAL_FALLBACK_BYTES")) {
    char* end = nullptr; errno = 0;
    const long long b = std::strtoll(v, &end, 10);
    TORCH_CHECK(end != v && *end == '\0' && errno == 0 && b >= 0,
                "flashtp_gen: FLASHTP_RADIAL_FALLBACK_BYTES must be a whole number of bytes >= 0, got '", v, "'");
    return (int64_t)b;
  }
  double frac = 0.05;
  if (const char* v = env_value("FLASHTP_RADIAL_FALLBACK_FRACTION")) {
    char* end = nullptr; errno = 0;
    frac = std::strtod(v, &end);
    TORCH_CHECK(end != v && *end == '\0' && errno == 0 && std::isfinite(frac) && frac >= 0.0 && frac <= 1.0,
                "flashtp_gen: FLASHTP_RADIAL_FALLBACK_FRACTION must be a number from 0 to 1, got '", v, "'");
  }
  const auto* prop = at::cuda::getDeviceProperties(dev.index());
  return (int64_t)(frac * (double)prop->totalGlobalMem);
}
class RadialMlpTp : public torch::autograd::Function<RadialMlpTp> {
 public:
  static Tensor forward(AutogradContext* ctx, std::string key, Tensor in1, Tensor in2, Tensor basis, Tensor w1,
                        Tensor w2, Tensor wl, double a1, double b1, double a2, double b2, double scale, Tensor src,
                        Tensor dst, int64_t chunk, int64_t n_out) {
    TORCH_CHECK(chunk > 0, "radial_mlp_tp: chunk must be positive");
    const Entry e = get(key);
    const int64_t E = chk_call(e, in1, in2, src, dst), d2 = e.d2;
    // output rows: n_out < 0 means one per input node; otherwise the caller guarantees 0 <= dst < n_out (checked
    // with FLASHTP_GEN_CHECK_INDICES=1, as the other index contracts)
    const int64_t rows = n_out < 0 ? in1.size(0) : n_out;
    TORCH_CHECK(rows <= in1.size(0), "radial_mlp_tp_out: n_out (", rows, ") exceeds the number of input nodes (",
                in1.size(0), ")");
    TORCH_CHECK(E == 0 || rows > 0, "radial_mlp_tp_out: ", E, " edges but no output rows");
    static const bool check_idx = [] { const char* v = std::getenv("FLASHTP_GEN_CHECK_INDICES"); return v && v[0] == '1'; }();
    if (check_idx && E > 0 && rows < in1.size(0)) {
      const int64_t hi = dst.max().item<int64_t>();
      TORCH_CHECK(hi < rows, "radial_mlp_tp_out: destination ", hi, " outside the ", rows, " output rows");
    }
    chk_2d(basis, "basis", E, basis.dim() == 2 ? basis.size(1) : -1, in1);
    chk_2d(w1, "w1", basis.size(1), w1.dim() == 2 ? w1.size(1) : -1, in1);
    chk_2d(w2, "w2", w1.size(1), w2.dim() == 2 ? w2.size(1) : -1, in1);
    chk_2d(wl, "wl", w2.size(1), e.nw, in1);
    const at::cuda::OptionalCUDAGuard g(in1.device());
    auto st = at::cuda::getCurrentCUDAStream();
    auto out = torch::zeros({rows, e.dout}, in1.options());
    auto w1a = w1.detach().mul(a1), w2a = w2.detach().mul(a2), wls = wl.detach().mul(scale);
    // One-chunk fallback: when every edge fits in one chunk, chunking saves nothing, so the activations are kept for
    // the backward pass (as the ordinary path does) instead of being recomputed there, provided what is kept (both
    // hidden layers before and after SiLU, and the weights: 4 E (2 k1 + 2 k2 + nw) bytes) stays under the cap above.
    // The kept tensors of every convolution stay alive until the backward pass, so the cap bounds what each may add.
    // FLASHTP_RADIAL_FALLBACK=0 turns it off (always recompute).
    const int64_t keep_bytes = 4 * E * (2 * w1.size(1) + 2 * w2.size(1) + e.nw);
    // both settings are read on every call, whatever E is, so a malformed one fails at the first call
    const bool fallback = fallback_enabled();
    const int64_t cap = fallback_cap_bytes(in1.device());
    const bool keep = fallback && E > 0 && E <= chunk && keep_bytes <= cap;
    Tensor kp1, kg1, kp2, kh, kwc;
    for (int64_t s = 0; s < E; s += chunk) {
      const int64_t n = std::min(chunk, E - s);
      Tensor wc;
      if (keep) {
        kp1 = at::mm(basis.narrow(0, s, n), w1a);
        kg1 = at::silu(kp1).mul_(b1);
        kp2 = at::mm(kg1, w2a);
        kh = at::silu(kp2).mul_(b2);
        kwc = at::mm(kh, wls);
        wc = kwc;
      } else {
        auto g1 = at::silu(at::mm(basis.narrow(0, s, n), w1a)).mul_(b1);
        auto h = at::silu(at::mm(g1, w2a)).mul_(b2);
        g1 = Tensor();
        wc = at::mm(h, wls);
      }
      e.f(in1.data_ptr<float>(), in2.data_ptr<float>() + s * d2, wc.data_ptr<float>(), src.data_ptr<int>() + s,
          dst.data_ptr<int>() + s, out.data_ptr<float>(), (int)n, st);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    ctx->saved_data["key"] = key; ctx->saved_data["chunk"] = chunk;
    ctx->saved_data["a1"] = a1; ctx->saved_data["b1"] = b1; ctx->saved_data["a2"] = a2; ctx->saved_data["b2"] = b2;
    ctx->saved_data["scale"] = scale; ctx->saved_data["rows"] = rows; ctx->saved_data["keep"] = keep;
    if (keep) ctx->save_for_backward({in1, in2, basis, w1, w2, wl, src, dst, kp1, kg1, kp2, kh, kwc});
    else ctx->save_for_backward({in1, in2, basis, w1, w2, wl, src, dst});
    return out;
  }
  static tensor_list backward(AutogradContext* ctx, tensor_list g) {
    TORCH_CHECK(!at::GradMode::is_enabled(), "flashtp_gen::radial_mlp_tp: first derivatives only (energy, forces, "
                "stress); use flashtp_gen::tp for training");
    if (!g[0].defined()) return tensor_list(16);  // no gradient flows in: none flows out
    auto v = ctx->get_saved_variables();
    Tensor in1 = v[0], in2 = v[1], basis = v[2], w1 = v[3], w2 = v[4], wl = v[5], src = v[6], dst = v[7];
    const std::string key = ctx->saved_data["key"].toStringRef();
    const int64_t chunk = ctx->saved_data["chunk"].toInt();
    const double a1 = ctx->saved_data["a1"].toDouble(), b1 = ctx->saved_data["b1"].toDouble();
    const double a2 = ctx->saved_data["a2"].toDouble(), b2 = ctx->saved_data["b2"].toDouble();
    const double scale = ctx->saved_data["scale"].toDouble();
    const int64_t rows = ctx->saved_data["rows"].toInt();
    const bool keep = ctx->saved_data["keep"].toBool();   // one chunk, activations kept by the forward
    // needs_input_grad indexes the tensor arguments: in1, in2, basis, w1, w2, wl
    const bool gb = ctx->needs_input_grad(2), g1w = ctx->needs_input_grad(3), g2w = ctx->needs_input_grad(4),
               glw = ctx->needs_input_grad(5);
    const Entry e = get(key);
    const at::cuda::OptionalCUDAGuard gd(in1.device());
    auto st = at::cuda::getCurrentCUDAStream();
    Tensor gout = g[0].contiguous();
    chk_2d(gout, "gout", rows, e.dout, in1);
    auto dIn1 = torch::zeros_like(in1); auto dIn2 = torch::zeros_like(in2);
    Tensor dB = gb ? torch::empty_like(basis) : Tensor();
    Tensor dW1 = g1w ? torch::zeros_like(w1) : Tensor(), dW2 = g2w ? torch::zeros_like(w2) : Tensor();
    Tensor dWl = glw ? torch::zeros_like(wl) : Tensor();
    const int64_t E = in2.size(0), d2 = in2.size(1);
    auto w1a = w1.mul(a1), w2a = w2.mul(a2), wls = wl.mul(scale);
    auto w1aT = w1a.t().contiguous(), w2aT = w2a.t().contiguous(), wlsT = wls.t().contiguous();
    for (int64_t s = 0; s < E; s += chunk) {
      const int64_t n = std::min(chunk, E - s);
      auto bc = basis.narrow(0, s, n);
      Tensor p1, g1, p2, h, wc;
      if (keep) {                                           // E <= chunk: the forward's activations, no recomputation
        p1 = v[8]; g1 = v[9]; p2 = v[10]; h = v[11]; wc = v[12];
      } else {
        p1 = at::mm(bc, w1a);
        g1 = at::silu(p1).mul_(b1);
        p2 = at::mm(g1, w2a);
        h = at::silu(p2).mul_(b2);
        wc = at::mm(h, wls);
      }
      auto dwc = torch::empty_like(wc);
      e.b(in1.data_ptr<float>(), in2.data_ptr<float>() + s * d2, wc.data_ptr<float>(), gout.data_ptr<float>(),
          src.data_ptr<int>() + s, dst.data_ptr<int>() + s, dIn1.data_ptr<float>(), dIn2.data_ptr<float>() + s * d2,
          dwc.data_ptr<float>(), (int)n, st);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      wc = Tensor();
      if (glw) dWl.addmm_(h.t(), dwc, 1.0, scale);
      auto dp2 = at::mm(dwc, wlsT);                         // dL/dh
      dwc = Tensor(); h = Tensor();
      dp2 = at::silu_backward(dp2, p2).mul_(b2);            // dL/dp2 (one kernel: dp2 * silu'(p2))
      p2 = Tensor();
      if (g2w) dW2.addmm_(g1.t(), dp2, 1.0, a2);
      auto dp1 = at::mm(dp2, w2aT);                         // dL/dg1
      dp2 = Tensor(); g1 = Tensor();
      dp1 = at::silu_backward(dp1, p1).mul_(b1);            // dL/dp1
      if (g1w) dW1.addmm_(bc.t(), dp1, 1.0, a1);
      if (gb) { auto dbc = dB.narrow(0, s, n); at::mm_out(dbc, dp1, w1aT); }
    }
    return {Tensor(), dIn1, dIn2, dB, dW1, dW2, dWl, Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor(),
            Tensor(), Tensor(), Tensor()};
  }
};
Tensor op_radial_mlp_tp(std::string key, Tensor in1, Tensor in2, Tensor basis, Tensor w1, Tensor w2, Tensor wl,
                        double a1, double b1, double a2, double b2, double scale, Tensor src, Tensor dst,
                        int64_t chunk) {
  return RadialMlpTp::apply(key, in1.contiguous(), in2.contiguous(), basis.contiguous(), w1.contiguous(),
                            w2.contiguous(), wl.contiguous(), a1, b1, a2, b2, scale, src.contiguous(), dst.contiguous(),
                            chunk, -1);
}
Tensor op_radial_mlp_tp_out(std::string key, Tensor in1, Tensor in2, Tensor basis, Tensor w1, Tensor w2, Tensor wl,
                            double a1, double b1, double a2, double b2, double scale, Tensor src, Tensor dst,
                            int64_t chunk, int64_t n_out) {
  TORCH_CHECK(n_out >= 0, "radial_mlp_tp_out: n_out must be >= 0");
  return RadialMlpTp::apply(key, in1.contiguous(), in2.contiguous(), basis.contiguous(), w1.contiguous(),
                            w2.contiguous(), wl.contiguous(), a1, b1, a2, b2, scale, src.contiguous(), dst.contiguous(),
                            chunk, n_out);
}
}  // namespace flashtp_gen_impl

// Called by each layer library when it is loaded. A key registered twice must name the same layer (the key is a hash
// of the generated source); a mismatch is reported and the first registration kept.
extern "C" __attribute__((visibility("default"))) void flashtp_gen_register_v2(const char* key, void* f, void* b,
    void* bb, int64_t d1, int64_t d2, int64_t nw, int64_t dout) {
  using namespace flashtp_gen_impl;
  std::lock_guard<std::mutex> g(mtx());
  auto it = table().find(key);
  if (it != table().end()) {   // keep the first registration (a key names one layer: it hashes the generated source)
    if (it->second.d1 != d1 || it->second.d2 != d2 || it->second.nw != nw || it->second.dout != dout)
      std::fprintf(stderr, "flashtp_gen: key %s registered twice with different shapes; keeping the first\n", key);
    return;
  }
  table()[key] = Entry{(fwd_t)f, (bwd_t)b, (bwdbwd_t)bb, d1, d2, nw, dout};
}
TORCH_LIBRARY(flashtp_gen, m) {
  using namespace flashtp_gen_impl;
  m.def("fwd(str key, Tensor in1, Tensor in2, Tensor w, Tensor src, Tensor dst) -> Tensor", &op_fwd);
  m.def("bwd(str key, Tensor in1, Tensor in2, Tensor w, Tensor gout, Tensor src, Tensor dst) -> Tensor[]", &op_bwd);
  m.def("bwdbwd(str key, Tensor dFa, Tensor dFb, Tensor dFw, Tensor gout, Tensor in1, Tensor in2, Tensor w, "
        "Tensor src, Tensor dst) -> Tensor[]", &op_bwdbwd);
  m.def("tp(str key, Tensor in1, Tensor in2, Tensor w, Tensor src, Tensor dst) -> Tensor", &op_tp);
  m.def("radial_tp(str key, Tensor in1, Tensor in2, Tensor h, Tensor wl, float scale, Tensor src, Tensor dst, "
        "int chunk) -> Tensor", &op_radial_tp);
  m.def("radial_mlp_tp(str key, Tensor in1, Tensor in2, Tensor basis, Tensor w1, Tensor w2, Tensor wl, float a1, "
        "float b1, float a2, float b2, float scale, Tensor src, Tensor dst, int chunk) -> Tensor", &op_radial_mlp_tp);
  m.def("radial_mlp_tp_out(str key, Tensor in1, Tensor in2, Tensor basis, Tensor w1, Tensor w2, Tensor wl, float a1, "
        "float b1, float a2, float b2, float scale, Tensor src, Tensor dst, int chunk, int n_out) -> Tensor",
        &op_radial_mlp_tp_out);
}
"""


STAGE, MAXV, SEL, SUF, CACHE_K = True, 7, [], '', 64


# defaults chosen from alternated A/B on an RTX 2080 Ti (FLASHTP_DEV.md): per op, whether to use one kernel per in1
# irrep (each with only the registers its paths need) and the register-cache threshold (values per lane)
SPLIT = dict(fwd=False, bwd=True, bwdbwd=True)
CACHE = dict(fwd=10**9, bwd=64, bwdbwd=16)


_GEN_LOCK = threading.RLock()   # the generator helpers read module globals: one generation at a time per process


def _fingerprint():
    """Toolchain and target, written into the generated source so that the content hash (the library name and key)
    differs between PyTorch/CUDA versions and GPU architectures sharing one TORCH_EXTENSIONS_DIR."""
    arch = os.environ.get('TORCH_CUDA_ARCH_LIST', '')
    if not arch and torch.cuda.is_available():
        arch = '%d.%d' % torch.cuda.get_device_capability()
    import platform
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    return (f'// flashtp_gen build: torch {torch.__version__}, cuda {torch.version.cuda}, arch {arch}, '
            f'{platform.machine()}, cxx11 abi {abi}\n')


def generate(irreps_in1, irreps_in2, irreps_out, instructions, run=8, stage=True, split=None, cache_k=None):
    """split / cache_k: None = per-op defaults (SPLIT, CACHE); a bool / int applies to all three ops.
    run: edges per warp, 1-64 (the 32-bit edge-count guard of the ops assumes run <= 64)."""
    if isinstance(run, bool) or not (isinstance(run, int) and 1 <= run <= 64):
        raise ValueError(f'codegen: run must be an integer in [1, 64], got {run!r}')
    with _GEN_LOCK:
        return _generate(irreps_in1, irreps_in2, irreps_out, instructions, run, stage, split, cache_k)


def _generate(irreps_in1, irreps_in2, irreps_out, instructions, run, stage, split, cache_k):
    global STAGE, MAXV, SEL, SUF, CACHE_K
    L = _Layer(irreps_in1, irreps_in2, irreps_out, instructions)
    if not L.paths or not L.execs:
        raise ValueError('codegen: the layer has no tensor-product path (empty instructions or zero channels)')
    STAGE = stage
    MAXV = max([p['kv'] for p in L.paths] + [p['iv'] for p in L.paths])
    by_irrep = {}
    for x, (a, c) in enumerate(L.execs):
        by_irrep.setdefault(a, []).append(x)
    k = ''
    launch = {'fwd': [], 'bwd': [], 'bwdbwd': []}
    gen = {'fwd': _gen_fwd, 'bwd': _gen_bwd, 'bwdbwd': _gen_bwdbwd}
    for op in launch:
        sp = SPLIT[op] if split is None else split
        CACHE_K = CACHE[op] if cache_k is None else cache_k
        groups = list(by_irrep.values()) if sp else [list(range(len(L.execs)))]
        for gi, sel in enumerate(groups):
            SEL, SUF = sel, f'_{gi}'
            k += gen[op](L, run)
            launch[op].append(f'{op}_kernel_{gi}<<<grid_of(E, {len(sel)}), 128, 0, st>>>(__VA_ARGS__);')
    macros = ''.join(f'#define LAUNCH_{op}(...) ' + ' '.join(v) + '\n' for op, v in launch.items())
    cu = _fingerprint() + _CU.replace('KERNELS', k + '\n' + macros).replace('RUN', str(run))
    cpp = (_CPP.replace('DOUT', str(L.do)).replace('D1', str(L.d1)).replace('D2', str(L.d2))
           .replace('NW', str(L.nw)))
    return L, cu, cpp


_CACHE = {}
_REGISTRY = []
_LIBS = {}


def _registry():
    """Compile (once) and load the shared op library; returns its path."""
    if not _REGISTRY:
        from torch.utils.cpp_extension import load_inline
        src = _fingerprint() + _REGISTRY_CPP    # the name carries the toolchain, as the layer libraries' names do
        name = 'flashtp_gen_registry_' + hashlib.sha1(src.encode()).hexdigest()[:12]
        _REGISTRY.append(load_inline(name=name, cpp_sources=src, is_python_module=False, with_cuda=True,
                                     extra_cflags=['-O3']))
    return _REGISTRY[0]


class _Ext:
    """The raw ops of one layer, called by key (what the benchmarks call)."""

    def __init__(self, key):
        self.key = key

    def fwd(self, in1, in2, w, src, dst):
        return torch.ops.flashtp_gen.fwd(self.key, in1, in2, w, src, dst)

    def bwd(self, in1, in2, w, gout, src, dst):
        return torch.ops.flashtp_gen.bwd(self.key, in1, in2, w, gout, src, dst)

    def bwdbwd(self, dFa, dFb, dFw, gout, in1, in2, w, src, dst):
        return torch.ops.flashtp_gen.bwdbwd(self.key, dFa, dFb, dFw, gout, in1, in2, w, src, dst)


def build(irreps_in1, irreps_in2, irreps_out, instructions, run=8, stage=True, split=None, cache_k=None,
          verbose=False):
    """Generate, compile (cached on disk by content) and load one layer's kernels; returns (layer, _Ext)."""
    L, cu, cpp = generate(irreps_in1, irreps_in2, irreps_out, instructions, run, stage, split, cache_k)
    with _GEN_LOCK:
        # the layer library links to the op library: its name (which carries the toolchain and the op library's
        # source) is part of the layer's hash, so a changed op library never relinks an existing layer library
        reg = os.path.basename(_registry())
        h = hashlib.sha1((cu + cpp + reg).encode()).hexdigest()[:12]
        return L, _load(h, cu, cpp, verbose)


def _load(h, cu, cpp, verbose):
    if h not in _CACHE:
        from torch.utils.cpp_extension import load_inline
        reg = _registry()
        _LIBS[h] = load_inline(name=f'flashtp_gen_{h}', cpp_sources=cpp.replace('KEYH', h),
                               cuda_sources=cu.replace('KEYH', h), is_python_module=False, verbose=verbose,
                               extra_cuda_cflags=['-O3', '-lineinfo'],
                               extra_ldflags=[reg, '-Wl,-rpath,' + os.path.dirname(reg)])
        _CACHE[h] = _Ext(h)
    return _CACHE[h]


def loaded_libraries():
    """Paths of the op library and of every layer library built or loaded in this process, in load order: what a
    process without Python (LAMMPS) must load before reading a scripted model, e.g. LD_PRELOAD=a.so:b.so:..."""
    return list(_REGISTRY[:1]) + list(_LIBS.values())


class GeneratedUvuTP(torch.nn.Module):
    """Drop-in for flashTP_e3nn.uvu_TP's module (float32): forward(in1, in2, weight, edge_src, edge_dst).
    TorchScript-compatible: the forward is one call of the differentiable op flashtp_gen::tp."""

    key: str

    def __init__(self, irreps_in1, irreps_in2, irreps_out, instructions, run=8, stage=True, split=None, cache_k=None,
                 **_):
        super().__init__()
        self.key = build(irreps_in1, irreps_in2, irreps_out, instructions, run, stage, split, cache_k)[1].key

    def forward(self, in1, in2, weight, edge_src, edge_dst):
        if torch.jit.is_scripting():
            return torch.ops.flashtp_gen.tp(self.key, in1, in2, weight, edge_src, edge_dst)
        return _tp_eager(self.key, in1, in2, weight, edge_src, edge_dst)


@torch.jit.unused
@torch.compiler.disable
def _tp_eager(key: str, in1, in2, weight, edge_src, edge_dst):
    """Eager call of the op, kept out of torch.compile graphs: the op has no fake (meta) implementation, so
    dynamo must not trace into it; it runs eagerly between compiled regions (on the caller's stream)."""
    return torch.ops.flashtp_gen.tp(key, in1, in2, weight, edge_src, edge_dst)
