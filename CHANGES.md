# Changes

## FlashTP: upstream main `d52e414` -> `92fc9ae`

`d52e414` is the commit after release 0.1.0 (`0fbbbba`); the two differ only in `setup.py` and `README.md`, so the kernels are those of 0.1.0. The changes in three groups:

1. **FlashTP's own kernels** (18 `.cu` files, `torch_register.cpp`, `fused_e3nn_exp_opt_large.py`): uploads and launches on PyTorch's current stream under a device guard (`4a99921`), and dL/din2 summed over execs inside the backward kernels with `atomicAdd` into one zeroed array (`f190fcc`).
2. **Backend switch** (`flashTP.py`): `backend=` or `FLASHTP_BACKEND=codegen` returns the generated-kernel module for float32 (`aceab5b`).
3. **New file `flashTP_e3nn/codegen.py`**: per-layer generated CUDA kernels (forward, backward, double backward), TorchScript ops, and the chunked operators `radial_tp` and `radial_mlp_tp` (LeChunk) with the one-chunk fallback; plus `tests/test_codegen.py` and `tests/test_streams.py`.

Files changed in all:

```
 flashTP_e3nn/__init__.py                                        |   2 +-
 flashTP_e3nn/codegen.py                                         | 919 ++++++++++++++++++++++++++++
 flashTP_e3nn/flashTP.py                                         |  18 +-
 flashTP_e3nn/sptp_exp_opt/bwd_bwd_sptp_linear_v2_shared_exp.cu  |  26 +-
 .../sptp_exp_opt/bwd_bwd_sptp_linear_v2_shared_exp_double.cu    |  26 +-
 flashTP_e3nn/sptp_exp_opt/bwd_sptp_linear_shared_exp.cu         |  26 +-
 flashTP_e3nn/sptp_exp_opt/bwd_sptp_linear_shared_exp_double.cu  |  26 +-
 flashTP_e3nn/sptp_exp_opt/fwd_sptp_linear_v2_shared_exp.cu      |  24 +-
 .../sptp_exp_opt/fwd_sptp_linear_v2_shared_exp_double.cu        |  24 +-
 .../sptp_exp_opt_extcg/bwd_bwd_sptp_linear_v2_shared_exp.cu     |  24 +-
 .../bwd_bwd_sptp_linear_v2_shared_exp_double.cu                 |  24 +-
 flashTP_e3nn/sptp_exp_opt_extcg/bwd_sptp_linear_shared_exp.cu   |  24 +-
 .../sptp_exp_opt_extcg/bwd_sptp_linear_shared_exp_double.cu     |  24 +-
 .../sptp_exp_opt_extcg/fwd_sptp_linear_v2_shared_exp.cu         |  24 +-
 .../sptp_exp_opt_extcg/fwd_sptp_linear_v2_shared_exp_double.cu  |  24 +-
 .../sptp_exp_opt_large/bwd_bwd_sptp_linear_v2_shared_exp.cu     |  34 +-
 .../bwd_bwd_sptp_linear_v2_shared_exp_double.cu                 |  34 +-
 flashTP_e3nn/sptp_exp_opt_large/bwd_sptp_linear_shared_exp.cu   |  35 +-
 .../sptp_exp_opt_large/bwd_sptp_linear_shared_exp_double.cu     |  34 +-
 flashTP_e3nn/sptp_exp_opt_large/fused_e3nn_exp_opt_large.py     |  16 +-
 .../sptp_exp_opt_large/fwd_sptp_linear_v2_shared_exp.cu         |  24 +-
 .../sptp_exp_opt_large/fwd_sptp_linear_v2_shared_exp_double.cu  |  24 +-
 flashTP_e3nn/sptp_exp_opt_large/torch_register.cpp              |   4 +-
 pyproject.toml                                                  |   2 +-
 setup.py                                                        |   2 +-
 tests/test_codegen.py                                           | 600 ++++++++++++++++++
 tests/test_streams.py                                           | 210 +++++++
 27 files changed, 2031 insertions(+), 223 deletions(-)
```

The same commits as patch files: `flashtp_patches/` (apply with `git am flashtp_patches/*.patch` on a clone at `d52e414`).

## Commits

### 4a99921 Run kernels and constant-memory uploads on PyTorch's current stream and device

All 18 launch sites used <<<grid, block, smem>>> (legacy default stream) and the
per-instance tables were copied into __constant__ memory with cudaMemcpyToSymbol
(also the legacy default stream). Whenever PyTorch's current stream is not the
default one (CUDA-graph capture, torch.compile(mode="reduce-overhead"),
torch.cuda.stream(s)) results were silently wrong: kernels not captured (replay
returns zeros), every captured layer reading the last layer's tables, or kernels
racing the caller's stream.

- launch on at::cuda::getCurrentCUDAStream()
- cudaMemcpyToSymbolAsync(..., cudaMemcpyDefault, current stream): the tables are
  CUDA tensors owned by the module, so these are device-to-device copies a graph
  can record
- OptionalCUDAGuard on in1's device, so kernels and tables go to the inputs' GPU
  whatever the current device is

tests/test_streams.py checks eager, side stream, one and two layers in a CUDA
graph, torch.compile(mode="reduce-overhead") and (2 GPUs) another device.


 flashTP_e3nn/sptp_exp_opt/bwd_bwd_sptp_linear_v2_shared_exp.cu  |  26 ++--
 .../sptp_exp_opt/bwd_bwd_sptp_linear_v2_shared_exp_double.cu    |  26 ++--
 flashTP_e3nn/sptp_exp_opt/bwd_sptp_linear_shared_exp.cu         |  26 ++--
 flashTP_e3nn/sptp_exp_opt/bwd_sptp_linear_shared_exp_double.cu  |  26 ++--
 flashTP_e3nn/sptp_exp_opt/fwd_sptp_linear_v2_shared_exp.cu      |  24 ++--
 .../sptp_exp_opt/fwd_sptp_linear_v2_shared_exp_double.cu        |  24 ++--
 .../sptp_exp_opt_extcg/bwd_bwd_sptp_linear_v2_shared_exp.cu     |  24 ++--
 .../bwd_bwd_sptp_linear_v2_shared_exp_double.cu                 |  24 ++--
 flashTP_e3nn/sptp_exp_opt_extcg/bwd_sptp_linear_shared_exp.cu   |  24 ++--
 .../sptp_exp_opt_extcg/bwd_sptp_linear_shared_exp_double.cu     |  24 ++--
 .../sptp_exp_opt_extcg/fwd_sptp_linear_v2_shared_exp.cu         |  24 ++--
 .../sptp_exp_opt_extcg/fwd_sptp_linear_v2_shared_exp_double.cu  |  24 ++--
 .../sptp_exp_opt_large/bwd_bwd_sptp_linear_v2_shared_exp.cu     |  26 ++--
 .../bwd_bwd_sptp_linear_v2_shared_exp_double.cu                 |  26 ++--
 flashTP_e3nn/sptp_exp_opt_large/bwd_sptp_linear_shared_exp.cu   |  26 ++--
 .../sptp_exp_opt_large/bwd_sptp_linear_shared_exp_double.cu     |  26 ++--
 .../sptp_exp_opt_large/fwd_sptp_linear_v2_shared_exp.cu         |  24 ++--
 .../sptp_exp_opt_large/fwd_sptp_linear_v2_shared_exp_double.cu  |  24 ++--
 tests/test_streams.py                                           | 191 ++++++++++++++++++++++++++++
 19 files changed, 451 insertions(+), 188 deletions(-)
### f190fcc Sum dL/din2 over execs inside the backward kernels

The backward and double-backward kernels wrote one dL/din2 row per (edge, exec)
into an (edges, execs*in2) buffer that PyTorch then summed. Each warp now adds its
warp-reduced dL/din2 into a zeroed (edges, in2) array with atomicAdd. This removes
the buffer (about 200 MB at 2,592 atoms for SevenNet-PM-M) and the extra sum kernel.

Measured on an RTX 2080 Ti (4 SevenNet layers, alternated A/B against the
stream-safe build): backward 1.00x, double backward 1.04x, outputs within 4e-7
of stock. dL/din2 now depends on atomic order, like dL/din1 already did.
Python and LAMMPS (torch_register.cpp) paths updated; LAMMPS path not tested.


 flashTP_e3nn/sptp_exp_opt_large/bwd_bwd_sptp_linear_v2_shared_exp.cu        |  8 ++++----
 flashTP_e3nn/sptp_exp_opt_large/bwd_bwd_sptp_linear_v2_shared_exp_double.cu |  8 ++++----
 flashTP_e3nn/sptp_exp_opt_large/bwd_sptp_linear_shared_exp.cu               |  9 ++++-----
 flashTP_e3nn/sptp_exp_opt_large/bwd_sptp_linear_shared_exp_double.cu        |  8 ++++----
 flashTP_e3nn/sptp_exp_opt_large/fused_e3nn_exp_opt_large.py                 | 16 ++++------------
 flashTP_e3nn/sptp_exp_opt_large/torch_register.cpp                          |  4 ++--
 6 files changed, 22 insertions(+), 31 deletions(-)
### aceab5b Experimental: generated per-layer kernels (backend="codegen")

flashTP_e3nn/codegen.py generates, compiles (torch load_inline, cached) and wraps
CUDA kernels for one uvu layer: forward, backward and double backward, same math,
layouts and work split as the sptp_exp_opt_large kernels (warp = edge run x exec,
lane = channel), with:
- path structure, Clebsch-Gordan values and path weights compiled in as literals,
  so per-lane values live in registers: no shared-memory arrays, no __constant__
  uploads, no per-call setup;
- a warp takes RUN=8 consecutive edges: with destination-ordered edges the output
  (forward) and dF/dO (double backward) sums of a destination stay in registers
  and are written once per run, and dL/dO is loaded once per run;
- per-op choices (one kernel per in1 irrep, register-cache threshold, atomics
  staged through shared memory) set from alternated A/B on an RTX 2080 Ti;
- launches on the current stream and device (graph-safe by construction).

Opt-in: uvu_TP(..., backend="codegen") or FLASHTP_BACKEND=codegen. float32 and
Python autograd only (no LAMMPS/TorchScript); first build of a layer compiles for
about two minutes.

RTX 2080 Ti, 24 SevenNet layers (7net-0, 7net-l3i5, PM-S, PM-M; 768 and 2,592
atoms), alternated against stock FlashTP: forward 6.2x, backward 6.2x, double
backward 7.2x in total (per layer 4.0-8.5x), outputs within 5.2e-7 relative.


 flashTP_e3nn/codegen.py | 410 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 flashTP_e3nn/flashTP.py |  13 ++-
 2 files changed, 422 insertions(+), 1 deletion(-)
### c3fbfc0 codegen: keep PyTorch headers out of the CUDA file (first build 3.5-5x faster)

The generated .cu now holds only the kernels and extern "C" launch functions
taking raw pointers and a cudaStream_t; the PyTorch wrappers (checks, device
guard, allocation, current stream) are in the C++ file. nvcc no longer parses the
PyTorch headers: first build of a layer 25-35 s instead of about 130 s on a lab machine
(4 CPUs). Kernels unchanged. Inputs are also checked to be float32/int32.


 flashTP_e3nn/codegen.py | 63 ++++++++++++++++++++++++++++++++++++++++-----------------------
 1 file changed, 40 insertions(+), 23 deletions(-)
### 0d29244 codegen: TorchScript ops, so LAMMPS (e3gnn, e3gnn/parallel) can use the generated kernels

One shared library (flashtp_gen_registry) defines the ops flashtp_gen::fwd/bwd/bwdbwd (raw) and
flashtp_gen::tp (differentiable twice through C++ autograd). Each layer's library holds only its kernels
(internal linkage) and hidden, key-named launchers, which it registers with the shared library when loaded,
so many layer libraries can be preloaded into one process. GeneratedUvuTP is now TorchScript-compatible
(forward = one call of flashtp_gen::tp), so uvu_TP(..., use_lammps=True) with backend codegen deploys.
LAMMPS loads codegen.loaded_libraries(), e.g. with LD_PRELOAD.

Checked on GH200 (a supercomputer, torch 2.5.1): whole model vs stock FlashTP dF <= 7e-6 eV/A, training-step
weight gradients 1e-7; deployed PM-S in LAMMPS, 12,000 atoms: forces within 1e-5 eV/A of the stock deploy,
serial and 2 GPUs; NPT MD at 49k atoms per GPU on 2 GPUs: 50-51 s against 83-84 s per 100 steps.


 flashTP_e3nn/codegen.py | 244 ++++++++++++++++++++++++++++++++++++++++++++++++--------------------
 flashTP_e3nn/flashTP.py |   9 +--
 2 files changed, 178 insertions(+), 75 deletions(-)
### 4426af6 codegen: flashtp_gen::radial_tp, last radial layer and tensor product over chunks of edges

w = scale * h @ wl is computed per chunk of edges in the forward pass and recomputed in the backward pass, so
memory holds the radial hidden features (edges x 64) instead of the per-edge weights (edges x 960 for the last
SevenNet-PM-S layer). First derivatives only (inference); the weight-matrix gradient is computed only when
autograd asks for it.

Checked on GH200: gradients against tp(scale * h @ wl) within 1e-6 for chunks of 1,000 to all edges; PM-S in
LAMMPS (8 GPUs, study patch that swaps SevenNet's convolutions at deploy time): trajectories equal to the
unchunked kernels, 0.57 against 0.52 s per step at 49,152 atoms per GPU (stock FlashTP 0.87), GPU memory 26 against
70 GB, and 210,912 atoms per GPU run (stock FlashTP: out of memory at 69,984).


 flashTP_e3nn/codegen.py | 69 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 1 file changed, 69 insertions(+)
### 093772f codegen: input checks, launch checks, guards; tests against e3nn

- Every op checks shapes and devices against the layer its key names (the registry now stores in1, in2, weight
  and output sizes; layer libraries register through flashtp_gen_register_v2, so an old layer library fails to
  load instead of registering without sizes), and refuses edge counts beyond 32-bit indices.
- C10_CUDA_KERNEL_LAUNCH_CHECK after every launch (e.g. a library built for another GPU no longer fails silently).
- radial_tp refuses to be differentiated twice, tp refuses third derivatives (raw kernels in those backwards).
- Registry code in namespace flashtp_gen_impl; a key registered twice with different sizes is reported.
- Unsupported layers raise ValueError instead of assert (python -O).
- GeneratedUvuTP: in eager Python the op is called outside torch.compile graphs (torch.compiler.disable); scripted
  models call it directly.
- tests/test_codegen.py: against e3nn in float64 up to second derivatives including d/d(output cotangent),
  TorchScript, radial_tp for chunks of 1 edge to all edges with and without the weight gradient, empty edge lists,
  and the refusals. A100 (torch 2.5.1): 86 checks pass; tests/test_streams.py with FLASHTP_BACKEND=codegen passes
  (side stream, CUDA graphs, torch.compile).


 flashTP_e3nn/codegen.py | 152 +++++++++++++++++++++++++++++++++++++++++++++----------------
 tests/test_codegen.py   | 167 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 2 files changed, 280 insertions(+), 39 deletions(-)
### 24a470c Harden generated ops after external audits (v6)

- generator: lock around generation and load_inline; run must be 1-64
- toolchain and GPU architecture in the generated source (library hash)
- registry keeps the first registration; optional index check
  (FLASHTP_GEN_CHECK_INDICES=1)
- warn when codegen is requested with a dtype other than float32
- tests: failures enforced (exit 1), tighter tolerance, non-power-of-two
  scale, refusals, index check, uncached and split/unsplit code paths;
  test_streams.py --strict

Tested on A100 (job 10332415, 10332525): 0 failures.


 flashTP_e3nn/codegen.py |  49 ++++++++++++++++++++++----
 flashTP_e3nn/flashTP.py |   2 ++
 tests/test_codegen.py   | 128 ++++++++++++++++++++++++++++++++++++++++++++++++++++++--------------
 tests/test_streams.py   |  15 +++++++-
 4 files changed, 161 insertions(+), 33 deletions(-)
### de62697 codegen: flashtp_gen::radial_mlp_tp, the whole radial network and tensor product over chunks of edges

The two SiLU hidden layers of SevenNet's radial network (e3nn FullyConnectedNet
[nb, k, k, P]) and its last linear layer run per chunk of edges inside the
operator and are recomputed in the backward pass, so only the radial basis
(edges x nb) is kept instead of the hidden activations and per-edge weights.
First derivatives only (energy, forces, stress).

Test against tp(x, y, FullyConnectedNet(basis)): output and gradients for x, y,
basis and the three weight matrices within 1.1e-6 relative for chunks of 1 edge
to all edges; full suite 0 failures (A100, job 10332811).


 flashTP_e3nn/codegen.py | 107 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 tests/test_codegen.py   |  57 +++++++++++++++++++++++++++++++++++-
 2 files changed, 163 insertions(+), 1 deletion(-)
### 45db706 tests: radial_mlp_tp against float64 e3nn with non-power-of-two constants; strict runner fails on NaN

After the tri audit of 2026-11-16:
- test_radial_mlp_tp_general: float64 e3nn reference (TensorProduct + index_add,
  FullyConnectedNet [7, 48, 56, P], variance_in 0.7, variance_out 1.3: no constant
  a power of two), unsorted destinations, four gradient-request patterns, chunks 7,
  333 and all, empty edge list; chunk = E in test_radial_mlp_tp
- test_streams.py all --strict: non-finite errors and a child's non-zero exit fail

A100 (job 10333859): test_codegen 0 failures, test_streams --strict 0 failed.


 tests/test_codegen.py | 71 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++---
 tests/test_streams.py | 12 +++++++++---
 2 files changed, 77 insertions(+), 6 deletions(-)
### 6188335 codegen: flashtp_gen::radial_mlp_tp_out, output rows for local atoms only (opt-in)

Parallel LAMMPS (e3gnn/parallel): destinations are always local atoms, so the
convolution output needs only n_out = nlocal rows instead of local + ghost.
Backward checks gout has n_out rows; FLASHTP_GEN_CHECK_INDICES=1 checks dst < n_out.

Measured on one A100-40GB (job 10341484, PM-S whole network, one rank,
187,500 atoms with 80,712 ghosts): no change in peak (37,075 MiB both), step
time (88.7-89.9 s per 20 steps) or capacity (210,912 runs, 236,196 fails both);
PM-M capacity also unchanged (49,152). Forces agree with stock within 7.9e-6 eV/A.
The ghost cost lies elsewhere; kept as an opt-in (radial_chunk_patch local_out).


 flashTP_e3nn/codegen.py | 36 ++++++++++++++++++++++++++++++------
 tests/test_codegen.py   | 58 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++--
 2 files changed, 86 insertions(+), 8 deletions(-)
### 0077682 codegen: radial_mlp_tp one-chunk fallback: when all edges fit in one chunk, keep the activations for the backward pass instead of recomputing them (FLASHTP_RADIAL_FALLBACK=0 turns it off); test against the fallback off



 flashTP_e3nn/codegen.py | 52 ++++++++++++++++++++++++++++++++++++++++------------
 tests/test_codegen.py   | 56 ++++++++++++++++++++++++++++++++++++++++++++++++++++++--
 2 files changed, 94 insertions(+), 14 deletions(-)
### e07067e codegen: radial_mlp_tp fallback capped: keep the activations only if they are under 5% of the GPU's total memory (FLASHTP_RADIAL_FALLBACK_FRACTION, or FLASHTP_RADIAL_FALLBACK_BYTES); test of the cap



 flashTP_e3nn/codegen.py | 25 ++++++++++++++++++++-----
 tests/test_codegen.py   | 22 +++++++++++++++++++++-
 2 files changed, 41 insertions(+), 6 deletions(-)
### 887ddd7 codegen: fixes after the audits of the preview package

- the shared op library is built under a name that carries the toolchain fingerprint (PyTorch, CUDA, GPU arch,
  CPU architecture, C++ ABI), like the layer libraries, so environments sharing one TORCH_EXTENSIONS_DIR cannot load
  each other's build; the fingerprint now also names the CPU architecture and the C++ ABI
- FLASHTP_RADIAL_FALLBACK (0 or 1), FLASHTP_RADIAL_FALLBACK_BYTES (whole number >= 0) and
  FLASHTP_RADIAL_FALLBACK_FRACTION (0 to 1) are checked; a malformed value raises instead of being read as 0 or as
  an unbounded cap; an empty value means unset
- edges without nodes (and radial_mlp_tp_out with edges but no output rows) are refused before any launch
- the backward of tp, radial_tp and radial_mlp_tp returns no gradients when none flows in
- a layer without tensor-product paths is refused at generation
- tests: test_guards (malformed settings, edges without nodes, empty layer, op library name)


 flashTP_e3nn/codegen.py | 47 ++++++++++++++++++++++++++++++++++++++++-------
 tests/test_codegen.py   | 43 ++++++++++++++++++++++++++++++++++++++++++-
 2 files changed, 82 insertions(+), 8 deletions(-)
### 8482629 codegen: second round of package audit fixes

- a layer library's hash includes the name of the op library it links to, so a changed op library never relinks an
  existing layer library in place (older deployments keep matching their manifests)
- a layer with no exec (e.g. a zero-channel irrep) is refused at generation, like an empty instruction list
- one #include <string> instead of two
- test_guards: an empty FLASHTP_RADIAL_FALLBACK_FRACTION is compared with the setting unset (tolerance 1e-6)


 flashTP_e3nn/codegen.py | 10 ++++++----
 tests/test_codegen.py   |  3 ++-
 2 files changed, 8 insertions(+), 5 deletions(-)
### e221696 codegen: fixes for the audits of 20 Nov (package 0.0.5)

- the four differentiable ops (tp, radial_tp, radial_mlp_tp, radial_mlp_tp_out)
  accept non-contiguous int32 edge indices;
- the fallback settings are parsed on every call, so a malformed one is refused
  also when the edges need several chunks or there are none;
- SiLU derivative in the radial_mlp_tp backward: at::silu_backward (one kernel)
  instead of six elementwise operations;
- run=True and an unknown backend are refused; an empty FLASHTP_CODEGEN_RUN
  means the default.

test_codegen.py: test_audit_20261120 (13 checks fail before this commit).


 flashTP_e3nn/codegen.py | 27 +++++++++++++-------------
 flashTP_e3nn/flashTP.py |  6 ++++--
 tests/test_codegen.py   | 71 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++-
 3 files changed, 88 insertions(+), 16 deletions(-)
### 92fc9ae version 0.1.0+lechunk0.0.6 (no kernel change)

The fork reported itself as FlashTP 0.1.0 (setup.py: 0.1.1), so an installed
environment could not tell it from upstream. Same version string in
pyproject.toml, setup.py and flashTP_e3nn/__init__.py; tests/test_streams.py:
usage line with the file's own name.


 flashTP_e3nn/__init__.py | 2 +-
 pyproject.toml           | 2 +-
 setup.py                 | 2 +-
 tests/test_streams.py    | 2 +-
 4 files changed, 4 insertions(+), 4 deletions(-)

## SevenNet

No SevenNet file is changed. `lechunk/` holds the scripts that convert SevenNet's convolutions at run time and call SevenNet's own deploy and train (see `lechunk/README.md`).

### Changes to the LeChunk scripts after the audits of this package (19 Nov)

- `deploy_chunked.py`: pretrained names (`7net-0`) resolved before deploying and hashing; `FLASHTP_BACKEND=codegen` set, not defaulted; checks that generated libraries were built; `.pt` added to the output name if missing; `--parallel` needs a new or empty folder; incompatible options refused; the manifest written only after a successful deploy; `--preload` also checks the model files and reports missing files cleanly.
- `radial_chunk_patch.py`: every convolution checked before any is changed; the radial network must be e3nn's `FullyConnectedNet` ending in a plain linear layer (also without `--whole-mlp`); chunk sizes and budgets must be positive; with no edges the node features stay in the autograd graph.
- `radial_chunk_train.py`: only SevenNet's pointwise activations accepted; autocast refused. `lechunk_train.py`: negative `LECHUNK_EDGES` refused; also hooks `sevenn.model_build`; fails if the model was never built through the hook.
- `radial_chunk_check.py`: checkpoint files accepted; tolerances and an exit status; every repeat compared. `radial_chunk_train_check.py`: an out-of-memory run no longer passes; `radial_chunk_train_tests.py`: tests of the new refusals.

### 0.0.7 (25 Nov): per-chunk training

No kernel, operator, deploy or MD change: only `lechunk/radial_chunk_train.py`, its tests and the docs.

- **Training cost no longer grows with the batch**: in 0.0.6 each chunk of the training wrapper worked on node arrays of the whole batch (the convolution output and the gradient with respect to the node features, and two more in the double backward), so a step's time per atom grew with the batch. Each chunk now works on its own atoms: the destination atoms of its edges (a contiguous block, since edges are taken in order of destination and sorted once if they are not) and the sources its edges read, renumbered locally. Its outputs are added into its block's rows and its gradients added at its atoms.
- **Audit of 0.0.7** (four independent runs; no critical or high finding) and its fixes: chunks hold at most `chunk` edges again (the candidate cut chunks between two destinations, so an atom with more edges than `chunk` was never split and a chunk could exceed the setting); output rows of an atom split across two chunks are added; unused saved indices removed; test 7 extended (atoms without edges at the start of the batch and inside a structure, a structure without edges, chunks that split atoms, chunk equal to the number of edges, tighter tolerances with an elementwise check); a GPU check with stock FlashTP's kernels; the docs' figures restated with their conditions.

### 0.0.6 (23 Nov): the findings of the audit of 0.0.5

No kernel and no operator changes: `codegen.py` is byte-identical to 0.0.5.

- **Correction**: 0.0.2-0.0.5 said that SevenNet-Polar `a22a125` keeps per-edge arrays on the stack. It does not; upstream SevenNet 0.13.0 does (segfault at 2,592 and 12,000 atoms with an 8 MB stack).
- **Wrong species, now refused**: SevenNet's deploy writes LAMMPS's species list in the order of the `type_map` keys. `deploy_chunked.py` and `examples/03_deploy.sh` refuse a checkpoint where that is not the index order (`deploy_chunked.py --check-checkpoint CHECKPOINT` for use before `sevenn get_model`).
- **Checkpoint overwritten, now refused**: an output that is the checkpoint itself or a link to it.
- **False passes, now failures**: `05_compare.py --check` with a failed, missing or never-compared arm; the model check without a comparison over several chunks, or with a NaN behind another value; the training check with no converted convolution, with all edges in one chunk, or with energy, forces, stress or loss out of tolerance; a NaN gradient is now also the one it reports. `01_unit_tests.sh` says when the two-GPU test was skipped.
- `deploy_chunked.py`: builds in a staging folder, so a failed deploy leaves the previous model and manifest; manifests record the final paths; `--preload` follows links and refuses an empty library list; folders with a space, colon or comma are refused, also the default cache.
- `radial_chunk_patch.py`, `radial_chunk_train.py`: convolutions with hooks or overridden forwards are refused, process-wide module hooks give a warning; a second inference conversion with other settings is refused.
- Both checks take `--modal` (`02_model_check.sh MODEL MODAL`); the model check also `--cell`.
- `examples/env.sh` works in zsh and stops if it does not find the package. `03_deploy.sh`: `LECHUNK_NAME`, and a lock while publishing. `04_lammps_ladder.sh`: works in folders with spaces; TERM stops LAMMPS and the sampler; NMAX below 4 refused; MIG UUIDs accepted (not tested); missing memory samples reported; a hint after exit 134. `lmp_preload.sh` keeps an existing `LD_PRELOAD`. `examples/md/in.h2h` keeps only SevenNet's serial pair style (the ML-IAP, Allegro and NequIP branches of the head-to-head study are not part of the package).
- USAGE.md and INSTALL.md: paths quoted in every command; INSTALL's cache folder as in env.sh. USAGE.md: a complete parallel LAMMPS example, and distributed training (`-d`) from graphs built first. From raw structures SevenNet's ranks race on the graph cache (6 of 30 two-GPU starts failed, without LeChunk), and its Logger hides errors of ranks other than 0, so that the run hangs.
- FlashTP reports itself as `0.1.0+lechunk0.0.6`. SevenNet's MIT notice is included (`LICENSE.SevenNet`). The folder is named after the version.
- Docs after the tag (23 Nov): README's table of largest systems adds SevenNet-0 and SevenNet-nano; VERSIONS.md: SevenNet-0 on the RTX PRO 6000 with 0.0.3 ran 1,500,000 atoms (out of memory at 1,591,812), not "at least 1,168,032". README: a table of time per MD step (µs per atom-step and s per step), stock against LeChunk at the largest size both ran, and LeChunk at its largest. Both tables add SevenNet-PM-S and SevenNet-PM-M (RTX 4090; RTX PRO 6000 with a field).
- Docs after an audit (24 Nov): README and VERSIONS date 0.0.6 to 23 Nov; VERSIONS.md: operators within 1.1e-6 of float64 e3nn on an A100 80GB, MD within 1.4 combined standard errors (largest 1.32), README's 0.0.5 rows timed with 0.0.5; INSTALL.md and README: `TORCH_CUDA_ARCH_LIST` as one value without `+PTX`; USAGE.md: mixed precision refused in training, `enable_cueq` and `enable_oeq` models untested.

### 0.0.5 (22 Nov): the open items of the audits of 20 Nov

- FlashTP: the differentiable ops accept non-contiguous int32 edge indices; malformed `FLASHTP_RADIAL_FALLBACK*` settings are refused at the first call at any size; the SiLU derivative in the backward pass uses PyTorch's fused `silu_backward`; an unknown `FLASHTP_BACKEND` and `run=True` are refused; an empty `FLASHTP_CODEGEN_RUN` means the default.
- `deploy_chunked.py`: models can be moved with their manifest; `--preload` also takes the folder of a parallel deployment; a `TORCH_EXTENSIONS_DIR` with a space or colon is refused. `deploy_modal.py`: usage message; the manifest records the modal.
- `radial_chunk_train.py` refuses a second conversion with another chunk size; an empty `LECHUNK_EDGES` means the default.
- `examples/03_deploy.sh`: the modal is part of the name; all three deployments are built in a staging folder and replace the previous ones only when all succeeded. **Names change for multi-modal models** (`7net-omni_mpa` where it was `7net-omni`).
- **Bug in 0.0.4**: its ladder tested the selected GPU with `nvidia-smi -i GPU -L`, which nvidia-smi always refuses, so it always sampled the memory of GPU 0. On a node with several GPUs the peak_MiB column of 0.0.4 is that of GPU 0, whichever GPU ran LAMMPS; timings and largest sizes are not affected.
- `examples/04_lammps_ladder.sh`: samples the GPU by UUID and records it; non-finite thermo is an error; says when NMAX, not memory, ended the ladder; passes the fallback settings through Open MPI.
- `examples/05_compare.py`: exit status 1 on missing or invalid runs; `--check` compares against tolerances.
- `examples/env.sh` adds FlashTP's folder to `LD_LIBRARY_PATH`.

### 0.0.4 (20 Nov)

- `examples/04_lammps_ladder.sh`: without `GPU=`, it keeps the GPU the scheduler assigned (`CUDA_VISIBLE_DEVICES`) instead of forcing GPU 0, which could pick another job's card on a multi-GPU node; nvidia-smi was meant to sample the same card (it did not: see 0.0.5).

### 0.0.3 (20 Nov)

- `examples/04_lammps_ladder.sh` works with Intel MPI and MPICH as well as Open MPI: it detects the MPI of `mpirun` and passes Open MPI's `-x`/`--bind-to` options only to Open MPI (Intel MPI rejected them, exit 255, on a machine whose login shell loads Intel oneAPI).
- INSTALL.md: troubleshooting for that error; LAMMPS must run with the MPI it was built with.

### 0.0.2 (20 Nov): from the first installs on lab machines

- `examples/lmp_preload.sh` lifts the stack limit (`ulimit -s unlimited`) before starting LAMMPS: SevenNet's pair style in upstream SevenNet 0.13.0 keeps per-edge arrays on the stack and segfaulted from 2,592 SevenNet-0 atoms with an 8 MB limit (0.0.2-0.0.5 named the wrong version here).
- `examples/04_lammps_ladder.sh`: the memory sampler's cleanup no longer prints `smi: unbound variable`.
- INSTALL.md: two more troubleshooting entries (the segfault; `flashtp_large_core...so` not found by LAMMPS).

### Second round (19 Nov, late evening)

- `radial_chunk_check.py` fails if no convolution was converted. `deploy_chunked.py --preload MANIFEST MODEL` also checks that MODEL is one of the manifest's models; `--emb-once` without `--parallel` is refused before anything is touched. `lechunk_train.py --help` exits normally. The autocast test calls one converted convolution directly.
- `examples/04_lammps_ladder.sh`: a run counts only with exit status 0 and both runs complete with the right atom count; only a CUDA out-of-memory message counts as a capacity limit (a host-memory or MPI failure stops the ladder with an error); the preload check names the model; columns quoted. `05_compare.py` checks both thermo blocks (steps 0 and 10, then 0, 10 and 20).
