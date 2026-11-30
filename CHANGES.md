# Changes

LeChunk 0.1.0 (30 Nov 2026) is the first public release. It changes FlashTP 0.1.0 (the copy in `flashtp/`) and adds
the SevenNet-side scripts (`lechunk/`) and examples (`examples/`). No SevenNet file is changed.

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

### The commits

| commit | change |
|---|---|
| `4a99921` | FlashTP's kernels and constant-memory uploads run on PyTorch's current stream and device instead of the legacy default stream, which gave wrong results under CUDA graphs, `torch.compile(mode="reduce-overhead")` or a side stream; `tests/test_streams.py` |
| `f190fcc` | dL/din2 summed over execs inside the backward kernels with `atomicAdd`, which removes an (edges, execs × in2) buffer and a sum kernel |
| `aceab5b` | generated per-layer kernels (`backend="codegen"`): forward, backward and double backward with the same math and layout as FlashTP, the path structure and coefficients compiled in, a warp over 8 consecutive edges; float32 |
| `c3fbfc0` | the generated `.cu` file without PyTorch headers (first build of a layer 3.5-5 times faster); inputs checked to be float32 and int32 |
| `0d29244` | TorchScript ops (`flashtp_gen::*`), so that LAMMPS (`e3gnn`, `e3gnn/parallel`) can use the generated kernels; the layer libraries are loaded with `LD_PRELOAD` |
| `4426af6` | `flashtp_gen::radial_tp`: the last radial layer and the tensor product over chunks of edges (first derivatives) |
| `093772f` | shape, device and size checks in every op, launch checks, refusal of unsupported derivatives; tests against e3nn in float64 |
| `24a470c` | a lock around generation, the toolchain and GPU architecture in the library hash, the first registration of a key kept, an optional index check (`FLASHTP_GEN_CHECK_INDICES=1`), stricter tests |
| `de62697` | `flashtp_gen::radial_mlp_tp` (LeChunk): the whole radial network and the tensor product over chunks of edges, keeping only the radial basis per edge |
| `45db706` | tests of `radial_mlp_tp` against float64 e3nn with constants that are not powers of two; the strict test runner fails on non-finite values |
| `6188335` | `flashtp_gen::radial_mlp_tp_out`: output rows for local atoms only (opt-in, for `e3gnn/parallel`) |
| `0077682` | one-chunk fallback: when all edges fit in one chunk, the activations are kept for the backward pass instead of recomputed (`FLASHTP_RADIAL_FALLBACK=0` turns it off) |
| `e07067e` | the fallback capped at 5% of the GPU memory (`FLASHTP_RADIAL_FALLBACK_FRACTION` or `FLASHTP_RADIAL_FALLBACK_BYTES`) |
| `887ddd7` | the shared op library named after the toolchain fingerprint (PyTorch, CUDA, GPU and CPU architecture, C++ ABI); fallback settings validated; edges without nodes and layers without paths refused; no gradients returned when none flows in |
| `8482629` | a layer library's hash includes the op library it links to; layers without execs refused |
| `e221696` | non-contiguous int32 edge indices accepted; fallback settings parsed on every call; the SiLU derivative with PyTorch's fused `silu_backward`; `run=True` and unknown backends refused |
| `92fc9ae` | version string `0.1.0+lechunk0.0.6` in `pyproject.toml`, `setup.py` and `__init__.py` (no kernel change) |

## SevenNet side: `lechunk/` and `examples/`

The scripts convert SevenNet's convolutions at run time and call SevenNet's own `deploy` and `train`
([lechunk/README.md](lechunk/README.md)). What they do and refuse:

- **Conversion** (`radial_chunk_patch.py`, `radial_chunk_train.py`): every convolution is checked before any is
  changed. The radial network must be e3nn's `FullyConnectedNet` $[n_b, k_1, k_2, P]$ with SiLU hidden layers and a
  plain linear last layer, and only SevenNet's pointwise activations are accepted. Convolutions with hooks or overridden
  forwards are refused, process-wide module hooks give a warning, and a second conversion with other settings is
  refused. Chunk sizes and budgets must be positive; with no edges, the node features stay in the autograd graph.
- **Deployment** (`deploy_chunked.py`, `deploy_modal.py`): pretrained names are resolved first, the generated backend
  is set, and SevenNet's own deploy runs after the conversion (`--parallel` for `e3gnn/parallel`, into a new or empty
  folder). Each deployment is built in a staging folder, so a failed one leaves the previous model and manifest as they
  were. The manifest records the hashes of the model files and of every library, and the modal of a multi-modal
  model; `--preload` checks them, and that the model is one the manifest describes, before LAMMPS starts. A deployed
  model can be moved with its manifest. Refused: a checkpoint whose `type_map` is not in index order (SevenNet's deploy
  would write the species of LAMMPS in another order; `--check-checkpoint` checks a checkpoint beforehand), an output
  that is the checkpoint itself or a link to it, folders with a space, colon or comma, and incompatible options.
- **Training** (`radial_chunk_train.py`, `lechunk_train.py`): the forward pass keeps no graph, the first backward pass
  evaluates each chunk again with a local graph, and the double backward evaluates it once more. Each chunk works on its
  own atoms (the destinations of its edges, taken in order and sorted once if they are not, and the sources they read),
  with at most `LECHUNK_EDGES` edges (32,768 by default); an atom whose edges straddle two chunks receives both parts.
  `lechunk_train.py` runs `sevenn train` unchanged and writes ordinary SevenNet checkpoints. Autocast (mixed precision)
  and third derivatives are refused; a negative `LECHUNK_EDGES` is refused, an empty one means the default.
- **Checks**: `radial_chunk_check.py` (a model with LeChunk against the same model unchunked: energy, forces, stress,
  radial-weight gradients, a structure without edges; `--modal`, `--cell`, tolerances and an exit status; it fails if no
  convolution was converted, without a comparison over several chunks, or on a NaN); `radial_chunk_train_check.py` (one
  training step chunked against unchunked; it fails on an out-of-memory run, without a converted convolution, with all
  edges in one chunk, or out of tolerance); `radial_chunk_train_tests.py` (the guards and the exactness of the training
  path on the CPU).
- **Examples**: `env.sh` works in bash and zsh. `03_deploy.sh` builds the three deployments in a staging folder and
  publishes them under a lock (`LECHUNK_NAME` names them, the modal is part of the name). `04_lammps_ladder.sh` works
  with Open MPI, Intel MPI and MPICH, keeps the GPU the scheduler assigned and samples its memory by UUID, counts only a
  CUDA out-of-memory error as the size limit, and stops cleanly on TERM. `lmp_preload.sh` lifts the stack limit before
  LAMMPS starts (the pair style of SevenNet 0.13.0 keeps per-edge arrays on the stack). `05_compare.py --check` compares
  the deployments against tolerances, with exit status 1 on failure or on a missing comparison.

Versions 0.0.1 to 0.0.7 (19-25 November 2026) were previews for testing; 0.1.0 has the code of the last one.
