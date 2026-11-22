# Usage

All commands assume `source examples/env.sh` (it sets `LECHUNK_HOME`, `TORCH_CUDA_ARCH_LIST`, `TORCH_EXTENSIONS_DIR`
and `LMP`). A model can be a checkpoint file or a SevenNet pretrained name (`7net-0`, `7net-omni`, ...), as for
`sevenn get_model`.

## Deploying a model for LAMMPS

Three ways, same model, same LAMMPS:

| | command | what runs |
|---|---|---|
| stock FlashTP | `sevenn get_model 7net-0 -flashTP -o m_stock.pt` | FlashTP's kernels |
| generated kernels | `python $LECHUNK_HOME/lechunk/deploy_chunked.py 7net-0 m_gen.pt --plain` | per-layer generated kernels, no chunking |
| **LeChunk** | `python $LECHUNK_HOME/lechunk/deploy_chunked.py 7net-0 m_lechunk.pt --whole-mlp` | radial network and tensor product per chunk of edges |

- `deploy_chunked.py` runs SevenNet's own `deploy` after converting the convolutions, and writes
  `<model>.manifest.json` next to the model: checkpoint and code hashes, versions, chunk sizes, and the kernel libraries
  LAMMPS must load. It sets `FLASHTP_BACKEND=codegen` itself.
- Without `--whole-mlp` or `--plain` it chunks only the last radial layer (the earlier variant; it keeps the hidden
  features of the radial network for the whole system). Use `--whole-mlp`.
- Multi-modal checkpoints (e.g. SevenNet-omni) need a head:
  `sevenn get_model 7net-omni -m mpa -flashTP -o omni_stock.pt` for stock, and
  `python $LECHUNK_HOME/lechunk/deploy_modal.py mpa $LECHUNK_HOME/lechunk/deploy_chunked.py 7net-omni omni_lechunk.pt --whole-mlp`.
- Several GPUs (`pair_style e3gnn/parallel`): add `--parallel` (the output is a new or empty folder, as
  `sevenn get_model --get_parallel`). With `--whole-mlp --parallel`, `--local-out` also skips the output rows of ghost
  atoms (opt-in; it relies on every edge destination being a local atom, which SevenNet's parallel graph guarantees).
- `--emb-once` needs a patched parallel pair style that is not part of this preview: do not use it.
- A deployed model can be moved together with its manifest (since 0.0.5); the compiled kernel libraries cannot.
- Deploy on the machine and in the environment where LAMMPS will run: the manifest records the paths of the compiled
  kernel libraries. A failed deploy leaves no manifest, and `--preload` refuses a model or library that changed since.

## Running LAMMPS

`pair_style e3gnn` and `pair_coeff * * m_lechunk.pt Zr O` exactly as for any SevenNet model. The generated kernels are
in small shared libraries that LAMMPS must load before it reads the model:

```bash
export GEN_PRELOAD=$(python $LECHUNK_HOME/lechunk/deploy_chunked.py --preload m_lechunk.pt.manifest.json m_lechunk.pt)
mpirun -np 1 -x GEN_PRELOAD -x LMP -x LECHUNK_PRELOAD_EXTRA $LECHUNK_HOME/examples/lmp_preload.sh -in in.lammps
```

`--preload` checks the model files and every library against the hashes in the manifest, and that `m_lechunk.pt` is one of the models it describes. `lmp_preload.sh` sets `LD_PRELOAD` inside the MPI
rank only (see INSTALL.md, Troubleshooting). Stock deployments need no preload. The `-x` options are Open MPI's: Intel MPI
and MPICH pass the environment by themselves, so leave them out there (`mpirun -np 1 ...`; otherwise exit 255).

## Settings (environment variables)

| variable | default | effect |
|---|---|---|
| `FLASHTP_RADIAL_CHUNK_BYTES` | 2 GiB | budget for one chunk, read at deploy time: chunk = budget / (4 (P + 2 (k1 + k2))) edges, at least 32,768 (P weights per edge, k1, k2 hidden widths of the radial network). The peak workspace is about twice the budget |
| `--chunk N` (deploy option) | – | N edges per chunk in every convolution, instead of the budget |
| `FLASHTP_RADIAL_FALLBACK` | on | `0`: always recompute. On: when all edges of a convolution fit in one chunk, keep its activations for the backward pass (as without chunking), if they need at most the cap below |
| `FLASHTP_RADIAL_FALLBACK_FRACTION` / `_BYTES` | 0.05 / – | the cap, per convolution: a fraction of the GPU's total memory, or a number of bytes (takes precedence). A model with L convolutions can keep up to L times the cap in total |
| `FLASHTP_CODEGEN_RUN` | 8 | edges per warp in the generated kernels (deploy time) |
| `FLASHTP_GEN_CHECK_INDICES` | off | `1`: check every edge index against the node count (slow; for debugging) |

## Training on large structures

```bash
LECHUNK_EDGES=32768 python $LECHUNK_HOME/lechunk/lechunk_train.py input.yaml [sevenn train options]
```

Same arguments and outputs as `sevenn train`; every convolution is chunked over edges, including the double backward of
force and stress losses, and checkpoints are ordinary SevenNet checkpoints. `LECHUNK_EDGES=0` trains without chunking
for comparison. One process per GPU, serial models only. A chunked step costs more than an unchunked one where both
fit (1.5-2.0× per step in the tests).

## Checks you can run

| script | what it compares |
|---|---|
| `examples/01_unit_tests.sh` | FlashTP's tests: generated operators against e3nn (float64 reference), chunk sizes from 1 edge to all edges, the fallback, stream and device safety |
| `examples/02_model_check.sh` | a SevenNet model with LeChunk against the same model unchunked: energy, forces, stress, radial-weight gradients, a structure without edges |
| `lechunk/radial_chunk_train_check.py` | one training step's parameter gradients, chunked against unchunked (`--double` on the CPU for an exact check) |
| `lechunk/radial_chunk_train_tests.py` | guards of the training path (CPU) |
| `examples/04_lammps_ladder.sh` + `05_compare.py` | largest system per deployment in LAMMPS, then thermo of the deployments at equal size (`--check`: pass or fail against tolerances; exit status 1 on failure or invalid runs) |

## Limits

- Generated kernels and LeChunk: float32, weighted `uvu` tensor-product paths, in2 multiplicity 1, channel counts that
  are multiples of 32 (SevenNet's models). Other layers are refused at deploy time.
- The inference operators give first derivatives only (energy, forces, stress); training uses
  `lechunk/radial_chunk_train.py`, Python only.
- The radial network must be SevenNet's standard one (e3nn `FullyConnectedNet` [basis, k1, k2, P], normalised SiLU);
  anything else is refused. Training accepts SevenNet's other pointwise activations too; mixed precision (autocast)
  is refused.
- FlashTP's own kernels (stock deployments, or `FLASHTP_BACKEND=flashtp`) keep their tables in `__constant__` memory:
  two different layers run on two concurrent CUDA streams of one GPU can still overwrite each other's tables. SevenNet
  and LAMMPS run the layers one after another, so they are not affected. The generated kernels have no such state.
- The chunked operators trust the edge indices (checked only with `FLASHTP_GEN_CHECK_INDICES=1`): SevenNet's graphs
  satisfy this; a hand-built graph should be checked once with the variable set.
