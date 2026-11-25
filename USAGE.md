# Usage

All commands assume `source examples/env.sh` (it sets `LECHUNK_HOME`, `TORCH_CUDA_ARCH_LIST`, `TORCH_EXTENSIONS_DIR`
and `LMP`). A model can be a checkpoint file or a SevenNet pretrained name (`7net-0`, `7net-omni`, ...), as for
`sevenn get_model`.

## Deploying a model for LAMMPS

Three ways, same model, same LAMMPS:

| | command | what runs |
|---|---|---|
| stock FlashTP | `env -u FLASHTP_BACKEND sevenn get_model 7net-0 -flashTP -o m_stock.pt` | FlashTP's kernels (with this folder's two fixes) |
| generated kernels | `python "$LECHUNK_HOME/lechunk/deploy_chunked.py" 7net-0 m_gen.pt --plain` | per-layer generated kernels, no chunking |
| **LeChunk** | `python "$LECHUNK_HOME/lechunk/deploy_chunked.py" 7net-0 m_lechunk.pt --whole-mlp` | radial network and tensor product per chunk of edges |

- `deploy_chunked.py` runs SevenNet's own `deploy` after converting the convolutions, and writes
  `<model>.manifest.json` next to the model: checkpoint and code hashes, versions, chunk sizes, and the kernel libraries
  LAMMPS must load. It sets `FLASHTP_BACKEND=codegen` itself.
- Without `--whole-mlp` or `--plain` it chunks only the last radial layer (the earlier variant; it keeps the hidden
  features of the radial network for the whole system). Use `--whole-mlp`.
- Multi-modal checkpoints (e.g. SevenNet-omni) need a head:
  `env -u FLASHTP_BACKEND sevenn get_model 7net-omni -m mpa -flashTP -o omni_stock.pt` for stock, and
  `python "$LECHUNK_HOME/lechunk/deploy_modal.py" mpa "$LECHUNK_HOME/lechunk/deploy_chunked.py" 7net-omni omni_lechunk.pt --whole-mlp`.
- Several GPUs (`pair_style e3gnn/parallel`): add `--parallel` (the output is a new or empty folder, as
  `sevenn get_model --get_parallel`). With `--whole-mlp --parallel`, `--local-out` also skips the output rows of ghost
  atoms (opt-in; it relies on every edge destination being a local atom, which SevenNet's parallel graph guarantees).
- `--emb-once` needs a patched parallel pair style that is not part of this preview: do not use it.
- A deployed model can be moved together with its manifest (since 0.0.5); the compiled kernel libraries cannot.
- Deploy on the machine and in the environment where LAMMPS will run: the manifest records the paths of the compiled
  kernel libraries. A failed build leaves a previous model and its manifest as they were (since 0.0.6), and
  `--preload` refuses a model or library that changed since. Publishing the new files is a few renames, not one: a
  failure between them (very unlikely), or a run started while `examples/03_deploy.sh` publishes, can meet a new model
  with an old manifest, which `--preload` refuses (hash check). Do not start runs while a deploy publishes.
- Refused before anything is written (since 0.0.6): an output that is the checkpoint itself or a link to it, and a
  checkpoint whose `type_map` is not in index order (SevenNet's deploy writes LAMMPS's species list in key order, so
  LAMMPS would compute with the wrong species). `sevenn get_model` does not check the latter: before using it on a
  checkpoint from elsewhere, run `python "$LECHUNK_HOME/lechunk/deploy_chunked.py" --check-checkpoint CHECKPOINT`.
- `examples/03_deploy.sh` names the files after the checkpoint (and modal); for checkpoints with the same file name,
  give each a name: `LECHUNK_NAME=myname bash examples/03_deploy.sh path/to/checkpoint.pth`.

## Running LAMMPS

`pair_style e3gnn` and `pair_coeff * * m_lechunk.pt Zr O` exactly as for any SevenNet model. The generated kernels are
in small shared libraries that LAMMPS must load before it reads the model:

```bash
GEN_PRELOAD=$(python "$LECHUNK_HOME/lechunk/deploy_chunked.py" --preload m_lechunk.pt.manifest.json m_lechunk.pt) && export GEN_PRELOAD &&
mpirun -np 1 -x GEN_PRELOAD -x LMP -x LECHUNK_PRELOAD_EXTRA -x LD_LIBRARY_PATH -x PATH "$LECHUNK_HOME/examples/lmp_preload.sh" -in in.lammps
```

(The `&&` matter: `export X=$(...)` would hide a failed check, and LAMMPS would then start without the libraries.)
`--preload` checks the model files and every library against the hashes in the manifest, and that `m_lechunk.pt` is one of the models it describes. It does
not check the checkpoint, the code or the versions recorded there. `lmp_preload.sh` puts the libraries in front of any
existing `LD_PRELOAD`, inside the MPI
rank only (see INSTALL.md, Troubleshooting). Stock deployments need no preload. The `-x` options are Open MPI's: Intel MPI
and MPICH pass the environment by themselves, so leave them out there (`mpirun -np 1 ...`; otherwise exit 255). In an input script,
a path with a space breaks the line in two: LAMMPS splits lines on spaces, and a variable inside quotes (as in an `if`
command) is substituted only when that command runs, and its line is then split again. Keep paths free of spaces
(`examples/04_lammps_ladder.sh` uses links for this).

### Several GPUs: a complete example

Two GPUs, 4,800 atoms, Open MPI (`--oversubscribe`: without it Open MPI refuses two ranks in a Slurm job of one task).
The folder `par` must be new or empty; `pair_coeff` takes the number of segment files, then the
folder.

```bash
python "$LECHUNK_HOME/lechunk/deploy_chunked.py" 7net-0 par --parallel --whole-mlp &&
GEN_PRELOAD=$(python "$LECHUNK_HOME/lechunk/deploy_chunked.py" --preload par.manifest.json par) && export GEN_PRELOAD &&
cp "$LECHUNK_HOME/examples/md/tZrO2_12atom.lammps" . &&
cat > in.parallel <<EOF
units          metal
atom_style     atomic
atom_modify    map yes
newton         on
boundary       p p p
read_data      tZrO2_12atom.lammps
replicate      10 5 8
mass           1 91.224
mass           2 15.999
pair_style     e3gnn/parallel
pair_coeff     * * $(ls par/*.pt | wc -l | tr -d ' ') par Zr O
timestep       0.001
velocity       all create 300.0 12345 mom yes rot yes
thermo         10
fix            1 all nve
run            20
EOF
CUDA_VISIBLE_DEVICES=0,1 mpirun -np 2 --oversubscribe --bind-to none -x CUDA_VISIBLE_DEVICES -x GEN_PRELOAD -x LMP -x LECHUNK_PRELOAD_EXTRA \
  -x LD_LIBRARY_PATH -x PATH "$LECHUNK_HOME/examples/lmp_preload.sh" -in in.parallel
```

## Settings (environment variables)

| variable | default | effect |
|---|---|---|
| `FLASHTP_RADIAL_CHUNK_BYTES` | 2 GiB | budget for one chunk, read at deploy time: chunk = budget / (4 (P + 2 (k1 + k2))) edges, at least 32,768 (P weights per edge, k1, k2 hidden widths of the radial network). The peak workspace is about twice the budget |
| `--chunk N` (deploy option) | – | N edges per chunk in every convolution, instead of the budget |
| `FLASHTP_RADIAL_FALLBACK` | on | `0`: always recompute. On: when all edges of a convolution fit in one chunk, keep its activations for the backward pass (as without chunking), if they need at most the cap below |
| `FLASHTP_RADIAL_FALLBACK_FRACTION` / `_BYTES` | 0.05 / – | the cap, per convolution: a fraction of the GPU's total memory, or a number of bytes. `_BYTES`, when set, takes precedence and `_FRACTION` is then not read. A model with L convolutions can keep up to L times the cap in total. Both are read at every call, also with the fallback off: a malformed one is an error then too. An empty value means unset |
| `FLASHTP_CODEGEN_RUN` | 8 | edges per warp in the generated kernels (deploy time) |
| `FLASHTP_GEN_CHECK_INDICES` | off | `1`: check every edge index against the node count (slow; for debugging). Read once per process, at the first call: set it before starting |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` in `env.sh` | PyTorch's allocator then grows its segments instead of reserving new ones, so less memory is lost to fragmentation. The examples' capacities were measured with it |
| `LECHUNK_NAME` (example 03) | the checkpoint's name | name of the three deployed models |

## Training on large structures

```bash
LECHUNK_EDGES=32768 python "$LECHUNK_HOME/lechunk/lechunk_train.py" input.yaml [sevenn train options]
```

Same arguments and outputs as `sevenn train`; every convolution is chunked over edges, including the double backward of
force and stress losses, and checkpoints are ordinary SevenNet checkpoints. `LECHUNK_EDGES=0` trains without chunking
for comparison. One process per GPU, serial models only; mixed precision is refused. Models built with `enable_cueq` or `enable_oeq`
are converted but have not been tested. A chunked step costs more than an unchunked one where both
fit: 1.4-2.0× per step, measured on an RTX 4090 with the generated kernels, SevenNet-0 and SevenNet-l3i5, 768 to 6,144
atoms. Since 0.0.7 each chunk handles only its own atoms (edges need not be sorted): on the same card the time per atom
stayed flat from 6,144 atoms to the largest batch (README), where in 0.0.6 it grew with the batch. A chunk holds at most
`LECHUNK_EDGES` edges; an atom whose edges straddle two chunks gets the sum of both.

Several GPUs (`sevenn train -d`): **build the graphs before starting**, with the model's cutoff (5.0 here), and give
the built file as `load_trainset_path` in the input.

```bash
sevenn graph_build train.extxyz 5.0 -o .
# in input.yaml:   load_trainset_path: ['sevenn_data/graph.pt']
LECHUNK_EDGES=32768 python -m torch.distributed.run --standalone --nproc_per_node 2 "$LECHUNK_HOME/lechunk/lechunk_train.py" input.yaml -d
```

Two problems of SevenNet itself (with or without LeChunk) make this necessary. Given raw structures, every rank writes
and reads the same graph cache at the same time: without LeChunk, 6 of 30 two-GPU starts with SevenNet-Polar `a22a125`
failed on a half-written cache, and 30 of 30 from built graphs finished. And SevenNet's `Logger` swallows any exception
on ranks other than 0 (`a22a125` and upstream 0.13.0): that rank ends with exit status 0 and no message, and rank 0
then waits forever. A distributed run that stands still with idle GPUs has most likely lost a rank this way.

## Checks you can run

| script | what it compares |
|---|---|
| `examples/01_unit_tests.sh` | FlashTP's tests: generated operators against e3nn (float64 reference), chunk sizes from 1 edge to all edges, the fallback, stream and device safety |
| `examples/02_model_check.sh [MODEL] [MODAL]` | a SevenNet model with LeChunk against the same model unchunked: energy, forces, stress, radial-weight gradients, a structure without edges (another cell: `radial_chunk_check.py --cell FILE`) |
| `lechunk/radial_chunk_train_check.py` | one training step's energy, forces, stress, loss and parameter gradients, chunked against unchunked (`--modal M` for a multi-modal model, `--double` on the CPU for an exact check) |
| `lechunk/radial_chunk_train_tests.py` | guards of the training path, and (test 7) float64 training outputs and gradients, chunked against unchunked, for chunk sizes from 1 edge to all edges, atoms and structures without edges, and shuffled edges (CPU) |
| `examples/04_lammps_ladder.sh` + `05_compare.py` | largest system per deployment in LAMMPS, then thermo of the deployments at equal size (`--check`: pass or fail against tolerances; exit status 1 on failure, on failed runs, or if an arm was not compared; `--arms` names the arms expected) |

## Limits

- Generated kernels and LeChunk: float32, weighted `uvu` tensor-product paths, in2 multiplicity 1, channel counts that
  are multiples of 32 (SevenNet's models). Other layers are refused at deploy time.
- The inference operators give first derivatives only (energy, forces, stress); training uses
  `lechunk/radial_chunk_train.py`, Python only.
- The radial network must be SevenNet's standard one (e3nn `FullyConnectedNet` [basis, k1, k2, P], normalised SiLU);
  anything else is refused. Training accepts SevenNet's other pointwise activations too; mixed precision (autocast)
  is refused.
- One LeChunk build per process: loading the operator libraries of two builds (two versions, or two extension folders)
  into one process aborts with `Only a single TORCH_LIBRARY can be used to register the namespace`.
- A convolution with hooks, or with a `forward` set on the instance, on itself, its radial network or its tensor
  product is refused at conversion: chunking would drop it or apply it chunk by chunk. Hooks registered afterwards are
  not detected: register none on these modules. Process-wide module hooks (`torch.nn.modules.module.register_module_*_hook`,
  e.g. from a profiler) give a warning at conversion: in the converted convolutions they see the radial network once
  per chunk, or not at all.
- FlashTP's own kernels (stock deployments, or `FLASHTP_BACKEND=flashtp`) keep their tables in `__constant__` memory:
  two different layers run on two concurrent CUDA streams of one GPU can still overwrite each other's tables. SevenNet
  and LAMMPS run the layers one after another, so they are not affected. The generated kernels have no such state.
- The chunked operators trust the edge indices (checked only with `FLASHTP_GEN_CHECK_INDICES=1`): SevenNet's graphs
  satisfy this; a hand-built graph should be checked once with the variable set.
