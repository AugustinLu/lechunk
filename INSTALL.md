# Installation

One Linux machine with an NVIDIA GPU (compute capability 7.0 or newer), its driver, and a CUDA toolkit whose
version matches PyTorch's CUDA. About 30 minutes, most of it compiling.

Commands below assume you are in this folder (the one that holds `README.md`):

```bash
export LECHUNK_HOME=$PWD
```

## 1. Python environment

```bash
conda create -n lechunk python=3.10 -y
conda activate lechunk
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the CUDA build that matches your driver
pip install e3nn ase ninja
pip install sevenn==0.13.0   # upstream SevenNet from PyPI: tested on one GPU with SevenNet-0 (VERSIONS.md)
# or the more widely tested SevenNet-Polar at commit a22a125 (0.12.2.dev0), from its repository or a local clone:
#   pip install "git+<SevenNet-Polar repository URL>@a22a125"     or     pip install <path to the clone>
```

A CUDA toolkit with `nvcc` is needed twice: to build FlashTP (§2), and when a model is deployed, because the generated
kernels are compiled for each layer at that moment (`torch.utils.cpp_extension.load_inline`). Either use the system
toolkit (`export CUDA_HOME=/usr/local/cuda-12.8; export PATH=$CUDA_HOME/bin:$PATH`) or conda's:

```bash
conda install -c nvidia cuda-toolkit=12.8 -y          # same major.minor as torch.version.cuda
export CUDA_HOME=$CONDA_PREFIX
# conda keeps CUDA's headers and libraries under targets/, where load_inline does not look:
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib
```

Then set, in every shell that deploys or runs models (`examples/env.sh` holds all of these):

```bash
export TORCH_CUDA_ARCH_LIST=8.9                     # one value, no +PTX (the builds below need a plain number); your GPU: 7.0 V100/TITAN V, 8.0 A100, 8.9 RTX 4090, 9.0 H100/GH200, 12.0 RTX PRO Blackwell
export TORCH_EXTENSIONS_DIR=$HOME/.cache/lechunk_ext/$(basename "${CONDA_PREFIX:-env}")_sm$(echo "$TORCH_CUDA_ARCH_LIST" | tr -d '.' | tr ';, ' '___')
                                                      # where the per-layer kernel libraries are built and kept;
                                                      # LAMMPS loads them from here, so keep it (not /tmp). One folder
                                                      # per environment and GPU type. No space, colon or comma in it
```

## 2. FlashTP (this folder's copy)

```bash
cd "$LECHUNK_HOME/flashtp"
pip install -r requirements.txt
CUDA_ARCH_LIST="$(echo "$TORCH_CUDA_ARCH_LIST" | tr -d .)" pip install . --no-build-isolation   # your GPU without the dot; up to 10 minutes
cd "$LECHUNK_HOME"
python -c "import flashTP_e3nn, flashTP_e3nn.codegen as c; print(flashTP_e3nn.__version__, flashTP_e3nn.__file__, c.__file__)"
```

It prints the version `0.1.0+lechunk0.0.6`. One LeChunk build per process: loading the operator libraries of two
different builds into one process aborts (`Only a single TORCH_LIBRARY can be used to register the namespace ...`).

This replaces FlashTP 0.1.0 in the environment. Without `FLASHTP_BACKEND=codegen` it runs FlashTP's own kernels, with
the two fixes listed in [CHANGES.md](CHANGES.md) (current stream and device; dL/din2 summed in the kernel). To compare
against an untouched FlashTP 0.1.0, use a second environment.

## 3. LAMMPS

Built as for stock FlashTP, with SevenNet's patch script (it links the FlashTP library installed in §2):

```bash
git clone -b stable_2Aug2023_update3 --depth 1 https://github.com/lammps/lammps.git
sevenn patch_lammps lammps --flashTP
cd lammps && mkdir build && cd build
cmake ../cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=ON -DBUILD_OMP=OFF \
  -DCMAKE_PREFIX_PATH=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)') \
  -DCMAKE_CUDA_ARCHITECTURES="$(echo "$TORCH_CUDA_ARCH_LIST" | tr -d .)" -DMKL_INCLUDE_DIR=$CONDA_PREFIX/include
make -j 8
export LMP=$PWD/lmp
cd "$LECHUNK_HOME"
```

SevenNet's own LAMMPS instructions apply (MKL headers, MPI); nothing in this step is specific to LeChunk. Use a LAMMPS
folder without spaces: `sevenn patch_lammps` splits its paths on them and still exits 0.

## 4. First checks

From this folder (the one that holds `README.md`):

```bash
source examples/env.sh        # edit it first: GPU architecture, LMP, extension folder
bash examples/01_unit_tests.sh
bash examples/02_model_check.sh           # a multi-modal model: bash examples/02_model_check.sh 7net-omni mpa
```

`env.sh` works in bash and zsh, and stops with an error if it cannot find the package. `01` runs FlashTP's tests on the GPU: the generated operators against e3nn, and the stream and device tests with
FlashTP's own kernels and with the generated ones. It ends with `ALL TESTS PASSED` (exit status 0), with `SKIPPED` named on one
GPU, where the two-GPU device test cannot run. `02` compares
SevenNet-0 with LeChunk against the same model without chunking (energy, forces, stress, radial-weight gradients, a
structure without edges) and prints the peak memory of a model call; it ends with `CHECK passed`. Then continue with
[USAGE.md](USAGE.md).

## Troubleshooting

| symptom | cause and fix |
|---|---|
| `cuda_runtime.h: No such file` or `cannot find -lcudart` while deploying | `load_inline` cannot find conda's CUDA: set `CPATH` and `LIBRARY_PATH` as in §1 |
| a deploy takes minutes the first time | each layer's kernels are compiled once and cached in `TORCH_EXTENSIONS_DIR`; later deploys reuse them |
| LAMMPS: `Unknown builtin op: flashtp_gen::...` | the generated libraries were not preloaded: see USAGE.md, "Running LAMMPS" |
| LAMMPS: `undefined symbol` naming Python, when preloading | load the Python library first: `export LECHUNK_PRELOAD_EXTRA=$CONDA_PREFIX/lib/libpython3.10.so` (your Python version; needed on one of the tested machines) |
| LAMMPS hangs or fails at start with `LD_PRELOAD` set | an MPI singleton starts a helper daemon that inherits the preload: always run `mpirun -np 1 examples/lmp_preload.sh ...` |
| `library changed since deployment` or `model file changed since deployment` | the cached kernel library or the model was rebuilt after the deploy: deploy again |
| LAMMPS: `Segmentation fault` (exit 139) at the first step, from a few thousand atoms on | the pair styles of upstream SevenNet 0.13.0 keep per-edge arrays on the stack; with an 8 MB stack limit they overflow (reproduced at 2,592 and 12,000 atoms). `examples/lmp_preload.sh` lifts the limit (`ulimit -s unlimited`); when you run LAMMPS yourself, run `ulimit -s unlimited` first. SevenNet-Polar `a22a125` allocates them on the heap and ran both sizes with 8 MB; its parallel style keeps one array of natoms + 1 integers on the stack, which would overflow 8 MB near 2 million atoms |
| ladder: exit 255 with `unrecognized argument x` | the `mpirun` on `PATH` is Intel MPI (e.g. oneAPI loaded by the login shell) while the examples before 0.0.3 used Open MPI options. Since 0.0.3 the ladder detects the MPI. LAMMPS must be run with the same MPI it was built with: `ldd $LMP \| grep libmpi` |
| LAMMPS: `flashtp_large_core...so: cannot open shared object file` | add FlashTP's folder to the library path: `FTP=$(python -c 'import flashTP_e3nn, os; print(os.path.dirname(flashTP_e3nn.__file__))') && export LD_LIBRARY_PATH=$FTP:$LD_LIBRARY_PATH` |
| ladder stops with `fail_rc134` near the GPU's memory limit, and the `.screen` file has a backtrace but no message | seen with a conda libstdc++ that does not print C++ exceptions: the abort is an out-of-memory error without its text. Load the system's library first, `export LECHUNK_PRELOAD_EXTRA=/usr/lib/x86_64-linux-gnu/libstdc++.so.6`, and the ladder reports OOM |
| a deploy fails or loads a stale library after a PyTorch or CUDA upgrade | use a new `TORCH_EXTENSIONS_DIR` for each environment and GPU type (as `examples/env.sh` does) |
| errors while several processes deploy at once | the first deploy of a layer compiles it into the cache; deploy once, then start parallel jobs (they only load) |
| deploy: `type_map does not list the species in index order` | SevenNet's deploy would give LAMMPS the wrong species for this checkpoint; the message gives the one-line fix. Checkpoints that SevenNet wrote itself are in order |
| `Only a single TORCH_LIBRARY can be used to register the namespace ...` | two LeChunk builds in one process (e.g. two `TORCH_EXTENSIONS_DIR` in one preload list): use one |
| `codegen: needs ... a multiple of 32 channels` | the generated kernels support weighted uvu paths with channel counts that are multiples of 32; deploy that model with stock FlashTP |
