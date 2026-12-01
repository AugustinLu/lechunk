# LeChunk 0.1.0

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24716174.svg)](https://doi.org/10.5281/zenodo.24716174)

Using chunks to reduce memory footprint in MLIPs. Release 0.1.0, 30 Nov 2026.

LeChunk lets equivariant SevenNet models train with much larger batches and structures per GPU, and run larger MD
systems. It computes the radial network and the
tensor product of each convolution one chunk of edges at a time, and recomputes them chunk by chunk in the backward
pass (forces, stress) instead of keeping per-edge weights and activations for the whole system. It is built on
FlashTP, with per-layer generated CUDA kernels, and plugs into an unmodified SevenNet.

This is the first public release, **0.1.0**. What it does, where the memory goes in SevenNet, and what was measured: the technical
report [docs/LeChunk_0.1_technical_report.pdf](docs/LeChunk_0.1_technical_report.pdf). How to cite: [CITATION.cff](CITATION.cff).
Zenodo archive: <https://doi.org/10.5281/zenodo.24716174> (all versions), <https://doi.org/10.5281/zenodo.24716175> (0.1.0).

In short: use LeChunk to **train** with larger batches and larger structures per GPU (8-11 times the batch of the
other SevenNet paths on an RTX 4090), and for **MD** of systems that do not fit in the other paths (many GPUs, older
GPUs). For MD on one recent GPU, the fused LunaTP path of the current SevenNet (main branch, with radial tables) is
faster.

## Do I need SevenNet's source code?

No. Install SevenNet the usual way (`pip install sevenn`, or your SevenNet-Polar install). No SevenNet file is
changed: the scripts in `lechunk/` swap SevenNet's convolution modules for chunked ones at run time (same parameters,
in place) and then call SevenNet's own `deploy` and `train`. What you do need:

- this folder's **FlashTP** (`flashtp/`), installed in place of FlashTP 0.1.0: the generated kernels and the LeChunk
  operator live there;
- a **LAMMPS** built with SevenNet's pair styles and FlashTP (`sevenn patch_lammps --flashTP`), as for stock FlashTP.

Tested SevenNet versions are listed in [VERSIONS.md](VERSIONS.md). Other SevenNet versions with the same convolution
module (`IrrepsScatterGatterFusedConvolution`) and radial network (e3nn `FullyConnectedNet` with SiLU) should work but
have not been tested; `lechunk/radial_chunk_patch.py` refuses a model it does not recognise rather than guessing.

## What is in this folder

| folder or file | what |
|---|---|
| [INSTALL.md](INSTALL.md) | environment, FlashTP build, LAMMPS build, first checks |
| [USAGE.md](USAGE.md) | deploying models (stock, generated kernels, LeChunk), running LAMMPS, chunk settings, training |
| [VERSIONS.md](VERSIONS.md) | the software and GPUs this was tested on, and what was checked |
| [CHANGES.md](CHANGES.md) | every change against upstream FlashTP, commit by commit, and the LeChunk scripts |
| `flashtp/` | FlashTP: upstream main `d52e414` plus 17 commits (branch head `92fc9ae`). Install it with pip |
| `flashtp_patches/` | the same 17 commits as patch files (`git am`-able on upstream `d52e414`) |
| `lechunk/` | the SevenNet-side scripts: convert, deploy, train, and checks |
| `payload/` | the 12-atom tetragonal ZrO2 cell used by the checks |
| `examples/` | step-by-step scripts: tests, a model-level check, deployments, a LAMMPS size ladder, a result comparison |
| `LICENSE` | MIT licence of the LeChunk scripts (FlashTP keeps its own, `flashtp/LICENSE`) |
| `LICENSE.SevenNet` | SevenNet's MIT notice: two LeChunk scripts adapt its convolution's forward |
| `docs/` | the technical report of 0.1 (PDF) |
| `CITATION.cff`, `.zenodo.json` | citation and Zenodo metadata |
| `VERSION` | 0.1.0 |
| `MANIFEST.txt` | sha256 of every file, and the commits they come from |

## Quick start (one NVIDIA GPU)

The steps in short; [INSTALL.md](INSTALL.md) has every command, in order, from this folder.

1. An environment with PyTorch (CUDA), e3nn, ASE, ninja, SevenNet, and a CUDA toolkit (`nvcc`) matching PyTorch's
   CUDA ([INSTALL.md](INSTALL.md) §1).
2. This FlashTP, built for your GPU ([INSTALL.md](INSTALL.md) §2):
   `(cd flashtp && pip install -r requirements.txt && CUDA_ARCH_LIST="$(echo "$TORCH_CUDA_ARCH_LIST" | tr -d .)" pip install . --no-build-isolation)`
   with `TORCH_CUDA_ARCH_LIST` set for your GPU: one value without `+PTX` (e.g. 8.9 for an RTX 4090; [INSTALL.md](INSTALL.md) §1).
3. Edit `examples/env.sh` (GPU architecture, LAMMPS path), `source examples/env.sh`, then check:
   `bash examples/01_unit_tests.sh` (operators against e3nn; ends with ALL TESTS PASSED) and
   `bash examples/02_model_check.sh` (SevenNet-0 with LeChunk against the same model unchunked; ends with CHECK passed).
4. LAMMPS with `sevenn patch_lammps <lammps folder> --flashTP` ([INSTALL.md](INSTALL.md) §3).
5. `bash examples/03_deploy.sh` (three deployments of SevenNet-0 in `models/`), `bash examples/04_lammps_ladder.sh
   7net-0` (largest system for each), `python examples/05_compare.py runs/<folder> --check` (same thermo at equal size?).

## What to expect

Measured on ZrO2 (96-atom structures for training, tetragonal supercells for MD), float32, one run per value. FlashTP is
FlashTP 0.1.0 in SevenNet; LunaTP and cuEquivariance are the paths of the current SevenNet (main branch `f2b5f78`, not
yet on PyPI). Details and conditions: the [technical report](docs/LeChunk_0.1_technical_report.pdf).

### Training

One training step with energy, force and stress losses and an Adam update: largest batch that ran, in atoms, and µs per
atom at that batch. Batches double, then two bisections, so the true limit lies below the next step of the ladder.

| one RTX 4090 (24 GB) | FlashTP | LunaTP | cuEquivariance | LeChunk |
|---|---|---|---|---|
| SevenNet-0 | 9,216 (38.2) | 10,752 (32.8) | 9,216 (27.2) | **98,304 (41.4)** |
| SevenNet-l3i5 | 6,144 (81.2) | 6,144 (41.7) | 6,144 (48.0) | **49,152 (70.1)** |
| SevenNet-omni | 2,688 (270) | 2,688 (107) | 2,304 (158) | **21,504 (184)** |

| GPU (memory) | SevenNet-0, LeChunk | SevenNet-l3i5, LeChunk | SevenNet-omni, FlashTP -> LeChunk |
|---|---|---|---|
| TITAN V (12 GB) | 49,152 (101.7) | 24,576 (163.5) | 1,152 -> 9,216 (428) |
| RTX 2080 Ti (11 GB) | 43,008 (115.1) | 21,504 (182.2) | 1,152 -> 7,680 (461) |
| RTX 4080 SUPER (16 GB) | 61,440 (53.5) | 36,864 (92.9) | 1,536 -> 12,288 (242) |
| RTX 3090 (24 GB) | 98,304 (70.2) | 49,152 (115.5) | 2,688 -> 21,504 (296) |
| RTX 4090 (24 GB) | 98,304 (41.4) | 49,152 (70.1) | 2,688 -> 21,504 (184) |
| RTX PRO 5000 (48 GB) | 196,608 (42.7) | 98,304 (70.4) | 5,376 -> 43,008 (180) |
| A100 PCIe (80 GB) | 344,064 (53.2) | 196,608 (91.7) | 9,216 -> 73,728 (244) |

The SevenNet-0 and SevenNet-l3i5 columns ran a release candidate that cut chunks only between atoms; the release gave the
same batches, peak memory within 1 MiB and times within 0.1% on the TITAN V.

- **Cost.** The time per atom does not grow with the batch (SevenNet-0, RTX 4090: 40.4-41.4 µs from 6,144 to 98,304
  atoms). At equal size, a chunked step takes 1.4-2.0 times the time of the same kernels without chunking, and
  1.47-1.80 times the time per atom of LunaTP at the largest batch both ran.
- **One large structure.** Data-parallel training and gradient accumulation cannot split a structure. On a 12 GB
  TITAN V, the largest structure that trains grows from 2,592 to 32,928 atoms (SevenNet-0 and SevenNet-PM-S; measured
  with an earlier version of the training wrapper). For many small structures, gradient accumulation reaches the same
  global batch without LeChunk, at a lower cost per atom.
- **Exactness.** In float64 on the CPU, energies, forces, stress and parameter gradients of a SevenNet-0 step equal the
  unchunked model's within 8.4e-16 (outputs) and 7.6e-15 (gradients), relative, with chunks that split the edges of an
  atom, shuffled edges, and atoms and structures without edges.

### Molecular dynamics

- **Many GPUs.** SevenNet-0 on 2 to 64 A100 40 GB GPUs (`pair_style e3gnn/parallel`): LeChunk holds 263,424-324,000
  atoms per GPU, 6.5-9.8 times FlashTP and the multi-rank paths of the current SevenNet, up to 16,859,136 atoms on 64
  GPUs. Within one node, SevenNet's own path is faster per atom (5.6-8.1 against 14.2-15.3 GPU-µs per atom-step). Forces
  agree with FlashTP's within 2.7e-6 eV/Å.
- **One GPU.** LeChunk held 9.8-17.0 times the atoms of FlashTP for SevenNet models on GPUs with 12-96 GB (for example
  SevenNet-0 on an RTX 4090: 26,364 atoms with FlashTP, 357,492 with LeChunk; measured with pre-release versions of the
  same operator). On a GPU of compute capability 8.0 or newer, the fused LunaTP path of the current SevenNet, with
  tabulated radial networks, is faster (3.7-4.1 times on an A100, SevenNet-0) and holds as many atoms or more: use it
  for MD on one such GPU. On older GPUs, where it does not run, LeChunk held 6.5-12.2 times the MD atoms of FlashTP on a
  TITAN V.

## Credits and licences

- **FlashTP** (ARC_SNU, MIT licence, `flashtp/LICENSE`): the tensor-product kernels and their layout. This folder's
  FlashTP is a modified copy; the changes are listed in [CHANGES.md](CHANGES.md).
- **SevenNet** (MDIL-SNU, MIT licence, Copyright (c) 2024 Yutack Park, `LICENSE.SevenNet`) and **e3nn**: the models,
  deployment and training that LeChunk plugs into. `radial_chunk_patch.py` and `radial_chunk_train.py` adapt the
  forward of SevenNet's convolution.
- **LeChunk scripts and documentation** (`lechunk/`, `examples/`, the `.md` files here): MIT licence, `LICENSE`.
