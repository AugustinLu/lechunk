# LeChunk 0.0.6

Using chunks to reduce memory footprint in MLIPs. Preview, 23 Nov 2026 (0.0.1: 19 Nov).

LeChunk lets an equivariant SevenNet model run much larger systems on one GPU. It computes the radial network and the
tensor product of each convolution one chunk of edges at a time, and recomputes them chunk by chunk in the backward
pass (forces, stress) instead of keeping per-edge weights and activations for the whole system. It is built on
FlashTP, with per-layer generated CUDA kernels, and plugs into an unmodified SevenNet.

This is a **preview for testing** (version 0.0.6): not released publicly. Please check with the author before passing
it on.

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
| `VERSION` | 0.0.6 |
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

Tetragonal ZrO2, NPT, 20 MD steps per size, one run per size, one GPU. The ladder of sizes is coarse, so each ratio
has a bracket: the true one lies between it (the size that failed is counted on the other side). SevenNet-omni with
its `mpa` head; SevenNet-nano 4.5 Å is SevenNet 0.13's pretrained nano model. SevenNet-PM-S and SevenNet-PM-M are
SevenNet-Polar models; on the RTX PRO 6000 they ran with a field (Ez = 0.05 V/Å, 5 warm-up steps), elsewhere with none.

| GPU | model | stock: FlashTP's kernels from | largest system, stock | largest system, LeChunk | ratio (bracket) | LeChunk version |
|---|---|---|---|---|---|---|
| RTX 4090 (24 GB) | SevenNet-omni | this folder (with its two fixes) | 4,116 atoms | 69,984 atoms | 17.0× (11.4-20.0) | 0.0.5 |
| | SevenNet-0 | this folder (with its two fixes) | 26,364 | 357,492 | 13.6× (10.9-14.9) | 0.0.5 |
| | SevenNet-nano 4.5 Å | an untouched FlashTP 0.1.0 | 96,000 | 658,464 | 6.9× (5.9-7.4) | before 0.0.1 |
| | SevenNet-PM-S | an untouched FlashTP 0.1.0 | 15,972 | 187,500 | 11.7× (9.0-13.2) | before 0.0.1 |
| | SevenNet-PM-M | an untouched FlashTP 0.1.0 | 4,116 | 40,500 | 9.8× (6.6-11.9) | before 0.0.1 |
| RTX PRO 5000 Blackwell (48 GB) | SevenNet-omni | this folder (with its two fixes) | 8,748 | 146,004 | 16.7× (12.2-19.0) | 0.0.5 |
| | SevenNet-0 | this folder (with its two fixes) | 49,152 | 768,000 | 15.6× (13.0-16.8) | 0.0.5 |
| RTX PRO 6000 Blackwell Max-Q (96 GB) | SevenNet-omni | an untouched FlashTP 0.1.0 | 20,736 | 292,668 | 14.1× (11.1-15.6) | before 0.0.1 |
| | SevenNet-0 | LeChunk 0.0.3's FlashTP | 111,132 | 1,500,000 | 13.5× (11.7-14.3) | 0.0.3 |
| | SevenNet-nano 6.0 | LeChunk 0.0.3's FlashTP | 210,912 | 2,107,392 | 10.0× (8.9-10.5) | 0.0.3 |
| | SevenNet-PM-S, field | the study's FlashTP branch (`45db706`) | 69,984 | 827,052 | 11.8× (10.0-12.7) | before 0.0.1 |
| | SevenNet-PM-M, field | the study's FlashTP branch (`45db706`) | 15,972 | 165,888 | 10.4× (8.0-11.7) | before 0.0.1 |

Time per MD step in the same runs. Stock and LeChunk are compared at the largest size both ran (their ladders differ
above it). One run of 20 steps per size (on the RTX PRO 6000 with PM-S and PM-M, the mean of two alternated runs at the
compared size): take differences of a few percent as noise.

| GPU | model | compared at | stock: µs per atom-step (s per step) | LeChunk: µs per atom-step (s per step) | LeChunk at its largest: s per step (µs per atom-step) |
|---|---|---|---|---|---|
| RTX 4090 | SevenNet-omni | 2,592 atoms | 74.7 (0.19 s) | 43.1 (0.11 s) | 3.9 s at 69,984 atoms (56.0) |
| | SevenNet-0 | 20,736 | 13.9 (0.29 s) | 11.8 (0.24 s) | 5.0 s at 357,492 (14.1) |
| | SevenNet-nano 4.5 Å | 96,000 | 5.81 (0.56 s) | 6.30 (0.60 s) | 4.3 s at 658,464 (6.53) |
| | SevenNet-PM-S | 12,000 | 20.4 (0.25 s) | 18.4 (0.22 s) | 3.8 s at 187,500 (20.1) |
| | SevenNet-PM-M | 2,592 | 97.2 (0.25 s) | 54.4 (0.14 s) | 2.3 s at 40,500 (56.7) |
| RTX PRO 5000 | SevenNet-omni | 6,144 | 95.3 (0.59 s) | 41.2 (0.25 s) | 7.2 s at 146,004 (49.6) |
| | SevenNet-0 | 49,152 | 18.3 (0.90 s) | 11.8 (0.58 s) | 9.8 s at 768,000 (12.7) |
| RTX PRO 6000 | SevenNet-omni | 20,736 | 78.3 (1.62 s) | 40.0 (0.83 s) | 13.1 s at 292,668 (44.8) |
| | SevenNet-0 | 96,000 | 14.9 (1.43 s) | 11.5 (1.10 s) | 18.4 s at 1,500,000 (12.3) |
| | SevenNet-nano 6.0 | 210,912 | 10.8 (2.27 s) | 10.2 (2.15 s) | 21.7 s at 2,107,392 (10.3) |
| | SevenNet-PM-S, field | 49,152 | 23.2 (1.14 s) | 16.9 (0.83 s) | 16.3 s at 827,052 (19.7) |
| | SevenNet-PM-M, field | 15,972 | 102.2 (1.63 s) | 44.5 (0.71 s) | 7.8 s at 165,888 (47.3) |

- The gain over stock comes from the generated kernels. Recomputing in chunks costs 7-17% against the same kernels
  without chunking, at the same size and in the same runs (not measured for SevenNet-PM-M on the RTX PRO 6000, nor for
  SevenNet-nano 4.5 Å, whose LeChunk, older than 0.0.1, was 8% slower than stock).
- The cost per atom-step stays nearly flat up to the largest size, except where the card is almost full (RTX 4090,
  SevenNet-omni: 56.0 at 69,984 atoms, 48.1 at 49,152).
- 0.0.6 changes no kernel and no operator of 0.0.5. On the 96 GB card with SevenNet-omni, energies, temperatures,
  pressures and volumes agree between stock, the generated kernels and LeChunk at every size where all three ran
  (float32 rounding). Other models and GPUs: [VERSIONS.md](VERSIONS.md).

## Credits and licences

- **FlashTP** (ARC_SNU, MIT licence, `flashtp/LICENSE`): the tensor-product kernels and their layout. This folder's
  FlashTP is a modified copy; the changes are listed in [CHANGES.md](CHANGES.md).
- **SevenNet** (MDIL-SNU, MIT licence, Copyright (c) 2024 Yutack Park, `LICENSE.SevenNet`) and **e3nn**: the models,
  deployment and training that LeChunk plugs into. `radial_chunk_patch.py` and `radial_chunk_train.py` adapt the
  forward of SevenNet's convolution.
- **LeChunk scripts and documentation** (`lechunk/`, `examples/`, the `.md` files here): MIT licence, `LICENSE`.
