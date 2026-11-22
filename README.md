# LeChunk 0.0.5

Using chunks to reduce memory footprint in MLIPs. Preview, 22 Nov 2026 (0.0.1: 19 Nov).

LeChunk lets an equivariant SevenNet model run much larger systems on one GPU. It computes the radial network and the
tensor product of each convolution one chunk of edges at a time, and recomputes them chunk by chunk in the backward
pass (forces, stress) instead of keeping per-edge weights and activations for the whole system. It is built on
FlashTP, with per-layer generated CUDA kernels, and plugs into an unmodified SevenNet.

This is a **preview for testing** (version 0.0.5): not released publicly. Please check with the author before passing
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
| `flashtp/` | FlashTP: upstream main `d52e414` plus 16 commits (branch head `e221696`). Install it with pip |
| `flashtp_patches/` | the same 16 commits as patch files (`git am`-able on upstream `d52e414`) |
| `lechunk/` | the SevenNet-side scripts: convert, deploy, train, and checks |
| `payload/` | the 12-atom tetragonal ZrO2 cell used by the checks |
| `examples/` | step-by-step scripts: tests, a model-level check, deployments, a LAMMPS size ladder, a result comparison |
| `LICENSE` | MIT licence of the LeChunk scripts (FlashTP keeps its own, `flashtp/LICENSE`) |
| `VERSION` | 0.0.5 |
| `MANIFEST.txt` | sha256 of every file, and the commits they come from |

## Quick start (one NVIDIA GPU)

The steps in short; [INSTALL.md](INSTALL.md) has every command, in order, from this folder.

1. An environment with PyTorch (CUDA), e3nn, ASE, ninja, SevenNet, and a CUDA toolkit (`nvcc`) matching PyTorch's
   CUDA ([INSTALL.md](INSTALL.md) §1).
2. This FlashTP, built for your GPU ([INSTALL.md](INSTALL.md) §2):
   `(cd flashtp && pip install -r requirements.txt && CUDA_ARCH_LIST=89 pip install . --no-build-isolation)`
3. Edit `examples/env.sh` (GPU architecture, LAMMPS path), `source examples/env.sh`, then check:
   `bash examples/01_unit_tests.sh` (operators against e3nn; ends with ALL TESTS PASSED) and
   `bash examples/02_model_check.sh` (SevenNet-0 with LeChunk against the same model unchunked; ends with CHECK passed).
4. LAMMPS with `sevenn patch_lammps <lammps folder> --flashTP` ([INSTALL.md](INSTALL.md) §3).
5. `bash examples/03_deploy.sh` (three deployments of SevenNet-0 in `models/`), `bash examples/04_lammps_ladder.sh
   7net-0` (largest system for each), `python examples/05_compare.py runs/<folder> --check` (same thermo at equal size?).

## What to expect

Measured with SevenNet-omni (`mpa` head), tetragonal ZrO2, NPT, 20 MD steps per size, one run per size:

| GPU | largest system, stock FlashTP 0.1.0 | largest system, LeChunk | ratio |
|---|---|---|---|
| RTX 4090 (24 GB) | 4,116 atoms | 69,984 atoms | 17.0× |
| RTX PRO 5000 Blackwell (48 GB) | 8,748 | 146,004 | 16.7× |
| RTX PRO 6000 Blackwell Max-Q (96 GB) | 20,736 | 292,668 | 14.1× |

On the 96 GB card at 20,736 atoms LeChunk took 40.0 µs per atom and step, against 78.3 for stock FlashTP and 35.7 for
the generated kernels without chunking. Energies, temperatures, pressures and volumes agree between the three at
every size where all three ran (float32 rounding). Other models and GPUs: [VERSIONS.md](VERSIONS.md).

## Credits and licences

- **FlashTP** (ARC_SNU, MIT licence, `flashtp/LICENSE`): the tensor-product kernels and their layout. This folder's
  FlashTP is a modified copy; the changes are listed in [CHANGES.md](CHANGES.md).
- **SevenNet** (MDIL-SNU, MIT licence) and **e3nn**: the models, deployment and training that LeChunk plugs into.
- **LeChunk scripts and documentation** (`lechunk/`, `examples/`, the `.md` files here): MIT licence, `LICENSE`.
