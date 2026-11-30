# Tested setups and checks

What LeChunk 0.1.0 was tested with, and what was checked. Results (batch sizes, system sizes, speeds) are in the
[README](README.md) and the [technical report](docs/LeChunk_0.1_technical_report.pdf).

## Software and GPUs

| GPU | PyTorch | CUDA toolkit | e3nn | SevenNet | LAMMPS |
|---|---|---|---|---|---|
| GH200 96 GB (sm_90), 1 to 256 GPUs | 2.5.1+cu124 | 12.4, gcc 11.4 | 0.6.0 | SevenNet-Polar (0.12.2.dev0) | stable 2 Aug 2023 update 3, `sevenn patch_lammps --flashTP` |
| A100-SXM4 40 GB (sm_80), 1 to 64 GPUs | 2.5.1+cu121 | 12.0, gcc 12.2 | 0.6.0 | SevenNet-Polar (0.12.2.dev0) | same |
| RTX PRO 6000 Blackwell Max-Q 96 GB (sm_120) | 2.11.0+cu128 | 12.8, gcc 13.3 | 0.6.0 | SevenNet-Polar | same |
| RTX PRO 5000 Blackwell 48 GB (sm_120) | 2.11.0+cu130 | 13.0 | – | 0.12.2.dev0 | same |
| RTX PRO 5000 Blackwell 48 GB (sm_120) | 2.11.0+cu128 | 12.8 | 0.6.0 | upstream 0.13.0 from PyPI | stable 2 Aug 2023 update 3, patched from 0.13.0 |
| RTX 4090 24 GB (sm_89) | 2.5.1+cu121; 2.6.0+cu124 for training | 12.4 | 0.6.0; 0.5.5 | SevenNet-Polar | stable 2 Aug 2023 update 3 |
| TITAN V 12 GB (sm_70) | 2.6.0+cu124 | 12.6 | 0.5.5 | SevenNet-Polar | same |
| RTX 2080 Ti 11 GB (sm_75), one and two GPUs | 2.8.0+cu129 | – | 0.5.7 | – | – |

The training-batch ladders also ran on an RTX 3090, an RTX 4080 SUPER and an A100 80 GB PCIe. MPI: Open MPI, and Intel
MPI for the LAMMPS ladder of `examples/`.

## What was checked

The code of 0.1.0 was finished in two steps: first the inference operator, the generated kernels, the deploy scripts
and the examples, then the training wrapper (`lechunk/radial_chunk_train.py`). Each check below says which part it
covers.

**Training wrapper, as released**

- `radial_chunk_train_tests.py` on the CPU in two environments (e3nn 0.5.5, SevenNet 0.13.0, PyTorch 2.6.0; e3nn
  0.6.0, SevenNet 0.12.2.dev0, PyTorch 2.5.1): in float64, a batch of five structures with atoms without edges at the
  start, inside a middle structure and at the end and a one-atom structure without edges, chunks of 1, 7, 40, 100
  edges, all edges and more, and shuffled edges: outputs and parameter gradients within 8e-16 and 8e-15 of the largest
  value. The test fails (errors of order 1) if the output rows of an atom split across two chunks are assigned instead
  of added.
- `radial_chunk_train_check.py --double` (one structure with chunks of 500 and of 33 edges; a batch of three): passed in
  both environments (forces within 3e-15, gradients within 5e-15, relative).
- TITAN V, float32, with FlashTP's own kernels (`FLASHTP_BACKEND=flashtp`) and with the generated ones:
  `radial_chunk_train_check.py` on 768 atoms (chunks of 4,096 edges), on a batch of six (chunks of 2,000) and with
  chunks of 33 edges, passed; the batch above with chunks of 7, 40, 333 and all edges and with shuffled edges: energies
  within 1.4e-7 relative, forces within 4.3e-6 eV/Å and parameter gradients within 4.0e-6 relative of the unchunked
  model.
- SevenNet-omni: one training step on 96 atoms with chunks of 4,096 edges, against the unchunked model, on each of the
  eight GPUs of the README (forces within 5e-5 eV/Å, gradients within 1e-5).
- The training-batch ladders of the README. The SevenNet-0 and SevenNet-l3i5 ladders ran a release candidate that cut
  chunks only between atoms; on the TITAN V, the release gave the same largest batches, the same peak memory within
  1 MiB and the same times within 0.1%. Up to 768 atoms (one or two chunks), the peak memory is 0.5-2.4% above that of
  the previous training wrapper; from 3,072 atoms it is lower.
- Distributed training (`sevenn train -d`, two RTX 2080 Ti, graphs built first, SevenNet-0, 48 structures of 96 atoms,
  two epochs) was tested with the previous training wrapper: with the generated kernels, FlashTP's kernels and e3nn, the
  final parameters of chunked and unchunked training agree within 1.2e-6 relative.

**Inference operator, kernels, deploy scripts and examples**

- `examples/01_unit_tests.sh`: 311 checks, 0 failures, on an RTX PRO 5000, on two RTX 2080 Ti (with the two-GPU device
  test), on a TITAN V and on eight other machines (RTX 2080 Ti to A100 80 GB). The operator agrees with float64 e3nn within
  1.1e-6 (relative).
- `examples/02_model_check.sh`: SevenNet-0, SevenNet-l3i5, SevenNet-MF-0 (PBE), SevenNet-omni (`mpa`) and a sheared cell
  with four species (Zr, Hf, Y, O; `--cell`): passed. LeChunk against the unchunked model: forces within 7.6e-6 eV/Å
  (SevenNet-PM-S, 96 and 768 atoms), radial-weight gradients within 5.1e-7 relative.
- `examples/03`-`05` with SevenNet-0, SevenNet-omni and two modals of SevenNet-MF-0, also in a folder with spaces;
  `env.sh` in bash and zsh; `05_compare.py --check` passed at every size all three deployments ran.
- Upstream SevenNet 0.13.0 from PyPI, with LAMMPS patched from it: `02` (also multi-modal), `03`-`05` at four sizes,
  the training tests and check, and the parallel LAMMPS example on one rank.
- LAMMPS on several GPUs (`pair_style e3gnn/parallel`): the parallel example of USAGE.md on two GPUs; SevenNet-0 on 1 to
  64 A100 40 GB with the code of the release, forces within 2.7e-6 eV/Å of FlashTP's in the same pair style on the same
  ranks.
- MD statistics (same operator, before the release): FlashTP and LeChunk agree in box, density, temperature, pressure
  and NVE drift within 1.4 combined standard errors (three seeds each, SevenNet-PM-S, ZrO2 under a field, A100).

**Not tested yet**: upstream SevenNet other than 0.13.0, and 0.13.0 with models other than SevenNet-0 or on several
GPUs; MIG instances; MPI other than Open MPI and Intel MPI; other LAMMPS versions; materials other than ZrO2 cells
(and one sheared cell with Zr, Hf, Y and O); AMD GPUs. These are good first things to try.
