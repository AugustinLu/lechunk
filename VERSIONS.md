# Tested setups and checks

## Software and GPUs

| GPU | PyTorch | CUDA toolkit | e3nn | SevenNet | LAMMPS |
|---|---|---|---|---|---|
| GH200 96 GB HBM3 (device name "NVIDIA GH200 120GB", sm_90), 1 to 256 GPUs | 2.5.1+cu124 | 12.4, gcc 11.4 | 0.6.0 | SevenNet-Polar public main `a22a125` (0.12.2.dev0) | stable 2 Aug 2023 update 3, `sevenn patch_lammps --flashTP` |
| A100-SXM4 40 GB (sm_80) | 2.5.1+cu121 | 12.0, gcc 12.2 | 0.6.0 | 0.12.2.dev0 | same |
| RTX PRO 6000 Blackwell Max-Q 96 GB (sm_120) | 2.11.0+cu128 | 12.8 (conda), gcc 13.3 | 0.6.0 | SevenNet-Polar `a22a125` | same |
| RTX PRO 5000 Blackwell 48 GB (sm_120) | 2.11.0+cu130 | 13.0 | – | 0.12.2.dev0 (a SevenNet fork) | SevenNet-Polar's LAMMPS sources, same patch |
| RTX 4090 24 GB (sm_89) | 2.5.1+cu121 | 12.4 | 0.6.0 | SevenNet-Polar `a22a125` | stable 2 Aug 2023 update 3, same patch |
| TITAN V 12 GB (sm_70) | 2.6.0+cu124 | – | 0.5.5 | SevenNet-Polar `a22a125` | same |
| RTX PRO 5000 Blackwell 48 GB, upstream SevenNet (0.0.5 and 0.0.6) | 2.11.0+cu128 | 12.8 (conda) | – | upstream 0.13.0 from PyPI | stable 2 Aug 2023 update 3, patched from 0.13.0 |

What ran with which code:

- **Earlier branch commits** (`4426af6` to `6188335`): every row above but the last, including all MD and multi-GPU results below.
  The later commits change only `codegen.py` (the one-chunk fallback and its cap, then the audit fixes of this
  package) and its tests.
- **`e07067e`** (the head before this package's audit fixes): on the RTX PRO 6000, the SevenNet-omni size ladder
  (deploy and LAMMPS, through the study's own job script; its stock arm was an untouched FlashTP 0.1.0 install,
  whereas `examples/` uses this folder's FlashTP, which adds the stream fix to FlashTP's kernels). On the TITAN V,
  `test_codegen.py` and Python force calls with the fallback on and off. The operator tests on the RTX PRO 6000 ran
  at `45db706`.
- **0.0.7** (25 Nov; FlashTP head `92fc9ae`, as 0.0.6) changes the training script `lechunk/radial_chunk_train.py`,
  its tests (`radial_chunk_train_tests.py`, test 7) and the docs. Each chunk now works on its own atoms (its block of
  destination atoms and the sources its edges read) instead of node arrays of the whole batch; edges are sorted by
  destination first if they are not. Chunks hold at most `chunk` edges, as in 0.0.6 (an atom whose edges straddle two
  chunks gets the sum of both). The three passes (forward, first backward, double backward) and the conversion checks
  are those of 0.0.6. An audit (four independent runs) found no critical or high issue; its findings were applied
  (CHANGES.md). Checked after those fixes:
  - `radial_chunk_train_tests.py` on the CPU in two environments (e3nn 0.5.5, SevenNet 0.13.0, PyTorch 2.6.0; e3nn
    0.6.0, SevenNet 0.12.2.dev0, PyTorch 2.5.1): test 7, float64, a batch of five structures with atoms without edges
    at the start, inside a middle structure and at the end and a one-atom structure without edges, chunks of 1, 7, 40,
    100 edges, all edges and more, and shuffled edges: outputs and parameter gradients within 8e-16 and 8e-15 of the
    largest value. Test 7 fails (errors of order 1) if the output rows of a split atom are assigned instead of added;
  - `radial_chunk_train_check.py --double` (one structure with chunks of 500 and of 33 edges; a batch of three): passed
    in both environments (forces within 3e-15, gradients 5e-15 relative);
  - on a TITAN V (float32), with stock FlashTP's kernels (`FLASHTP_BACKEND=flashtp`) and with the generated ones:
    `radial_chunk_train_check.py` on 768 atoms (chunks of 4,096 edges), on a batch of six (2,000) and with chunks of 33
    edges, passed; the batch of test 7 (its middle structure 48 atoms) with chunks of 7, 40, 333 and all edges and with
    shuffled edges, against the unchunked model: energies within 1.4e-7 relative, forces 4.3e-6 eV/Å, parameter
    gradients 4.0e-6 relative; the training-batch ladders of SevenNet-0 and SevenNet-l3i5 (README).
  The training-batch ladders (README) ran on eight GPUs (TITAN V, RTX 2080 Ti, RTX 3090, RTX 4080 SUPER, two RTX 4090,
  RTX PRO 5000, A100 80 GB PCIe) with the 0.0.7 candidate that cut chunks between destinations, in each machine's
  0.0.5 benchmark build (FlashTP kernels identical to 0.0.6 and 0.0.7; on the RTX 4090: PyTorch 2.6.0+cu124, e3nn
  0.5.5), not in the environments of the table above. Up to 768 atoms (one or two chunks) peak memory is 0.5-2.4% above
  0.0.6's. 0.0.7 has not run the examples or LAMMPS (unchanged since 0.0.6), on Grace Hopper, or in distributed
  training.
- **0.0.6** (23 Nov; FlashTP head `92fc9ae`) applies the fixes of the audit of 0.0.5 (CHANGES.md). The kernels and the
  operators are those of 0.0.5 (`codegen.py` is byte-identical), so the capacities and speeds of 0.0.5 stand.
  The zip was tested as sent on an RTX PRO 5000 (PyTorch 2.11.0+cu128, e3nn 0.6.0, Open MPI; 62 test steps,
  none failed) and on two RTX 2080 Ti (PyTorch 2.8.0+cu129, e3nn 0.5.7, Open MPI):
  - `01`: 311 checks, 0 failures, on both; the two-GPU device test ran on the 2080 Ti. `02`: SevenNet-0, SevenNet-l3i5,
    SevenNet-MF-0 (PBE), SevenNet-omni (mpa), and a sheared cell with four species (`--cell`). The training checks in
    float64 and float32, with and without a modal, and with e3nn 0.5.7;
  - `03`-`05` with SevenNet-0 and SevenNet-omni, also in a folder with spaces; `env.sh` in bash and zsh; each finding of
    the audit of 0.0.5 that could be reproduced is now refused or handled; TERM to the ladder leaves no process;
    capacity of SevenNet-0 as with 0.0.5 (768,000 atoms on the RTX PRO 5000);
  - upstream SevenNet 0.13.0 from PyPI, with LAMMPS patched from it: `02` (also multi-modal), `03`-`05` at four sizes,
    the training tests and check, and the parallel LAMMPS example on one rank;
  - two GPUs: the parallel LAMMPS example of USAGE.md as written, and distributed training from graphs built first
    (SevenNet-0, 48 structures of 96 atoms, two epochs): with the generated kernels, FlashTP's kernels and e3nn, the
    final parameters of chunked and unchunked training agree within 1.2e-6 relative (two identical chunked runs:
    6.5e-7).
  0.0.6 has not run on an A100, a TITAN V or a Grace Hopper, or with an MPI other than Open MPI.
- **0.0.5** (22 Nov; FlashTP head `e221696`) fixes the open items of the audits of 20 Nov and the 0.0.4 ladder's memory
  sampler (CHANGES.md). The zip was tested on one TITAN V (PyTorch 2.6.0+cu124, CUDA 12.6, SevenNet-Polar `a22a125`,
  FlashTP built from `flashtp/` with pip):
  - `01`: 311 checks, 0 failures (13 of them fail on 0.0.4), plus the stream tests with both backends (the
    two-GPU device test skipped: one GPU); `02` with
    SevenNet-0 and SevenNet-l3i5: passed; the training checks: passed (float64 CPU and float32 GPU);
  - `03`-`05`: SevenNet-0, and two modals of SevenNet-MF-0 side by side; `05_compare.py --check` passed at the four
    sizes all three deployments ran; LeChunk also ran through `pair_style e3gnn/parallel` with one rank;
  - against 0.0.4 (SevenNet-0, LAMMPS, three alternated runs each): 1.09-1.12x faster from 2,592 to 20,736 atoms (no
    difference outside the scatter at 768), the same memory within 4 MiB, and the same capacity: **146,004 atoms**
    (165,888 out of memory) against 12,000 for stock and the generated kernels (15,972 out of memory), 12.2x;
  - the ladder's choice of GPU and its memory sampler, on two RTX 2080 Ti with a stand-in for LAMMPS.
  The same code was then benchmarked against 0.0.4 on eight more machines (22 Nov; LAMMPS and FlashTP built there,
  SevenNet-Polar `a22a125`; 311 checks and 0 failures on each). SevenNet-0, one GPU, largest system that ran:

  | GPU | stock | LeChunk 0.0.4 and 0.0.5 | ratio |
  |---|---|---|---|
  | RTX 2080 Ti 11 GB | 12,000 | 127,776 | 10.6x |
  | RTX 3090 24 GB | 26,364 | 357,492 | 13.6x |
  | RTX 4080 SUPER 16 GB | 15,972 | 236,196 | 14.8x |
  | RTX 4090 24 GB (three machines) | 26,364 | 357,492 | 13.6x |
  | RTX PRO 5000 Blackwell 48 GB | 49,152 | 768,000 | 15.6x |
  | A100 PCIe 80 GB | 96,000 | 1,245,876 | 13.0x |

  - 0.0.5 against 0.0.4, from 6,144 atoms (three alternated runs each): 1.09-1.18x faster with SevenNet-0, 1.07-1.10x
    with SevenNet-l3i5 (1.05x on the A100), 1.04-1.06x with SevenNet-omni (two GPUs: RTX 4090, RTX PRO 5000). The power-capped A100 needed
    longer runs (five of 100 steps each): 1.09x with SevenNet-0. At 768 atoms the difference is within the scatter.
  - SevenNet-omni capacity as with 0.0.4: 69,984 atoms on the RTX 4090 (17.0x, bracket 11.4-20.0), 146,004 on the RTX
    PRO 5000 (16.7x, bracket 12.2-19.0), against FlashTP's kernels of this folder (with its two fixes).
  - Several GPUs (`pair_style e3gnn/parallel`, SevenNet-0): forces within 4.1e-5 eV/A of serial stock, as for stock's
    own parallel deployment; 0.0.4 and 0.0.5 within 2e-6 of each other. Total capacity, stock to LeChunk: 20,736 to
    127,776 atoms (two RTX 2080 Ti, 6.2x), 49,152 to 393,216 (two RTX 4090, 8.0x), 69,984 to 559,872 (three RTX 4090,
    8.0x). The parallel pair style needs much more memory per atom, so with LeChunk two GPUs hold only 1.0-1.1x the
    atoms of one.
  0.0.5 has not run on Grace Hopper, or on more than three GPUs. The speeds in the list below come from earlier
  versions; README's rows marked 0.0.5 were timed with 0.0.5 (22 Nov).
- **0.0.4** (20 Nov) changes only `examples/04_lammps_ladder.sh`: without `GPU=`, it keeps the GPU the scheduler
  assigned (`CUDA_VISIBLE_DEVICES`) instead of forcing GPU 0. Tested with stand-in tools
  only, which hid a bug: its memory sampler always reads GPU 0 (fixed in 0.0.5, CHANGES.md).
- **0.0.3** (20 Nov) changes only `examples/04_lammps_ladder.sh` (it now works with Intel MPI and MPICH as well as
  Open MPI) and INSTALL.md. It ran on the RTX PRO 6000 (96 GB) with Intel MPI, PyTorch 2.11.0+cu130, CUDA 13.1, in a
  fresh environment (20 steps per size, one run per size, zero field): SevenNet-nano 6.0 ran 210,912 atoms with stock
  FlashTP and the generated kernels and **2,107,392** with LeChunk (10.0x; 10.2 against 10.8 µs/atom-step for stock at
  210,912 atoms, 14.7 against 96.9 GB); SevenNet-0 ran 111,132 with stock and the generated kernels and
  1,500,000 with LeChunk (13.5x; out of memory at 1,591,812; 11.5 against 14.9 µs/atom-step for stock at 96,000 atoms).
- **0.0.2** (20 Nov) changes only `examples/` and the docs (CHANGES.md); the FlashTP head and `lechunk/` are those of
  0.0.1, tested below. 0.0.1 was also installed from scratch by hand on two lab machines: a TITAN V (12 GB; PyTorch
  2.6.0+cu124, CUDA 12.6), where SevenNet-0 ran 12,000 atoms with stock FlashTP and at least 127,776 with LeChunk (20
  steps, one run per size); and an RTX PRO 5000, where the LAMMPS patched from upstream SevenNet 0.13.0 (the
  environment's; not SevenNet-Polar `a22a125`, as 0.0.2-0.0.5 wrongly said) crashed from 2,592 atoms until the stack
  limit was lifted (the fix of 0.0.2).
- **0.0.1** (FlashTP head `8482629`): the FlashTP head and the `lechunk/` scripts include fixes made after the
  audits of the package (two rounds, CHANGES.md). The zip was tested as sent on one RTX PRO 5000 Blackwell (torch 2.11+cu130,
  SevenNet 0.12.2.dev0, CUDA 13.0; FlashTP built from `flashtp/` with pip, `examples/01`-`05` run as written):
  - `01`: all tests passed (`test_codegen.py` 0 failures, including the new guards; `test_streams.py` 0 failed with
    FlashTP's kernels and with the generated ones);
  - `02` (SevenNet-0, chunk 4,096 edges): 11 comparisons within tolerance, forces within 2.6e-6 eV/Å, radial-weight
    gradients within 3.6e-7 relative, peak memory of a model call 644 MB against 5,850 MB unchunked at 6,144 atoms;
  - `03`: the three deployments of `7net-0` (by pretrained name);
  - `04`-`05` (up to 20,736 atoms, as far as the test went): the same step-0 energies in all three (to the printed digits), pressures within
    0.02 bar, and LeChunk at 6,187 MiB against 18,277 (generated kernels) and 19,417 (stock) at 20,736 atoms.
  The CPU tests of the training path pass as well.

**Not tested yet**: upstream SevenNet other than 0.13.0, and 0.13.0 with models other than SevenNet-0 or on several
GPUs; MIG instances; MPI other than Open MPI and Intel MPI; other LAMMPS versions; materials other than ZrO2 cells
(and one sheared cell with Zr, Hf, Y and O); AMD GPUs. These are good first things to try.

## What was checked

- **Operators** (`flashtp/tests/test_codegen.py`, `test_streams.py`): 0 failures on the RTX PRO 6000 (220 checks at
  `45db706`) and on the TITAN V with the fallback tests (`0077682`, `e07067e`); comparisons with float64 e3nn within
  5.4e-7 there, and within 1.1e-6 on an A100 80GB (0.0.5 benchmark).
- **Models** (`lechunk/radial_chunk_check.py`): LeChunk against the same model without chunking, forces within
  7.6e-6 eV/Å (SevenNet-PM-S, 96 and 768 atoms), radial-weight gradients within 5.1e-7 relative; in a Python force
  call on the TITAN V, within 9.6e-6 eV/Å (PM-S) and 2.6e-6 eV/Å (SevenNet-0), with the fallback on and off.
- **Training** (`lechunk/radial_chunk_train_check.py`): parameter gradients of an energy + force + stress loss within
  4.1e-15 relative of the unchunked model for one structure and 7.5e-15 for a batch of three (SevenNet-0, float64,
  CPU), within 6.6e-7 in float32 on a TITAN V.
- **MD**: stock FlashTP and LeChunk agree in box, density, temperature, pressure and NVE drift within 1.4 combined
  standard errors (largest 1.32, NVE mean temperature; 3 seeds each, SevenNet-PM-S, ZrO2, A100); same thermo at equal size in the capacity runs.
- **Several GPUs** (`pair_style e3gnn/parallel`): LeChunk on up to 256 GH200; weak-scaling efficiency from 8 to 256
  GPUs 88.0% (stock FlashTP: 91.9%). The largest run there (168.6 million atoms) also used an optional pair-style
  patch (the edge embedding computed once) that is not part of this preview.

## Largest system on one GPU, SevenNet-omni (`mpa`), ZrO2

As first measured, before 0.0.1 and against an untouched FlashTP 0.1.0; 0.0.5 repeated the first two rows against this
folder's FlashTP with the same capacities. Brackets of the ratios: 11.4-20.0, 12.2-19.0, 11.1-15.6. The speeds are
those of the earlier versions.

| GPU | stock FlashTP 0.1.0 | generated kernels | LeChunk | µs per atom-step, stock / LeChunk (at size) |
|---|---|---|---|---|
| RTX 4090 24 GB | 4,116 | – | 69,984 | – |
| RTX PRO 5000 48 GB | 8,748 | 8,748 | 146,004 | 85.8 / 42.9 (6,144) |
| RTX PRO 6000 Max-Q 96 GB | 20,736 | 20,736 | 292,668 | 78.3 / 40.0 (20,736) |

"Largest" is the largest size that ran in a ladder of n × n × n supercells of the 12-atom cell (n = 4, 6, 8, ...); the
next size ran out of memory. One run per size, 20 steps: speeds are indicative.
