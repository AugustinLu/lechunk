# lechunk: the SevenNet-side scripts

Plain scripts, run with `python lechunk/<script>.py` (each one puts its own folder on `sys.path`). They are the study's scripts as of this package, byte for byte; the results in VERSIONS.md were obtained with earlier versions of them, before the fixes listed in CHANGES.md. Each script's docstring explains its arguments.

| file | what | sha256 (first 16) |
|---|---|---|
| `radial_chunk_patch.py` | SevenNet convolution -> chunked operators (inference) | 9d17da1a026a819a |
| `deploy_chunked.py` | deploy for LAMMPS (stock-compatible files) + manifest | 83849102998488cb |
| `deploy_modal.py` | the same for multi-modal checkpoints (e.g. omni) | cde07985dd3f1a6f |
| `radial_chunk_train.py` | chunked convolutions for training (double backward) | d668bdd9d4dcde43 |
| `lechunk_train.py` | sevenn train with chunking | 7df75fe321bb0988 |
| `radial_chunk_check.py` | check: chunked vs unchunked model (GPU) | bb820d86e4082286 |
| `radial_chunk_train_check.py` | check: training gradients chunked vs unchunked | a5d26875cfccd2e7 |
| `radial_chunk_train_tests.py` | tests: guards of the training path (CPU) | 9866978ef6ea244b |

Needed: SevenNet (`sevenn`), e3nn, ASE (checks), and this folder's FlashTP with `FLASHTP_BACKEND=codegen` (set by `deploy_chunked.py` itself). `radial_chunk_check.py` reads `../payload/tZrO2_12atom.extxyz`.
