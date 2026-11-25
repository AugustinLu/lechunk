# lechunk: the SevenNet-side scripts

Plain scripts, run with `python lechunk/<script>.py` (each one puts its own folder on `sys.path`). They are the study's scripts as of this package, byte for byte; some results in VERSIONS.md were obtained with earlier versions of them (each bullet there names its version). Each script's docstring explains its arguments.

| file | what | sha256 (first 16) |
|---|---|---|
| `radial_chunk_patch.py` | SevenNet convolution -> chunked operators (inference) | 1a124c3c9443d0aa |
| `deploy_chunked.py` | deploy for LAMMPS (stock-compatible files) + manifest | 86acbc034c35b53c |
| `deploy_modal.py` | the same for multi-modal checkpoints (e.g. omni) | cde07985dd3f1a6f |
| `radial_chunk_train.py` | chunked convolutions for training (double backward) | 339da69624112808 |
| `lechunk_train.py` | sevenn train with chunking | 7df75fe321bb0988 |
| `radial_chunk_check.py` | check: chunked vs unchunked model (GPU) | 367a860141e18646 |
| `radial_chunk_train_check.py` | check: training gradients chunked vs unchunked | ca0658f0b26fff86 |
| `radial_chunk_train_tests.py` | tests: guards of the training path (CPU) | 794674f6122ec679 |

Needed: SevenNet (`sevenn`), e3nn, ASE (checks), and this folder's FlashTP with `FLASHTP_BACKEND=codegen` (set by `deploy_chunked.py` itself). `radial_chunk_check.py` reads `../payload/tZrO2_12atom.extxyz`.
