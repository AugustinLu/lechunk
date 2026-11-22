"""`sevenn train` with every convolution chunked over edges (radial_chunk_train.py), for training on structures that
do not fit otherwise. Same arguments as `sevenn train`; nothing in SevenNet is modified: the model that `sevenn train`
builds is converted in place right after it is built, before a checkpoint (`continue:`) is loaded into it. The state
dict, the saved checkpoints and the config are those of an ordinary SevenNet model.
usage: python lechunk_train.py INPUT.yaml [sevenn train options: -flashTP, -w DIR, -s, ...]
       LECHUNK_EDGES=32768 sets the edges per chunk (default 32768); LECHUNK_EDGES=0 trains without chunking
       (same code path otherwise, for comparisons).
Serial or one process per GPU only; Python only (deploy for LAMMPS with deploy_chunked.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sevenn.scripts.train as _train  # noqa: E402
from sevenn.logger import Logger  # noqa: E402

import radial_chunk_train  # noqa: E402

import sevenn.model_build as _mb  # noqa: E402

CHUNK = int(os.environ.get('LECHUNK_EDGES') or 32768)   # unset or empty: the default
if CHUNK < 0:
    raise ValueError(f'lechunk: LECHUNK_EDGES must be >= 0, got {CHUNK}')
_build = _train.build_E3_equivariant_model
_calls = []


def _build_chunked(config, *a, **k):
    model = _build(config, *a, **k)
    _calls.append(1)
    if CHUNK > 0:
        n = radial_chunk_train.convert(model, CHUNK)
        if n == 0:
            raise RuntimeError('lechunk: LECHUNK_EDGES > 0 but no SevenNet convolution was found to chunk')
        Logger().writeline(f'lechunk: {n} convolutions chunked over edges, {CHUNK} edges per chunk')
    else:
        Logger().writeline('lechunk: LECHUNK_EDGES=0, convolutions not chunked')
    return model


_train.build_E3_equivariant_model = _build_chunked    # what sevenn train calls (train and train_v2)
_mb.build_E3_equivariant_model = _build_chunked       # and anything that looks it up in sevenn.model_build later

if __name__ == '__main__':
    from sevenn.main.sevenn import main
    sys.argv = ['sevenn', 'train', *sys.argv[1:]]
    try:
        main()
        code = 0
    except SystemExit as e:
        code = e.code
    asked_help = any(a in ('-h', '--help') for a in sys.argv[2:])
    if code in (0, None) and CHUNK > 0 and not _calls and not asked_help:
        sys.exit('lechunk: sevenn train did not build its model through build_E3_equivariant_model: the run was NOT '
                 'chunked (this SevenNet version takes another path; please report it)')
    sys.exit(code)
