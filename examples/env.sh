# Settings for the examples (bash). Edit the first block, then, from the package folder: source examples/env.sh
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}            # your GPU (7.0, 8.0, 8.9, 9.0, 12.0, ...)
# generated kernel libraries: keep the folder (LAMMPS loads them from there); one per environment and GPU type
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$HOME/.cache/lechunk_ext/$(basename "${CONDA_PREFIX:-env}")_sm$(echo "$TORCH_CUDA_ARCH_LIST" | tr -d '.' | tr ';, ' '___')}
export LMP=${LMP:-$HOME/lammps/build/lmp}                           # LAMMPS built in INSTALL.md §3
# conda CUDA toolkit only (INSTALL.md §1):
# export CUDA_HOME=$CONDA_PREFIX CPATH=$CONDA_PREFIX/targets/x86_64-linux/include
# export LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib

export LECHUNK_HOME=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export LECHUNK_PRELOAD_EXTRA=${LECHUNK_PRELOAD_EXTRA:-}            # extra library to preload in LAMMPS (INSTALL.md)
# PyTorch's libraries, for LAMMPS
export LD_LIBRARY_PATH=$(python -c 'import torch, os; print(os.path.dirname(torch.__file__))')/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# FlashTP's folder too (flashtp_large_core...so), once it is installed
_lc_ftp=$(python -c 'import flashTP_e3nn, os; print(os.path.dirname(flashTP_e3nn.__file__))' 2>/dev/null | tail -1)
[ -n "$_lc_ftp" ] && export LD_LIBRARY_PATH=$_lc_ftp:$LD_LIBRARY_PATH
unset _lc_ftp
