#!/bin/bash
# Start LAMMPS with the generated kernel libraries preloaded. Run it through MPI, e.g.
#   GEN_PRELOAD=$(python lechunk/deploy_chunked.py --preload MODEL.manifest.json MODEL) && export GEN_PRELOAD &&
#   mpirun -np 1 -x GEN_PRELOAD -x LMP -x LD_LIBRARY_PATH -x PATH examples/lmp_preload.sh -in in.lammps
# so that LD_PRELOAD is set inside the rank only (an MPI singleton's helper daemon fails with it). Empty GEN_PRELOAD:
# plain LAMMPS (stock deployments).
# The pair styles of upstream SevenNet 0.13.0 keep per-edge arrays on the stack (variable-length arrays): with the
# common 8 MB stack limit LAMMPS segfaults at the first step from a few thousand atoms. SevenNet-Polar a22a125 does not
# (its parallel style keeps one array of natoms + 1 integers on the stack). Lift the limit for LAMMPS.
ulimit -s unlimited 2>/dev/null || ulimit -s "$(ulimit -Hs)" 2>/dev/null
# LECHUNK_PRELOAD_EXTRA: libraries to load first, e.g. $CONDA_PREFIX/lib/libpython3.11.so (see INSTALL.md)
P=${LECHUNK_PRELOAD_EXTRA:+$LECHUNK_PRELOAD_EXTRA}${GEN_PRELOAD:+${LECHUNK_PRELOAD_EXTRA:+:}$GEN_PRELOAD}
[ -n "$P" ] && export LD_PRELOAD="$P${LD_PRELOAD:+:$LD_PRELOAD}"     # what was already preloaded comes after
exec "${LMP:?set LMP (examples/env.sh)}" "$@"
