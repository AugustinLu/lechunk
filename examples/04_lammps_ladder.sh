#!/bin/bash
# Largest ZrO2 system each deployment of examples/03_deploy.sh runs in LAMMPS on one GPU: tetragonal ZrO2, 12-atom
# cell x n^3, NPT 300 K / 1 bar, 10 warm-up + 20 timed steps (examples/md/in.h2h), n = 4, 6, 8, ... until a run runs
# out of GPU memory, then the size between the last success and that one. Peak memory of that GPU from nvidia-smi
# every 0.5 s. Any other failure (missing model, preload check, LAMMPS error, incomplete log) stops the script with
# exit status 1: it is not a capacity limit.
# usage: [GPU=i] [NMAX=60] bash examples/04_lammps_ladder.sh NAME [ARMS]   (GPU unset: the GPU Slurm assigned, else GPU 0)
#        e.g. 7net-0 "stock gen lechunk"
# NAME as printed by 03_deploy.sh; run from the folder that holds models/. Check that no other job uses the GPU.
# Writes runs/<NAME>_<date>/: one LAMMPS log per run, summary.tsv, and arms.txt (what 05_compare.py --check expects).
# Works with Open MPI, Intel MPI and MPICH. LAMMPS gets only relative paths without spaces (links in <run>/.lmp/), so
# the package and this folder may have spaces in their paths.
set -u
: "${LECHUNK_HOME:?source examples/env.sh first}" "${LMP:?set LMP in examples/env.sh}"
N=${1:?usage: 04_lammps_ladder.sh NAME [ARMS]}; ARMS=${2:-stock gen lechunk}; NMAX=${NMAX:-60}
case "$N" in *[!A-Za-z0-9._+-]*) echo "ERROR: NAME '$N': letters, digits, . _ + - only (deploy again with LECHUNK_NAME=<name> examples/03_deploy.sh)" >&2; exit 1;; esac
case "$NMAX" in ''|*[!0-9]*) echo "ERROR: NMAX must be a whole number, got '$NMAX'" >&2; exit 1;; esac
[ "$NMAX" -ge 4 ] || { echo "ERROR: NMAX=$NMAX is below the first size of the ladder, n = 4: give NMAX >= 4" >&2; exit 1; }
H=$(cd "$LECHUNK_HOME" && pwd) || exit 1
REL=runs/${N}_$(date +%Y%m%d_%H%M%S); OUT=$PWD/$REL; LINKS=$REL/.lmp
mkdir -p "$LINKS" || exit 1
ln -sfn "$H/examples" "$LINKS/h2h"
echo "$ARMS" > "$OUT/arms.txt"
SMI_PID= RUN_PID=
stop() {   # however the script ends: stop LAMMPS and the memory sampler
  if [ -n "$RUN_PID" ]; then kill "$RUN_PID" 2> /dev/null; fi
  if [ -n "$SMI_PID" ]; then kill "$SMI_PID" 2> /dev/null; fi
}
trap stop EXIT; trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
# which GPU: GPU=i if given; otherwise keep CUDA_VISIBLE_DEVICES (set by Slurm for its allocation); otherwise GPU 0.
# nvidia-smi samples the same card (index 0 if the scheduler hides the others from nvidia-smi).
if [ -n "${GPU:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPU
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then export CUDA_VISIBLE_DEVICES=0; fi
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}       # nvidia-smi's order
# the card CUDA will use, by UUID (an index alone can name another card under a scheduler's device isolation)
UUID=$(python -c 'import torch; u = str(torch.cuda.get_device_properties(0).uuid); print(u if u.startswith(("GPU-", "MIG-")) else "GPU-" + u)' 2>/dev/null | tail -1)
case "$CUDA_VISIBLE_DEVICES" in MIG-*) UUID=${CUDA_VISIBLE_DEVICES%%,*};; esac   # a MIG instance named by its UUID
if [ -n "$UUID" ]; then SMI_GPU=$UUID
else SMI_GPU=${CUDA_VISIBLE_DEVICES%%,*}; echo "warning: PyTorch gives no GPU UUID here; sampling nvidia-smi GPU $SMI_GPU" >&2; fi
SAMPLE=1
if ! nvidia-smi -i "$SMI_GPU" --query-gpu=uuid --format=csv,noheader > /dev/null 2>&1; then
  case "$SMI_GPU" in
    MIG-*) SAMPLE=; echo "warning: nvidia-smi cannot query $SMI_GPU: the runs get no memory samples" >&2;;
    *) echo "ERROR: nvidia-smi cannot see GPU $SMI_GPU, which CUDA selected (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)" >&2; exit 1;;
  esac
fi
TOTAL=
{ echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  sampled GPU: $SMI_GPU"
  if [ -n "$SAMPLE" ]; then
    nvidia-smi -i "$SMI_GPU" --query-gpu=uuid,name,driver_version,memory.total,memory.used --format=csv
    echo "processes on this GPU at the start (none expected):"
    nvidia-smi -i "$SMI_GPU" --query-compute-apps=pid,used_memory --format=csv,noheader
  fi
} | tee "$OUT/gpu.txt"
[ -z "$SAMPLE" ] || TOTAL=$(nvidia-smi -i "$SMI_GPU" --query-gpu=memory.total --format=csv,noheader,nounits 2> /dev/null | head -1)
export H2H=$LINKS/h2h
printf 'arm\tn\tatoms\tloop_s\tus_per_atom_step\tpeak_MiB\tstatus\n' > "$OUT/summary.tsv"
# one MPI rank: Open MPI passes variables with -x; Intel MPI and MPICH pass the whole environment by themselves. Use the
# mpirun of the MPI that LAMMPS was built with (ldd $LMP | grep libmpi).
if mpirun --version 2>&1 | grep -qi "open mpi"; then
  MPIRUN=(mpirun -np 1 --bind-to none -x GEN_PRELOAD -x LMP -x PATH -x LD_LIBRARY_PATH -x CUDA_VISIBLE_DEVICES
          -x PYTORCH_CUDA_ALLOC_CONF -x OMP_NUM_THREADS -x H2H -x LECHUNK_PRELOAD_EXTRA -x CUDA_DEVICE_ORDER)
  for v in FLASHTP_RADIAL_FALLBACK FLASHTP_RADIAL_FALLBACK_FRACTION FLASHTP_RADIAL_FALLBACK_BYTES FLASHTP_GEN_CHECK_INDICES; do
    [ -z "${!v+x}" ] || { export "$v"; MPIRUN+=(-x "$v"); }     # only those that are set
  done
else
  MPIRUN=(mpirun -np 1)
fi
export GEN_PRELOAD LMP H2H LECHUNK_PRELOAD_EXTRA=${LECHUNK_PRELOAD_EXTRA:-} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
die() { echo "ERROR: $*" | tee -a "$OUT/errors.txt" >&2; exit 1; }
one() {   # one ARM N: sets ST to ok or OOM (or exits on any other failure). Not in a subshell, so that TERM can stop it
  local arm=$1 n=$2 m=$PWD/models/${N}_$1.pt log=$REL/${1}_n$2.log scr=$OUT/${1}_n$2.screen mem=$OUT/${1}_n$2.mem
  [ -f "$m" ] || die "missing $m (run examples/03_deploy.sh)"
  local gp=
  if [ "$arm" != stock ]; then
    [ -f "$m.manifest.json" ] || die "missing $m.manifest.json (deploy again)"
    gp=$(python "$H/lechunk/deploy_chunked.py" --preload "$m.manifest.json" "$m") || die "preload check failed for $m"
  fi
  ln -sfn "$m" "$LINKS/$arm.pt"
  : > "$mem"
  if [ -n "$SAMPLE" ]; then
    nvidia-smi -i "$SMI_GPU" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$mem" & SMI_PID=$!
  fi
  GEN_PRELOAD=$gp "${MPIRUN[@]}" "$H2H/lmp_preload.sh" -in "$H2H/md/in.h2h" \
    -var style e3gnn -var model "$LINKS/$arm.pt" -var n "$n" -var steps 20 -log "$log" < /dev/null > "$scr" 2>&1 &
  RUN_PID=$!
  wait "$RUN_PID"     # in the background, so that a TERM to this script is acted on at once
  local rc=$?
  RUN_PID=
  if [ -n "$SMI_PID" ]; then kill "$SMI_PID" 2> /dev/null; wait "$SMI_PID" 2> /dev/null; SMI_PID=; fi
  local peak atoms=$((12*n*n*n)) st t=- us=-
  peak=$(grep -E '^ *[0-9]+ *$' "$mem" | sort -n | tail -1 | tr -d ' ')
  [ -n "$peak" ] || echo "warning: $arm at $atoms atoms: no memory sample from nvidia-smi (peak_MiB is '-')" >&2
  # ok: exit 0, both runs complete (10 warm-up steps, then 20 timed steps) with this number of atoms, finite thermo;
  # OOM: a CUDA out-of-memory message from PyTorch or CUDA (a host-memory failure is an error, not a capacity limit)
  local loops
  loops=$(grep '^Loop time' "$log" 2>/dev/null)
  if [ $rc -eq 0 ] && [ "$(echo "$loops" | grep -c "for 10 steps with $atoms atoms")" = 1 ] &&
     [ "$(echo "$loops" | grep -c "for 20 steps with $atoms atoms")" = 1 ] && [ "$(echo "$loops" | grep -c .)" = 2 ]; then
    st=ok
    grep -qiE '^ +[0-9]+ .*(nan|inf)' "$log" && st=nonfinite
  elif grep -qE 'CUDA out of memory|CUDA error: out of memory|OutOfMemoryError|cudaErrorMemoryAllocation' "$scr" "$log" 2>/dev/null; then
    st=OOM
  elif [ $rc -ne 0 ]; then st=fail_rc$rc
  else st=incomplete; fi
  if [ $st = ok ]; then t=$(grep '^Loop time' "$log" | tail -1 | awk '{print $4}'); us=$(awk -v t="$t" -v a=$atoms 'BEGIN{printf "%.2f", t/20/a*1e6}'); fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$arm" "$n" "$atoms" "$t" "$us" "${peak:--}" "$st" | tee -a "$OUT/summary.tsv" >&2
  if [ $st = fail_rc134 ]; then
    { echo "HINT: exit 134 is an abort; its peak was ${peak:-unknown} of ${TOTAL:-unknown} MiB. Near the total (90% or more) it is"
      echo "most likely out of memory with its message lost: conda's libstdc++ can hide C++ exception texts. Run again after"
      echo "  export LECHUNK_PRELOAD_EXTRA=/usr/lib/x86_64-linux-gnu/libstdc++.so.6     (INSTALL.md, Troubleshooting)"
    } | tee -a "$OUT/errors.txt" >&2
  fi
  case $st in ok|OOM) ST=$st;; *) die "$arm at $atoms atoms: $st (see $scr)";; esac
}
for arm in $ARMS; do
  last=0; n=4; ST=ok
  while [ $n -le "$NMAX" ]; do one "$arm" $n; [ "$ST" = ok ] || break; last=$n; n=$((n+2)); done
  [ $last -eq 0 ] && die "$arm: even the smallest size ($((12*4*4*4)) atoms) ran out of memory"
  if [ "$ST" = OOM ] && [ $((n-1)) -gt $last ]; then
    one "$arm" $((n-1)); [ "$ST" = ok ] && last=$((n-1))
  fi
  note=
  [ "$n" -gt "$NMAX" ] && [ "$ST" = ok ] && note=" (reached NMAX=$NMAX: not a memory limit, the real one is higher)"
  echo "$arm: largest that ran $((12*last*last*last)) atoms$note" | tee -a "$OUT/largest.txt"
done
echo "results: $OUT/summary.tsv; compare thermo with: python \"$LECHUNK_HOME/examples/05_compare.py\" \"$OUT\" --check"
