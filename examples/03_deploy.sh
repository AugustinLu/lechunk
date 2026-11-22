#!/bin/bash
# Deploy one model three ways for LAMMPS (serial pair_style e3gnn) into models/ (in the current folder):
#   <name>_stock.pt    FlashTP's kernels              (sevenn get_model -flashTP)
#   <name>_gen.pt      generated kernels, no chunking (deploy_chunked.py --plain)
#   <name>_lechunk.pt  LeChunk                        (deploy_chunked.py --whole-mlp)
# <name>: the model's name, plus _MODAL for a multi-modal model, so that two modals of one checkpoint coexist; or
# LECHUNK_NAME if set (use it for checkpoints that have the same file name). All three are built and checked in a
# staging folder, then moved into models/ under a lock (models/.lock_<name>): a failed build leaves the previous ones.
# A checkpoint whose species are not in index order is refused first: SevenNet's deploy would give LAMMPS wrong species.
# usage: bash examples/03_deploy.sh [MODEL] [MODAL]     e.g.  7net-0   or   7net-omni mpa   or   path/to/checkpoint.pth
set -eu
: "${LECHUNK_HOME:?source examples/env.sh first}"
MODEL=${1:-7net-0}; MODAL=${2:-}
[ -f "$MODEL" ] && MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")   # before changing folder
safe() { printf '%s' "$1" | tr -c 'A-Za-z0-9_-' _; }
N=$(safe "$(basename "$MODEL" .pth)"); [ -n "$MODAL" ] && N=${N}_$(safe "$MODAL")
[ -z "${LECHUNK_NAME:-}" ] || N=$(safe "$LECHUNK_NAME")
D=$LECHUNK_HOME/lechunk/deploy_chunked.py
case "$D" in /*) ;; *) D=$PWD/$D; LECHUNK_HOME=$PWD/$LECHUNK_HOME;; esac     # before changing folder
python "$D" --check-checkpoint "$MODEL"
mkdir -p models; cd models; OUT=$PWD
FILES=("${N}_stock.pt" "${N}_gen.pt" "${N}_gen.pt.manifest.json" "${N}_lechunk.pt" "${N}_lechunk.pt.manifest.json")
for f in "${FILES[@]}"; do
  if [ -f "$MODEL" ] && [ "$OUT/$f" -ef "$MODEL" ]; then
    echo "ERROR: $OUT/$f is the checkpoint itself and would be overwritten: set LECHUNK_NAME to another name" >&2; exit 1
  fi
done
STAGE=$(mktemp -d "$OUT/.staging_$N.XXXXXX"); LOCKED=
cleanup() {
  rm -rf "$STAGE"
  if [ -n "$LOCKED" ]; then rmdir "$LOCKED"; fi
}
trap cleanup EXIT; trap 'exit 143' TERM; trap 'exit 130' INT
cd "$STAGE"
if [ -n "$MODAL" ]; then
  env -u FLASHTP_BACKEND sevenn get_model "$MODEL" -m "$MODAL" -flashTP -o "${N}_stock.pt"
  python "$LECHUNK_HOME/lechunk/deploy_modal.py" "$MODAL" "$D" "$MODEL" "${N}_gen.pt" --plain --final-dir "$OUT"
  python "$LECHUNK_HOME/lechunk/deploy_modal.py" "$MODAL" "$D" "$MODEL" "${N}_lechunk.pt" --whole-mlp --final-dir "$OUT"
else
  env -u FLASHTP_BACKEND sevenn get_model "$MODEL" -flashTP -o "${N}_stock.pt"
  python "$D" "$MODEL" "${N}_gen.pt" --plain --final-dir "$OUT"
  python "$D" "$MODEL" "${N}_lechunk.pt" --whole-mlp --final-dir "$OUT"
fi
[ -f "${N}_stock.pt" ] || { echo "ERROR: no ${N}_stock.pt was written" >&2; exit 1; }
for a in gen lechunk; do python "$D" --preload "${N}_$a.pt.manifest.json" "${N}_$a.pt" > /dev/null; done   # model and libraries match
waited=0
until mkdir "$OUT/.lock_$N" 2> /dev/null; do
  if [ $waited -ge "${LECHUNK_LOCK_WAIT:-300}" ]; then
    echo "ERROR: $OUT/.lock_$N is still there: another 03_deploy.sh is publishing $N (if none is running, remove it with rmdir)" >&2
    exit 1
  fi
  sleep 1; waited=$((waited+1))
done
LOCKED=$OUT/.lock_$N
for f in "${FILES[@]}"; do mv -f "$f" "$OUT/"; done
cd "$OUT"
for a in gen lechunk; do python "$D" --preload "${N}_$a.pt.manifest.json" "${N}_$a.pt" > /dev/null; done
ls -la "${FILES[@]}"
echo "deployed: $OUT/${N}_{stock,gen,lechunk}.pt  (model name for 04_lammps_ladder.sh: $N)"
