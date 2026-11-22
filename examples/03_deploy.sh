#!/bin/bash
# Deploy one model three ways for LAMMPS (serial pair_style e3gnn) into models/ (in the current folder):
#   <name>_stock.pt    FlashTP's kernels              (sevenn get_model -flashTP)
#   <name>_gen.pt      generated kernels, no chunking (deploy_chunked.py --plain)
#   <name>_lechunk.pt  LeChunk                        (deploy_chunked.py --whole-mlp)
# <name>: the model's name, plus _MODAL for a multi-modal model, so that two modals of one checkpoint coexist. All
# three are built and checked in a staging folder, then moved into models/: a failed build leaves the previous ones.
# usage: bash examples/03_deploy.sh [MODEL] [MODAL]     e.g.  7net-0   or   7net-omni mpa   or   path/to/checkpoint.pth
set -eu
: "${LECHUNK_HOME:?source examples/env.sh first}"
MODEL=${1:-7net-0}; MODAL=${2:-}
[ -f "$MODEL" ] && MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")   # before changing folder
safe() { printf '%s' "$1" | tr -c 'A-Za-z0-9_-' _; }
N=$(safe "$(basename "$MODEL" .pth)"); [ -n "$MODAL" ] && N=${N}_$(safe "$MODAL")
mkdir -p models; cd models; OUT=$PWD
STAGE=$(mktemp -d "$OUT/.staging_$N.XXXXXX"); trap 'rm -rf "$STAGE"' EXIT
cd "$STAGE"
D=$LECHUNK_HOME/lechunk/deploy_chunked.py
if [ -n "$MODAL" ]; then
  env -u FLASHTP_BACKEND sevenn get_model "$MODEL" -m "$MODAL" -flashTP -o "${N}_stock.pt"
  python "$LECHUNK_HOME/lechunk/deploy_modal.py" "$MODAL" "$D" "$MODEL" "${N}_gen.pt" --plain
  python "$LECHUNK_HOME/lechunk/deploy_modal.py" "$MODAL" "$D" "$MODEL" "${N}_lechunk.pt" --whole-mlp
else
  env -u FLASHTP_BACKEND sevenn get_model "$MODEL" -flashTP -o "${N}_stock.pt"
  python "$D" "$MODEL" "${N}_gen.pt" --plain
  python "$D" "$MODEL" "${N}_lechunk.pt" --whole-mlp
fi
[ -f "${N}_stock.pt" ] || { echo "ERROR: no ${N}_stock.pt was written" >&2; exit 1; }
for a in gen lechunk; do python "$D" --preload "${N}_$a.pt.manifest.json" "${N}_$a.pt" > /dev/null; done   # model and libraries match
FILES=("${N}_stock.pt" "${N}_gen.pt" "${N}_gen.pt.manifest.json" "${N}_lechunk.pt" "${N}_lechunk.pt.manifest.json")
for f in "${FILES[@]}"; do mv -f "$f" "$OUT/"; done
cd "$OUT"
for a in gen lechunk; do python "$D" --preload "${N}_$a.pt.manifest.json" "${N}_$a.pt" > /dev/null; done
ls -la "${FILES[@]}"
echo "deployed: $OUT/${N}_{stock,gen,lechunk}.pt  (model name for 04_lammps_ladder.sh: $N)"
