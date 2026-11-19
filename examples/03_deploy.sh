#!/bin/bash
# Deploy one model three ways for LAMMPS (serial pair_style e3gnn) into models/ (in the current folder):
#   <name>_stock.pt    FlashTP's kernels              (sevenn get_model -flashTP)
#   <name>_gen.pt      generated kernels, no chunking (deploy_chunked.py --plain)
#   <name>_lechunk.pt  LeChunk                        (deploy_chunked.py --whole-mlp)
# usage: bash examples/03_deploy.sh [MODEL] [MODAL]     e.g.  7net-0   or   7net-omni mpa   or   path/to/checkpoint.pth
set -eu
: "${LECHUNK_HOME:?source examples/env.sh first}"
MODEL=${1:-7net-0}; MODAL=${2:-}
[ -f "$MODEL" ] && MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")   # before changing folder
N=$(basename "$MODEL" .pth | tr -c 'A-Za-z0-9_\n-' _)
mkdir -p models; cd models
rm -f ${N}_stock.pt ${N}_gen.pt ${N}_lechunk.pt ${N}_*.manifest.json
D=$LECHUNK_HOME/lechunk/deploy_chunked.py
if [ -n "$MODAL" ]; then
  env -u FLASHTP_BACKEND sevenn get_model "$MODEL" -m "$MODAL" -flashTP -o ${N}_stock.pt
  python "$LECHUNK_HOME/lechunk/deploy_modal.py" "$MODAL" "$D" "$MODEL" ${N}_gen.pt --plain
  python "$LECHUNK_HOME/lechunk/deploy_modal.py" "$MODAL" "$D" "$MODEL" ${N}_lechunk.pt --whole-mlp
else
  env -u FLASHTP_BACKEND sevenn get_model "$MODEL" -flashTP -o ${N}_stock.pt
  python "$D" "$MODEL" ${N}_gen.pt --plain
  python "$D" "$MODEL" ${N}_lechunk.pt --whole-mlp
fi
for a in gen lechunk; do python "$D" --preload ${N}_$a.pt.manifest.json > /dev/null; done   # model and libraries match
ls -la ${N}_*
echo "deployed: $PWD/${N}_{stock,gen,lechunk}.pt  (model name for 04_lammps_ladder.sh: $N)"
