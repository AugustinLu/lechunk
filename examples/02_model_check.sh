#!/bin/bash
# A SevenNet model with LeChunk (the whole radial network chunked) against the same model without chunking, in
# PyTorch on the GPU: energy, forces and stress for ZrO2 supercells of 4^3, 6^3 and 8^3 cells (768, 2,592 and 6,144
# atoms), peak memory and time of a model call; then the gradients of the energy with respect to the radial weights
# (768 atoms) and a structure without edges. A small chunk (4,096 edges) so that several chunks are used.
# MODEL: a pretrained name or a checkpoint file (default 7net-0). Ends with "CHECK passed" (exit 0) or "CHECK FAILED".
# MODAL: the head of a multi-modal model, e.g.  bash examples/02_model_check.sh 7net-omni mpa
# usage: bash examples/02_model_check.sh [MODEL] [MODAL]     (another cell: radial_chunk_check.py --cell FILE)
set -u
MODEL=${1:-7net-0}; MODAL=${2:-}
[ -f "$MODEL" ] && MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")
set -- "$MODEL" 4 6 8 --chunk 4096 --whole-mlp --reps 3 --wgrad --empty
[ -n "$MODAL" ] && set -- "$@" --modal "$MODAL"
python "${LECHUNK_HOME:?source examples/env.sh first}/lechunk/radial_chunk_check.py" "$@"
