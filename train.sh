#!/usr/bin/env bash
# Train VNN. Options go to train.py, for example:
#   bash train.sh --data-root data/UCF101 --tvl1 data/ucf101_tvl1 --compile
# Set GPUS to train on several GPUs of one machine. The log is also written to <output>/train.log.
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${GPUS:-1}" \
    "$(dirname -- "${BASH_SOURCE[0]}")/train.py" "$@"
