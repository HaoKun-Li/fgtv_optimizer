#!/usr/bin/env bash
# FgTV + ViT-Tiny/16 on ImageNet-1k (paper: 300 epochs, global batch size 1024, lr 1e-3).
#
# DATA_DIR must contain the standard ImageFolder layout:
#   $DATA_DIR/train/<class>/<image>.JPEG
#   $DATA_DIR/val/<class>/<image>.JPEG
#
# Usage:
#   DATA_DIR=/path/to/imagenet NPROC=8 bash scripts/train_imagenet_vit_tiny.sh
#   EXTRA_ARGS="--amp --amp-dtype bfloat16" DATA_DIR=... NPROC=8 bash scripts/train_imagenet_vit_tiny.sh
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-./data/imagenet}"
OUTPUT="${OUTPUT:-./output/fgtv_vit_tiny_imagenet}"
NPROC="${NPROC:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1024}"
BATCH_SIZE="${BATCH_SIZE:-$((GLOBAL_BATCH_SIZE / NPROC))}"
PYTHON_BIN="${PYTHON:-python}"
LR="${LR:-1e-3}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if ! "$PYTHON_BIN" -c "import torch, timm" >/dev/null 2>&1; then
    echo "Error: $PYTHON_BIN cannot import torch/timm. Activate the environment first" >&2
    echo "(e.g. conda activate fgtv) or set PYTHON=/path/to/python." >&2
    exit 1
fi


if [ "$BATCH_SIZE" -lt 1 ]; then
    echo "GLOBAL_BATCH_SIZE ($GLOBAL_BATCH_SIZE) must be >= NPROC ($NPROC)" >&2
    exit 1
fi

"$PYTHON_BIN" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC" train.py \
    --model vit_tiny_patch16_224 \
    --data-dir "$DATA_DIR" \
    --input-size 3 224 224 \
    --epochs 300 \
    --batch-size "$BATCH_SIZE" \
    --opt fgtv \
    --lr "$LR" \
    --momentum 0.95 \
    --opt-betas 0.9 0.999 \
    --weight-decay 0.05 \
    --opt-kwargs alpha_schedule=cosine alpha_min=0.1 k_decay=3.0 \
    --sched cosine \
    --warmup-epochs 5 \
    --warmup-lr 1e-6 \
    --min-lr 1e-5 \
    --aa rand-m9-mstd0.5-inc1 \
    --remode pixel \
    --reprob 0.25 \
    --mixup 0.8 \
    --cutmix 1.0 \
    --drop-path 0.1 \
    --output "$OUTPUT" \
    --workers 8 \
    --seed 42 \
    $EXTRA_ARGS
