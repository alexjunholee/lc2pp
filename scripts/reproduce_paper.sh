#!/usr/bin/env bash
# End-to-end driver for reproducing the LC2++ T-RO benchmark tables (Tables II, III, V).
# Prerequisites:
#   1. Copy configs/hosts/example.yaml -> configs/hosts/local.yaml and fill in your dataset & MINIMA paths.
#   2. Authenticate with Hugging Face for DINOv3 ViT-B/16 access (facebook/dinov3-vitb16-pretrain-lvd1689m).
#   3. Either download pretrained LoRA adapters (`bash scripts/download_lora_weights.sh`) or set TRAIN_LORA=1.
set -euo pipefail

HOST_CFG="${1:-configs/hosts/local.yaml}"
PROTOCOL_CFG="${PROTOCOL_CFG:-configs/protocol_20261017.yaml}"
PROCS="${PROCS:-8}"
TRAIN_LORA="${TRAIN_LORA:-0}"

if [ ! -f "$HOST_CFG" ]; then
  echo "Error: host config not found: $HOST_CFG" >&2
  echo "Copy configs/hosts/example.yaml to configs/hosts/local.yaml and set dataset paths first." >&2
  exit 1
fi

RR="python3 -m lc2rerun.cli"
CFGS="--config ${PROTOCOL_CFG} ${HOST_CFG}"

echo "[1/7] Validating merged configuration..."
$RR show-config $CFGS

echo "[2/7] Building frame tables, GT poses, and query/database lists..."
$RR frames $CFGS

echo "[3/7] Rendering single-scan metric depth maps (15 px EDT fill)..."
$RR render $CFGS --procs "$PROCS"

if [ "$TRAIN_LORA" = "1" ]; then
  echo "[4/7] Training LoRA depth-branch adapters from scratch (30 epochs)..."
  $RR train-lora $CFGS
else
  echo "[4/7] Skipping LoRA training (TRAIN_LORA=0). Using pretrained adapters under work/adapters/*/pretrained/."
fi

echo "[5/7] Computing global retrieval descriptors and top-K=10 candidates..."
$RR retrieve $CFGS

echo "[6/7] Planning and running MINIMA-RoMa dense matching + P3P-RANSAC..."
PLAN_ID="$($RR plan $CFGS --shards 1 | awk '/plan_id/ {print $NF}' | tail -n 1)"
if [ -z "$PLAN_ID" ]; then
  echo "Check work/plan/ for the created plan_id and run:"
  echo "  $RR match $CFGS --plan <PLAN_ID> --shard 0/1"
  exit 0
fi
$RR match $CFGS --plan "$PLAN_ID" --shard 0/1

echo "[7/7] Evaluating candidate selection (argmax inliers) and acceptance (s >= 0.20)..."
$RR report $CFGS --final
echo "[LC2++] Reproduction complete. Reports written under work/eval/."
