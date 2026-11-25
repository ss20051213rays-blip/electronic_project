#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PUBLIC_DIR="${PUBLIC_DIR:-./datasets/raw_public/Dataset}"
SELF_DIR="${SELF_DIR:-./datasets/mono_self}"
OUT_DATASET="${OUT_DATASET:-./datasets/trackNet}"
EXP_ID="${EXP_ID:-mono_finetune}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-30}"

if [[ ! -d "$PUBLIC_DIR" ]]; then
  echo "[1/4] Downloading and auditing public TrackNet Dataset..."
  python3 prepare_public_dataset.py --download --extract --audit
fi

echo "[2/4] Generating Gaussian heatmaps and leak-free clip splits..."
GT_ARGS=(
  gt_gen.py
  --path_input "$PUBLIC_DIR"
  --source_name public_tracknet
  --path_output "$OUT_DATASET"
  --train_rate 0.85
  --skip_existing
)
if [[ -d "$SELF_DIR" ]]; then
  GT_ARGS+=(--extra_input "mono_self=$SELF_DIR" --force_train_sources mono_self)
fi
python3 "${GT_ARGS[@]}"

echo "[3/4] Starting Stage 2 grayscale (R=G=B) domain-adaptation fine-tuning..."
python3 main.py \
  --dataset_dir "$OUT_DATASET" \
  --batch_size "$BATCH_SIZE" \
  --num_epochs "$NUM_EPOCHS" \
  --exp_id "$EXP_ID" \
  --pretrained ../EE318_Tennis_Trajectory/models/tracknet_full.pt \
  --optimizer adadelta \
  --lr 0.5 \
  --grayscale \
  --augment \
  --mix_self_ratio 0.5 \
  --device auto

echo "[4/4] Exporting models/tracknet_mono.{pt,onnx,_int8.onnx}..."
cp "./exps/${EXP_ID}/model_best.pt" "../EE318_Tennis_Trajectory/models/tracknet_mono.pt"
python3 ../EE318_Tennis_Trajectory/scripts/export_onnx.py \
  --weights "../EE318_Tennis_Trajectory/models/tracknet_mono.pt" \
  --output "../EE318_Tennis_Trajectory/models/tracknet_mono.onnx" \
  --int8

echo "Done! Saved tracknet_mono.pt, tracknet_mono.onnx, and tracknet_mono_int8.onnx."
