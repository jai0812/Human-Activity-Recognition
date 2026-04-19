#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CODE_DIR="$ROOT_DIR/Code/robot_motion/harsc"
DATA_DIR="$ROOT_DIR/跑之前用的Data/UCI HAR Dataset"
OUTPUT_DIR="$ROOT_DIR/final_outputs"

mkdir -p "$OUTPUT_DIR"

cd "$CODE_DIR"
spark-submit harsc.py \
  --train-features "$DATA_DIR/train/X_train.txt" \
  --train-labels "$DATA_DIR/train/y_train.txt" \
  --test-features "$DATA_DIR/test/X_test.txt" \
  --test-labels "$DATA_DIR/test/y_test.txt" \
  --output-dir "$OUTPUT_DIR"
