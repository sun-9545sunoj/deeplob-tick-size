#!/usr/bin/env bash
# Crypto out-of-time study (paper: crypto out-of-time test), in priority order.
# Usage: nohup caffeinate -is ./run_crypto.sh > reports/crypto.log 2>&1 < /dev/null & disown
# Env: PHASE=1 (seed 0: E1-E4) | PHASE=2 (seeds 1-2 for E2/E3)
set -euo pipefail
cd "$(dirname "$0")"
export PARQUET="src/data/CRYPTO_sequential.parquet" STOCKS="BTCUSDT,ETHUSDT" K=20
PHASE="${PHASE:-1}"
PY="${PYTHON:-.venv/bin/python} -u"

if [ "$PHASE" = "1" ]; then
  if [ ! -f "$PARQUET" ] || [ "$(ls data/raw/tardis/*.csv.gz | wc -l)" -gt "$(cat reports/.crypto_prepared 2>/dev/null || echo 0)" ]; then
    echo "================ prepare | $(date) ================"
    ${PYTHON:-.venv/bin/python} -I -u prepare_sequential_crypto.py
    ls data/raw/tardis/*.csv.gz | wc -l | tr -d ' ' > reports/.crypto_prepared
  fi
  echo "================ E1 baselines | $(date) ================"
  $PY baseline_linear.py --parquet "$PARQUET" --k "$K" --stocks "$STOCKS"

  echo "================ E2 benchmark seed 0 | $(date) ================"
  PROTOCOLS=none MODELS="deeplob transformer" SEEDS=0 EPOCHS=10 ./run_leakage_ablation.sh

  echo "================ E3 pretraining | $(date) ================"
  $PY pretrain.py --parquet "$PARQUET" --stocks "$STOCKS" --epochs 10 --seed 0
  CKPT=$(ls -t checkpoints/pretrain-p5-m0.4-BTCUSDTETHUSDT-s0-*.ckpt | head -1)
  echo "================ E3 scratch vs fine-tune, seed 0 | $(date) ================"
  RUN_TAG="" FRACTIONS="1 0.05" SEEDS=0 REGIMES="scratch finetune" ./run_label_efficiency.sh "$CKPT"

  echo "================ E4 leakage L2 | $(date) ================"
  PROTOCOLS=random_window_split MODELS="deeplob transformer" SEEDS=0 EPOCHS=10 ./run_leakage_ablation.sh
else
  CKPT=$(ls -t checkpoints/pretrain-p5-m0.4-BTCUSDTETHUSDT-s0-*.ckpt | head -1)
  echo "================ E3 seeds 1-2 | $(date) ================"
  RUN_TAG="" FRACTIONS="1 0.05" SEEDS="1 2" REGIMES="scratch finetune" ./run_label_efficiency.sh "$CKPT"
  echo "================ E2 seeds 1-2 | $(date) ================"
  PROTOCOLS=none MODELS="transformer deeplob" SEEDS="1 2" EPOCHS=10 ./run_leakage_ablation.sh
fi
echo "================ crypto phase $PHASE done $(date) ================"
