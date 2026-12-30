#!/usr/bin/env bash
# Leakage control on crypto (paper: evaluation leakage): train/val drawn from the
# 2025 train split only, so random-window-split leakage is not confounded with training on
# later data. DeepLOB first (largest LOBSTER inflation), then Transformer.
set -euo pipefail
cd "$(dirname "$0")"
export PARQUET=src/data/CRYPTO_sequential.parquet STOCKS=BTCUSDT,ETHUSDT K=20 SEEDS=0 EPOCHS=10
for M in deeplob transformer; do
  PROTOCOLS="trainonly_chrono trainonly_random" MODELS="$M" ./run_leakage_ablation.sh
done
echo "================ crypto control done $(date) ================"
