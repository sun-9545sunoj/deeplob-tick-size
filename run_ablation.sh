#!/usr/bin/env bash
# Ablation study (paper: ablation). Main leak-free split, k=20, seed 0, same
# recipe as run_tick_study.sh. Optional $1: a PID to wait for before starting.
#   A1  DeepLOB components: no inception / LSTM replaced by a time average   (large, then small)
#   A2  Input features: 40 raw book columns only, for MLP / LSTM / DeepLOB    (large)
#   A3  Window length T in {10, 50} for MLP / LSTM / DeepLOB                  (large)
# References that already exist (3 seeds): full DeepLOB, LSTM (= DeepLOB minus conv+inception), MLP.
# Usage: nohup caffeinate -is ./run_ablation.sh [WAIT_PID] < /dev/null > reports/ablation.log 2>&1 & disown
set -euo pipefail
cd "$(dirname "$0")"
WAIT_PID=${1:-}
if [[ -n "$WAIT_PID" ]]; then
  echo "waiting for PID $WAIT_PID | $(date)"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
PY="${PYTHON:-.venv/bin/python} -u"
PQ=src/data/LOBSTER_sequential.parquet
K=20
SMALL=AAPL,AMZN,GOOG
LARGE=MSFT,INTC
COMMON=(--dataset_type parquet --file_path "$PQ" --k "$K" --pooling last --batch_size 256 --weight_decay 0.01
        --dropout 0.2 --loss_type weighted_ce --epochs 15 --lr 1e-4 --seed 0)

# run MODEL STOCKS RUN_TAG [extra train.py args...]
run() {
  local MODEL=$1 STOCKS=$2 RTAG=$3; shift 3
  local TAG="${STOCKS//,/}"
  echo "================ $MODEL | $STOCKS | tag='$RTAG' $* | $(date) ================"
  if ls checkpoints/enhanced-parquet-"$MODEL"-k"$K"-"$TAG""$RTAG"-s0-best-*.ckpt >/dev/null 2>&1; then
    echo "-> exists, skipping"; return
  fi
  $PY train.py --model_type "$MODEL" --stocks "$STOCKS" --run_tag="$RTAG" "${COMMON[@]}" "$@"
  local CKPT
  CKPT=$(ls -t checkpoints/enhanced-parquet-"$MODEL"-k"$K"-"$TAG""$RTAG"-s0-best-*.ckpt | head -1)
  echo "-> Evaluating $CKPT"
  $PY evaluate_sequential.py --checkpoint "$CKPT" --k "$K" --stocks "$STOCKS" --parquet "$PQ" --split test \
    --save_preds reports/preds
}

# A1 large: which DeepLOB component matters where DeepLOB wins
run deeplob "$LARGE" -noinc --deeplob_no_inception
run deeplob "$LARGE" -nolstm --deeplob_temporal mean
# A2 large: raw book only
run mlp "$LARGE" -book --feature_set book --mlp_hidden 128
run lstm "$LARGE" -book --feature_set book
run deeplob "$LARGE" -book --feature_set book
# A3 large: window length (Briola et al. 2020 used T=10)
for T in 10 50; do
  run mlp "$LARGE" "-T$T" --seq_len "$T" --mlp_hidden 128
  run lstm "$LARGE" "-T$T" --seq_len "$T"
  run deeplob "$LARGE" "-T$T" --seq_len "$T"
done
# A1 small: same components where DeepLOB does not win
run deeplob "$SMALL" -noinc --deeplob_no_inception
run deeplob "$SMALL" -nolstm --deeplob_temporal mean
echo "================ ablation done $(date) ================"
