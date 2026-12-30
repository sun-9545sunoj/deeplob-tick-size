#!/usr/bin/env bash
# Walk-forward CV of the tick-size study (paper: walk-forward cross-validation).
# Folds from prepare_walkforward_lobster.py (src/data/LOBSTER_wf{0,1,2}.parquet), seed 0 each,
# same recipe as run_tick_study.sh (MLP = tuned config: hidden 128, lr 1e-4).
#   Stage A  logreg, MLP, LSTM   x 3 folds x {small, large}   (fast)
#   Stage B  DeepLOB             x 3 folds x large
#   Stage C  DeepLOB             x 3 folds x small
#   Stage D  Transformer         x 3 folds x {large, small}
# Usage: nohup caffeinate -is ./run_walkforward.sh < /dev/null > reports/walkforward.log 2>&1 & disown
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python} -u"
K=20
SMALL=AAPL,AMZN,GOOG
LARGE=MSFT,INTC
COMMON=(--dataset_type parquet --k "$K" --pooling last --batch_size 256 --weight_decay 0.01
        --dropout 0.2 --loss_type weighted_ce --epochs 15 --lr 1e-4 --seed 0)

# run MODEL FOLD STOCKS [extra train.py args...]
run() {
  local MODEL=$1 F=$2 STOCKS=$3; shift 3
  local PQ="src/data/LOBSTER_wf$F.parquet" TAG="${STOCKS//,/}" RTAG="-wf$F"
  echo "================ $MODEL | $STOCKS | fold=$F $* | $(date) ================"
  if ls checkpoints/enhanced-parquet-"$MODEL"-k"$K"-"$TAG""$RTAG"-s0-best-*.ckpt >/dev/null 2>&1; then
    echo "-> exists, skipping"; return
  fi
  $PY train.py --model_type "$MODEL" --file_path "$PQ" --stocks "$STOCKS" --run_tag="$RTAG" "${COMMON[@]}" "$@"
  local CKPT
  CKPT=$(ls -t checkpoints/enhanced-parquet-"$MODEL"-k"$K"-"$TAG""$RTAG"-s0-best-*.ckpt | head -1)
  echo "-> Evaluating $CKPT"
  $PY evaluate_sequential.py --checkpoint "$CKPT" --k "$K" --stocks "$STOCKS" --parquet "$PQ" --split test \
    --save_preds reports/preds
}

for F in 0 1 2; do
  for ST in "$SMALL" "$LARGE"; do
    echo "================ logreg | $ST | fold=$F | $(date) ================"
    $PY baseline_linear.py --k "$K" --stocks "$ST" --parquet "src/data/LOBSTER_wf$F.parquet"
    run mlp "$F" "$ST" --mlp_hidden 128
    run lstm "$F" "$ST"
  done
done
for F in 0 1 2; do run deeplob "$F" "$LARGE"; done
for F in 0 1 2; do run deeplob "$F" "$SMALL"; done
for F in 0 1 2; do run transformer "$F" "$LARGE"; done
for F in 0 1 2; do run transformer "$F" "$SMALL"; done
echo "================ walk-forward done $(date) ================"
