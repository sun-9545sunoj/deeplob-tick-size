#!/usr/bin/env bash
# Tick-size study (paper: tick-regime comparison): does DeepLOB beat a tuned MLP / LSTM
# under identical data, T=100 windows, k=20 labels and the leak-free protocol?
#   Stage 1  MLP tuning on small-tick validation (8 configs, seed 0)
#   Stage 2  large-tick (MSFT,INTC): logreg, MLP(best), LSTM, DeepLOB x3 seeds; Transformer x1
#   Stage 3  small-tick (AAPL,AMZN,GOOG): MLP(best), LSTM x3 seeds
#   Stage 4  crypto (BTCUSDT,ETHUSDT): MLP(best), LSTM, seed 0
# Usage: nohup caffeinate -is ./run_tick_study.sh < /dev/null > reports/tick_study.log 2>&1 & disown
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python} -u"
LOB=src/data/LOBSTER_sequential.parquet
CRY=src/data/CRYPTO_sequential.parquet
K=20
COMMON=(--dataset_type parquet --k "$K" --pooling last --batch_size 256 --weight_decay 0.01
        --dropout 0.2 --loss_type weighted_ce)

# run MODEL PARQUET STOCKS SEED EPOCHS LR RUN_TAG [extra train.py args...]
run() {
  local MODEL=$1 PQ=$2 STOCKS=$3 SEED=$4 EP=$5 LR=$6 RTAG=$7; shift 7
  local TAG="${STOCKS//,/}"
  echo "================ $MODEL | $STOCKS | seed=$SEED | lr=$LR | tag='$RTAG' $* | $(date) ================"
  if ls checkpoints/enhanced-parquet-"$MODEL"-k"$K"-"$TAG""$RTAG"-s"$SEED"-best-*.ckpt >/dev/null 2>&1; then
    echo "-> exists, skipping"; return
  fi
  $PY train.py --model_type "$MODEL" --file_path "$PQ" --stocks "$STOCKS" --seed "$SEED" \
    --epochs "$EP" --lr "$LR" --run_tag="$RTAG" "${COMMON[@]}" "$@"
  local CKPT
  CKPT=$(ls -t checkpoints/enhanced-parquet-"$MODEL"-k"$K"-"$TAG""$RTAG"-s"$SEED"-best-*.ckpt | head -1)
  echo "-> Evaluating $CKPT"
  $PY evaluate_sequential.py --checkpoint "$CKPT" --k "$K" --stocks "$STOCKS" --parquet "$PQ" --split test
}

# ---- Stage 1: MLP tuning (small-tick, validation only decides) ----
HIDDENS=("512,1024,1024,64" "1024,256" "256,64" "128")
LRS=("1e-4" "1e-3")
i=0
for H in "${HIDDENS[@]}"; do
  for LR in "${LRS[@]}"; do
    run mlp "$LOB" AAPL,AMZN,GOOG 0 15 "$LR" "-hp$i" --mlp_hidden "$H"
    i=$((i + 1))
  done
done
# pick the best config by validation macro-F1 (parsed from checkpoint names)
BEST=$(${PYTHON:-.venv/bin/python} - <<'PYEOF'
import glob, re
H = ["512,1024,1024,64", "1024,256", "256,64", "128"]; L = ["1e-4", "1e-3"]
best = max(glob.glob("checkpoints/enhanced-parquet-mlp-k20-AAPLAMZNGOOG-hp*-s0-best-*.ckpt"),
           key=lambda f: float(re.search(r"val_f1_macro=([0-9.]+)\.ckpt", f).group(1)))
i = int(re.search(r"-hp(\d+)-", best).group(1))
print(H[i // 2], L[i % 2], i)
PYEOF
)
read -r MLP_H MLP_LR MLP_I <<< "$BEST"
echo "================ MLP tuning done: best hp$MLP_I hidden=$MLP_H lr=$MLP_LR | $(date) ================"

# ---- Stage 2: large-tick ----
echo "================ logreg | MSFT,INTC | $(date) ================"
$PY baseline_linear.py --k "$K" --stocks MSFT,INTC
for S in 0 1 2; do run mlp "$LOB" MSFT,INTC $S 15 "$MLP_LR" "" --mlp_hidden "$MLP_H"; done
for S in 0 1 2; do run lstm "$LOB" MSFT,INTC $S 15 1e-4 ""; done
for S in 0 1 2; do run deeplob "$LOB" MSFT,INTC $S 15 1e-4 ""; done
run transformer "$LOB" MSFT,INTC 0 15 1e-4 ""

# ---- Stage 3: small-tick ----
for S in 0 1 2; do run mlp "$LOB" AAPL,AMZN,GOOG $S 15 "$MLP_LR" "" --mlp_hidden "$MLP_H"; done
for S in 0 1 2; do run lstm "$LOB" AAPL,AMZN,GOOG $S 15 1e-4 ""; done

# ---- Stage 4: crypto ----
run mlp "$CRY" BTCUSDT,ETHUSDT 0 10 "$MLP_LR" "" --mlp_hidden "$MLP_H"
run lstm "$CRY" BTCUSDT,ETHUSDT 0 10 1e-4 ""

echo "================ tick study done $(date) ================"
