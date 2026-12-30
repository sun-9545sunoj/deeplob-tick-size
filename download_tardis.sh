#!/usr/bin/env bash
# Download Tardis.dev free first-of-month book_snapshot_25 files.
# Rerunnable: files already downloaded (and gzip-valid) are skipped.
# Usage: nohup ./download_tardis.sh > reports/download_tardis.log 2>&1 &
# Env: EXCHANGE=binance-futures SYMBOLS="BTCUSDT ETHUSDT" MONTHS="2025-01 ... 2026-12"
set -uo pipefail
cd "$(dirname "$0")"
EXCHANGE="${EXCHANGE:-binance-futures}"
SYMBOLS="${SYMBOLS:-BTCUSDT ETHUSDT}"
OUT="data/raw/tardis"
mkdir -p "$OUT"
if [ -z "${MONTHS:-}" ]; then
  MONTHS=""
  for y in 2025 2026; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do MONTHS="$MONTHS $y-$m"; done; done
fi
fail=0
for YM in $MONTHS; do
  Y="${YM%-*}"; M="${YM#*-}"
  for S in $SYMBOLS; do
    F="$OUT/${S}_${Y}-${M}-01.csv.gz"
    if [ -s "$F" ] && gzip -t "$F" 2>/dev/null; then echo "skip $F"; continue; fi
    URL="https://datasets.tardis.dev/v1/$EXCHANGE/book_snapshot_25/$Y/$M/01/$S.csv.gz"
    code=$(curl -sL --retry 3 --retry-delay 5 -o "$F.part" -w "%{http_code}" "$URL")
    if [ "$code" = "200" ] && gzip -t "$F.part" 2>/dev/null; then
      mv "$F.part" "$F"; echo "ok   $F $(du -h "$F" | cut -f1)"
    else
      rm -f "$F.part"; echo "FAIL $F (http $code)"; fail=$((fail + 1))
    fi
  done
done
echo "================ done $(date) | failures: $fail ================"
