"""
Leak-free sequential dataset from Tardis.dev crypto order books
(paper: crypto data).

Input:  data/raw/tardis/{COIN}_{YYYY-MM-DD}.csv.gz  (book_snapshot_25, from download_tardis.sh)
Output: src/data/CRYPTO_sequential.parquet, src/data/crypto_sequential_config.json

Per (coin, day):
  1. Resample the event-driven snapshots to a 1-second grid: last book state at or before each
     second (exchange timestamp; row order breaks ties), forward-filled over quiet seconds.
  2. Top 10 levels -> the canonical interleaved columns, then the same microstructure features
     as LOBSTER (60 model features in total).
  3. Smoothed forward mid returns for K_LIST (k in 1-second steps), computed within the day.
  4. Causal rolling z-score (W=1000) within the day; warm-up rows and rows lacking max(K)
     future steps are dropped.
Then per coin: 33/66% quantile labels fit on TRAIN days only.
Splits are by date (out-of-time): train = 2025, val = 2026-01..06, test = 2026-07..12.
Columns `stock` (coin), `split` and `segment` ({coin}_{date}); windows never cross a segment.

The raw files are downloaded data: run this with `python -I` (the repo root is added to
sys.path explicitly below).

Usage: .venv/bin/python -I prepare_sequential_crypto.py [--coins BTCUSDT,ETHUSDT]
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.data.targets import compute_mid_price, compute_smoothed_returns  # noqa: E402
from src.features.microstructure import extract_all_microstructure_features  # noqa: E402

RAW = REPO / "data/raw/tardis"
OUT = REPO / "src/data/CRYPTO_sequential.parquet"
NUM_LEVELS = 10
K_LIST = [10, 20, 50, 100]
DEFAULT_K = 20
ROLLING_WINDOW, MIN_SAMPLES, CLIP = 1000, 100, 10.0
Q_DOWN, Q_UP = 0.33, 0.66
RETURN_COLS = [f"return_{k}" for k in K_LIST]
EXCLUDE_FROM_NORM = {"timestamp", "alpha_t", "mid_price", *RETURN_COLS}


def split_of(date: str) -> str:
    if date < "2026-01-01":
        return "train"
    return "val" if date < "2026-07-01" else "test"


def canonical_select():
    exprs = []
    for i in range(NUM_LEVELS):
        exprs += [
            pl.col(f"asks[{i}].price").alias(f"ask_price_{i + 1}"),
            pl.col(f"asks[{i}].amount").alias(f"ask_size_{i + 1}"),
            pl.col(f"bids[{i}].price").alias(f"bid_price_{i + 1}"),
            pl.col(f"bids[{i}].amount").alias(f"bid_size_{i + 1}"),
        ]
    return exprs


def resample_1s(path: Path) -> pl.DataFrame:
    src_cols = ["timestamp"] + [f"{s}[{i}].{f}" for i in range(NUM_LEVELS) for s in ("asks", "bids")
                                for f in ("price", "amount")]
    raw = pl.read_csv(path, columns=src_cols, infer_schema_length=10000)
    book = (
        raw.with_row_index("_row")
        .with_columns((pl.col("timestamp") // 1_000_000).alias("sec"))
        .sort(["timestamp", "_row"])
        .group_by("sec", maintain_order=True).last()
    )
    grid = pl.DataFrame({"sec": np.arange(book["sec"].min(), book["sec"].max() + 1, dtype=np.int64)})
    df = grid.join(book, on="sec", how="left").fill_null(strategy="forward")
    df = df.select([pl.col("sec").cast(pl.Float64).alias("timestamp"), *canonical_select()]).drop_nulls()
    # Drop seconds whose book is crossed or one-sided (should not occur; Tardis removes crossed levels)
    return df.filter(pl.col("ask_price_1") > pl.col("bid_price_1"))


def rolling_zscore(df: pl.DataFrame, cols) -> pl.DataFrame:
    exprs = []
    for col in cols:
        mean = pl.col(col).rolling_mean(window_size=ROLLING_WINDOW, min_samples=MIN_SAMPLES)
        std = pl.col(col).rolling_std(window_size=ROLLING_WINDOW, min_samples=MIN_SAMPLES)
        exprs.append(pl.when(std > 1e-12).then(((pl.col(col) - mean) / std).clip(-CLIP, CLIP))
                     .otherwise(pl.lit(0.0)).alias(col))
    return df.with_columns(exprs)


def process_day(coin: str, date: str, path: Path) -> tuple[pl.DataFrame, dict]:
    df = resample_1s(path)
    n_sec = len(df)
    df = compute_mid_price(df)
    mid_moves = float((df["mid_price"].diff().fill_null(0) != 0).mean())
    for k in K_LIST:
        df = compute_smoothed_returns(df, k=k)
    df = extract_all_microstructure_features(df, num_levels=NUM_LEVELS)
    feature_cols = [c for c in df.columns if c not in EXCLUDE_FROM_NORM]
    df = rolling_zscore(df, feature_cols)
    df = df.slice(ROLLING_WINDOW).filter(pl.col(f"return_{max(K_LIST)}").is_not_nan())
    df = df.drop_nulls(subset=feature_cols + RETURN_COLS)
    df = df.with_columns([pl.col(c).cast(pl.Float32) for c in feature_cols])
    df = df.with_columns(pl.lit(coin).alias("stock"), pl.lit(split_of(date)).alias("split"),
                         pl.lit(f"{coin}_{date}").alias("segment"))
    info = {"seconds": n_sec, "rows": len(df), "mid_move_share_1s": round(mid_moves, 4),
            "mid_mean": float(df["mid_price"].mean())}
    return df, info


def label_coin(df: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    meta = {}
    train = df.filter(pl.col("split") == "train")
    for k in K_LIST:
        col = f"return_{k}"
        q_down, q_up = train[col].quantile(Q_DOWN), train[col].quantile(Q_UP)
        df = df.with_columns(pl.when(pl.col(col) > q_up).then(1).when(pl.col(col) < q_down).then(-1)
                             .otherwise(0).cast(pl.Int8).alias(f"label_k{k}"))
        meta[f"k{k}"] = {"q_down": q_down, "q_up": q_up}
    return df.with_columns(pl.col(f"label_k{DEFAULT_K}").alias("label")), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="BTCUSDT,ETHUSDT")
    args = ap.parse_args()

    parts, meta = [], {}
    for coin in args.coins.split(","):
        files = sorted(RAW.glob(f"{coin}_*.csv.gz"))
        days, meta[coin] = [], {"days": {}}
        for f in files:
            date = re.search(r"_(\d{4}-\d{2}-\d{2})\.csv\.gz$", f.name).group(1)
            df, info = process_day(coin, date, f)
            meta[coin]["days"][date] = info
            print(f"  {coin} {date} [{split_of(date):5s}] {info['rows']:>6,} rows | "
                  f"mid moves in {100 * info['mid_move_share_1s']:.1f}% of seconds | mid {info['mid_mean']:,.0f}")
            days.append(df)
        coin_df, meta[coin]["labels"] = label_coin(pl.concat(days, how="vertical"))
        for s in ("train", "val", "test"):
            part = coin_df.filter(pl.col("split") == s)
            if part.is_empty():
                print(f"  -> {coin} {s:5s} (no days yet)")
                continue
            shares = "  ".join(f"k{k}:" + "/".join(f"{part[f'label_k{k}'].eq(c).mean():.2f}" for c in (-1, 0, 1))
                               for k in K_LIST)
            print(f"  -> {coin} {s:5s} {len(part):>9,} rows | D/S/U {shares}")
        parts.append(coin_df)

    final = pl.concat(parts, how="vertical")
    final.write_parquet(OUT)
    config = {"source": "tardis.dev binance-futures book_snapshot_25, first day of each month",
              "sampling": "1 second, last state", "num_levels": NUM_LEVELS, "k_list": K_LIST,
              "default_k": DEFAULT_K, "normalization": "rolling_zscore within day", "window": ROLLING_WINDOW,
              "splits": {"train": "< 2026-01-01", "val": "2026-01-01..2026-06-30", "test": ">= 2026-07-01"},
              "label_quantiles_train_fit": [Q_DOWN, Q_UP], "coins": meta}
    (REPO / "src/data/crypto_sequential_config.json").write_text(json.dumps(config, indent=2))
    print(f"\n  Saved {len(final):,} rows, {len(final.columns)} columns to {OUT}")


if __name__ == "__main__":
    main()
