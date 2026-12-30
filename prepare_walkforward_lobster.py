"""
Walk-forward (expanding-window) cross-validation folds from the leak-free LOBSTER parquet.

Each stock's day (the rows of LOBSTER_sequential.parquet, in time order) is cut into N_BLOCKS
equal blocks. Fold f (f = 0..N_FOLDS-1) uses
    train = blocks 0 .. f+2,  val = block f+3,  test = block f+4
so every fold trains on the past and tests on the block right after its validation block; the
last fold is close to the main 70/15/15 split. Per fold and stock:
  * labels label_k{k} are refit from return_{k} with 33/66% quantiles of the fold's TRAIN rows;
  * the last PURGE rows of train and of val are dropped, so no label looks into the next split;
  * rows after the test block are dropped;
  * a `segment` column marks the contiguous runs of the source parquet (its own purge gaps), so
    windows never cross those gaps (segment_end_indices confines windows to (segment, split)).
Features are untouched: the rolling z-score is causal, so it is valid for any split.

Output: src/data/LOBSTER_wf{f}.parquet (same columns as the source + `segment`).
Usage:  .venv/bin/python prepare_walkforward_lobster.py
"""

import json

import numpy as np
import polars as pl

SRC = "src/data/LOBSTER_sequential.parquet"
OUT = "src/data/LOBSTER_wf{f}.parquet"
N_BLOCKS, N_FOLDS = 7, 3
K_LIST = [5, 10, 20, 50, 100]
Q_DOWN, Q_UP = 0.33, 0.66
PURGE = 100
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def fold_frame(df: pl.DataFrame, f: int, meta: dict) -> pl.DataFrame:
    parts = []
    for stock in df["stock"].unique(maintain_order=True):
        s = df.filter(pl.col("stock") == stock)
        # source order is train, val, test per stock; each source split is one gap-free run
        s = s.with_columns((pl.lit(stock) + "_" + pl.col("split")).alias("segment"))
        n = len(s)
        b = np.linspace(0, n, N_BLOCKS + 1).astype(int)
        tr_end, va_end, te_end = b[f + 3], b[f + 4], b[f + 5]
        idx = np.arange(n)
        split = np.where(idx < tr_end, "train", np.where(idx < va_end, "val", "test"))
        keep = (idx < te_end) & ~((idx >= tr_end - PURGE) & (idx < tr_end)) & ~((idx >= va_end - PURGE) & (idx < va_end))
        s = s.with_columns(pl.Series("split", split))
        m = {"rows": {}, "quantiles": {}}
        for k in K_LIST:
            r = s[f"return_{k}"]
            q_down, q_up = r[: tr_end - PURGE].quantile(Q_DOWN), r[: tr_end - PURGE].quantile(Q_UP)
            s = s.with_columns(
                pl.when(pl.col(f"return_{k}") > q_up).then(1).when(pl.col(f"return_{k}") < q_down).then(-1)
                .otherwise(0).cast(pl.Int8).alias(f"label_k{k}"))
            m["quantiles"][f"k{k}"] = [q_down, q_up]
        s = s.filter(pl.Series(keep)).with_columns(pl.col("label_k20").alias("label"))
        for sp in SPLIT_ORDER:
            part = s.filter(pl.col("split") == sp)
            m["rows"][sp] = len(part)
            m.setdefault("k20_DSU", {})[sp] = [round(part["label_k20"].eq(c).mean(), 3) for c in (-1, 0, 1)]
        meta[stock] = m
        parts.append(s)
    return pl.concat(parts, how="vertical")


def main():
    df = pl.read_parquet(SRC)
    order = df["split"].replace_strict(SPLIT_ORDER).to_numpy()
    for stock in df["stock"].unique(maintain_order=True):  # source must be train, val, test per stock
        o = order[(df["stock"] == stock).to_numpy()]
        assert np.all(np.diff(o) >= 0), stock
    config = {"source": SRC, "n_blocks": N_BLOCKS, "n_folds": N_FOLDS, "purge": PURGE, "folds": {}}
    for f in range(N_FOLDS):
        meta = {}
        out = fold_frame(df, f, meta)
        out.write_parquet(OUT.format(f=f))
        config["folds"][f] = meta
        print(f"fold {f}: {len(out):,} rows -> {OUT.format(f=f)}")
        for st, m in meta.items():
            print(f"   {st}: rows {m['rows']}  k20 D/S/U test {m['k20_DSU']['test']}")
    with open("src/data/walkforward_config.json", "w") as fh:
        json.dump(config, fh, indent=1)


if __name__ == "__main__":
    main()
