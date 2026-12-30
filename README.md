# Does DeepLOB Really Beat a Tuned MLP?

Code for the paper *"Does DeepLOB Really Beat a Tuned MLP? A leak-free comparison of deep limit
order book models across tick-size regimes"* (Sunoj Ragiri, 2026).

We compare a tuned MLP, an LSTM, DeepLOB and a Transformer on mid-price direction forecasting
(3 classes, horizon k = 20 events) under identical inputs (60 features, T = 100 events),
identical training budgets and a leak-free evaluation protocol, separately for small-tick stocks,
large-tick stocks and crypto futures.

**Main result.** DeepLOB beats the tuned MLP on large-tick stocks (MSFT, INTC) but not on
small-tick stocks (AAPL, AMZN, GOOG) or on BTC/ETH perpetual futures. The gain comes from
DeepLOB's convolutions across price levels.

| Test macro-F1 (main split) | Small tick | Large tick | Crypto (out of time) |
|---|---|---|---|
| Logistic regression (last event) | 0.411 | 0.388 | 0.382 |
| Tuned MLP | 0.410 | 0.389 | 0.481 |
| LSTM | 0.423 | 0.414 | 0.496 |
| DeepLOB | 0.417 | **0.449** | 0.483 |
| Transformer (last token) | **0.433** | **0.459** | **0.497** |
| DeepLOB − MLP, 95% CI | +0.007 [−0.002, +0.015] | **+0.060 [+0.051, +0.069]** | +0.002 [−0.001, +0.005] |

Means over 3 seeds where available; CIs from a paired moving-block bootstrap.

---

## Repository layout

```
src/data/        loader.py (LOBSTER CSV → Polars), targets.py (smoothed returns, labels),
                 dataset.py (segment-confined windows, leak protocols), augmentation.py
src/features/    microstructure.py (micro-price, queue imbalance, OFI, spread, depth decay, VWAP)
src/models/      deeplob.py (DeepLOB, MLP, LSTM, Transformer, TransLOB, Patch Transformer),
                 lightning_module.py, loss.py, pretrain.py (masked patch pretraining)

prepare_sequential_lobster.py    LOBSTER CSVs → leak-free parquet (main split)
prepare_walkforward_lobster.py   main parquet → 3 walk-forward folds
prepare_sequential_crypto.py     Tardis snapshots → 1-second crypto parquet (split by date)
train.py / pretrain.py           train one model / masked self-supervised pretraining
baseline_linear.py               majority class + logistic regression on the last event
evaluate_sequential.py           evaluate a checkpoint on the test split (+ per-window predictions)
bootstrap_ci.py, ablation_ci.py  paired moving-block bootstrap confidence intervals
summarize_results.py             mean ± std tables from reports/results.jsonl
run_*.sh                         one script per experiment (see below)
tests/                           unit tests (pytest)
```

## Setup

Python 3.10 or newer. The results in the paper were produced with Python 3.14, PyTorch 2.15,
PyTorch Lightning 2.6, Polars 2.1 on an Apple M5 laptop (MPS backend); CUDA and CPU also work.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q
```

The run scripts call `.venv/bin/python`; set `PYTHON=/path/to/python` to use another interpreter.
They use macOS `caffeinate` in the usage examples only; on Linux just drop it.

## Data

**LOBSTER (main data).** Download the free sample files (10 levels, 21 June 2012) for AAPL,
AMZN, GOOG, MSFT and INTC from <https://lobsterdata.com/info/DataSamples.php> and save them as

```
src/data/LOBSTER_{AAPL,AMZN,GOOG,MSFT,INTC}_orderbook.csv
src/data/LOBSTER_{AAPL,AMZN,GOOG,MSFT,INTC}_message.csv
```

**Crypto (out-of-time test).** `./download_tardis.sh` fetches the free first-day-of-month
`book_snapshot_25` files for Binance BTCUSDT and ETHUSDT perpetuals (Jan 2025 – Dec 2026) from
Tardis.dev into `data/raw/tardis/` (about 5 GB).

Data, checkpoints and reports are not part of the repository (see `.gitignore`).

## Leak-free protocol

All experiments use the same pipeline (`prepare_sequential_lobster.py`, `src/data/dataset.py`):

1. 60 features per event: 40 book columns + 20 microstructure features; the raw mid-price is not an input.
2. Causal rolling z-score per stock (previous 1000 events only); warm-up dropped.
3. Per-stock chronological split 70/15/15 with 100 events purged at each boundary.
4. Labels: smoothed forward return over k events, 33/66% quantiles fitted on the training split only.
5. Windows of T = 100 events that never cross a stock or split boundary.
6. Model selection on validation macro-F1; the test split is evaluated once (raw argmax).
7. Paired moving-block bootstrap (blocks of 1000 windows, B = 2000) on identical test windows.

## Reproducing the paper

Run the steps in order. Every run appends a record to `reports/results.jsonl` and, with
`--save_preds`, writes per-window test predictions to `reports/preds/`.

| Paper result | Command |
|---|---|
| Build the main dataset | `.venv/bin/python prepare_sequential_lobster.py` |
| Small-tick benchmark (appendix) | `./run_benchmark.sh 20 AAPL,AMZN,GOOG` and `.venv/bin/python baseline_linear.py --k 20 --stocks AAPL,AMZN,GOOG` |
| **Tick-regime comparison** (MLP tuning, small/large tick, 3 seeds) | `./run_tick_study.sh` |
| **Walk-forward cross-validation** (3 folds) | `.venv/bin/python prepare_walkforward_lobster.py`, then `./run_walkforward.sh` |
| **Ablation** (DeepLOB components, book-only inputs, T = 10/50) | `./run_ablation.sh` |
| **Evaluation leakage** (protocols L1, L2) and label-noise check | `./run_leakage_ablation.sh`, `.venv/bin/python label_noise_analysis.py` |
| **Masked pretraining and label efficiency** | `./run_label_efficiency.sh`, then `./run_robustness.sh` and `./run_rq5.sh` |
| **Crypto out-of-time test** and its leakage control | `./download_tardis.sh`, `./run_crypto.sh`, `./run_crypto_control.sh` |
| Predictions for runs without saved ones | `./export_predictions.sh` |

Confidence intervals and summary tables:

```bash
# tick-regime comparison (small tick, large tick, crypto)
.venv/bin/python bootstrap_ci.py --tag AAPLAMZNGOOG
.venv/bin/python bootstrap_ci.py --tag MSFTINTC
.venv/bin/python bootstrap_ci.py --tag BTCUSDTETHUSDT
# walk-forward folds
for t in AAPLAMZNGOOG MSFTINTC; do for f in 0 1 2; do
  .venv/bin/python bootstrap_ci.py --tag $t-wf$f --out reports/bootstrap_ci_$t-wf$f.md; done; done
# ablation
.venv/bin/python ablation_ci.py
# mean ± std over seeds, optionally with validation scores (leakage study)
.venv/bin/python summarize_results.py --filter leak --show_val
```

Training one model on one regime takes roughly 5–7 minutes per epoch on an Apple M5 laptop;
the full set of experiments takes several days of compute.

To train or evaluate a single model directly:

```bash
.venv/bin/python train.py --model_type deeplob --dataset_type parquet \
  --file_path src/data/LOBSTER_sequential.parquet --k 20 --stocks MSFT,INTC \
  --epochs 15 --lr 1e-4 --batch_size 256 --loss_type weighted_ce --weight_decay 0.01 --seed 0
.venv/bin/python evaluate_sequential.py --checkpoint checkpoints/<file>.ckpt --k 20 \
  --stocks MSFT,INTC --split test --save_preds reports/preds
```

## Citation

```bibtex
@misc{ragiri2026deeplob,
  title  = {Does DeepLOB Really Beat a Tuned MLP? A Leak-Free Comparison of Deep Limit Order
            Book Models across Tick-Size Regimes},
  author = {Ragiri, Sunoj},
  year   = {2026},
  note   = {Submitted to QRD 2027, IIT Bombay}
}
```

## License

MIT, see [LICENSE](LICENSE). The LOBSTER and Tardis.dev data are subject to their providers' terms.
