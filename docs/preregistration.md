# Pre-registration: experiment grid v1

Written 2026-12-01, **before** the grid was run. Specification fingerprint: `374cba88a8cf`
(`python -m research.run_grid --print-spec-hash` must print this value; the results file stores
the hash it was produced with).

## 1. Question
Can simple, point-in-time-safe features on dollar bars predict the direction of triple-barrier
outcomes for BTCUSDT and ETHUSDT well enough to earn a positive return **after realistic costs**?

## 2. Data
Binance spot trades, 2025-09-26 to 2025-11-25, turned into dollar bars by
`ingestion/binance_history.py` (threshold = trailing 14-day mean dollar volume / 100 bars per day,
past data only). Features: `features/bar_features.py` (fractional-diff d=0.4, threshold 1e-3).
`known_time` in this data is modeled (bar end + 250 ms), not observed.

## 3. Fixed in advance (not tuned)
Volatility span 20 bars; symmetric barriers; LightGBM parameters as in `LGB_PARAMS`; purged
5-fold CV with embargo equal to the horizon; training only on barrier touches, weighted by
label uniqueness; trade only when the predicted probability is at least 0.03 from 0.5; one
position at a time; 20 shifted-label null runs per cell; seed 0.

## 4. The grid
Horizon in {10, 20, 40} bars x barrier width in {2, 3, 4} x volatility units, for each of two
symbols: **18 cells = 18 trials**. Every cell counts. Nothing is dropped from the report.

## 5. Costs
Primary (all decisions): 10 bp fee + 2 bp slippage per side = 24 bp round trip.
Sensitivity (reported, **never used to select or promote**): 2 bp + 1 bp per side = 6 bp.

## 6. Success criteria
A cell passes only if it satisfies every gate in `research/promotion.py` (defaults): at least
300 trades; AUC p <= 0.05 and gross-edge p <= 0.05 against the shifted-label null; positive mean
return after primary costs; Deflated Sharpe >= 0.95 with N = 18 and the variance of Sharpe ratios
across all 18 cells; maximum drawdown <= 0.30 (log units); null control AUC within [0.45, 0.55].
Multiple testing is handled through the Deflated Sharpe; p-values are not Bonferroni-corrected.

## 7. Reporting plan
Report all 18 cells (`results.md`), including failures. If no cell passes, the finding is "no
detectable cost-adjusted edge in this setup". If cells pass, they are **candidates for forward
testing on live data only**, not claims of profitability.

## 8. Disclosures (prior looks and limits)
- The cell horizon 10 / width 3 was already run on this data as a baseline (BTCUSDT: AUC 0.510,
  net -24.5 bp per trade; ETHUSDT: AUC 0.460, net -23.3 bp). Neither passed. It stays in the grid.
- The same dataset was used to debug the pipeline, a mild contamination of any "out-of-sample"
  claim.
- Single two-month window, one market regime; overlapping labels reduce the effective sample;
  flat cost model with no order-book impact; no L2 data.

## 9. Deviations
Any change to the grid, features, model, costs or gates is a new version (`v2`) with its own
file and fingerprint. Results of v1 are kept and still reported.

## 10. How to run
`python -m research.run_grid` writes `data/runs/grid-prereg-v1/results.{json,md}`. It refuses a
second run unless `--allow-rerun` is passed, and that run must then be labelled as a deviation.