# Grid results (spec 374cba88a8cf, 18 trials)

Cells passing every gate: none

| symbol | horizon | width | trades | AUC | gross bp | net bp | p_gross | DSR | net bp @ low cost | gates |
|---|---|---|---|---|---|---|---|---|---|---|
| BTCUSDT | 10 | 2 | 1038 | 0.510 | -0.3 | -24.3 | 0.619 | 0.000 | -6.3 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| BTCUSDT | 10 | 3 | 782 | 0.510 | -0.5 | -24.5 | 0.619 | 0.000 | -6.5 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| BTCUSDT | 10 | 4 | 673 | 0.505 | -2.0 | -26.0 | 0.619 | 0.000 | -8.0 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| BTCUSDT | 20 | 2 | 890 | 0.508 | -1.1 | -25.1 | 0.667 | 0.000 | -7.1 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| BTCUSDT | 20 | 3 | 575 | 0.518 | +2.3 | -21.7 | 0.429 | 0.000 | -3.7 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| BTCUSDT | 20 | 4 | 428 | 0.508 | -3.1 | -27.1 | 0.857 | 0.000 | -9.1 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| BTCUSDT | 40 | 2 | 868 | 0.500 | -0.8 | -24.8 | 0.476 | 0.000 | -6.8 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| BTCUSDT | 40 | 3 | 504 | 0.506 | -1.5 | -25.5 | 0.619 | 0.000 | -7.5 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| BTCUSDT | 40 | 4 | 332 | 0.511 | +5.5 | -18.5 | 0.333 | 0.000 | -0.5 | fail: gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| ETHUSDT | 10 | 2 | 969 | 0.505 | +4.9 | -19.1 | 0.190 | 0.000 | -1.1 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| ETHUSDT | 10 | 3 | 740 | 0.460 | +0.7 | -23.3 | 0.524 | 0.000 | -5.3 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| ETHUSDT | 10 | 4 | 646 | 0.444 | -0.4 | -24.4 | 0.762 | 0.000 | -6.4 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| ETHUSDT | 20 | 2 | 820 | 0.513 | +5.8 | -18.2 | 0.286 | 0.000 | -0.2 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| ETHUSDT | 20 | 3 | 552 | 0.488 | +2.0 | -22.0 | 0.667 | 0.000 | -4.0 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| ETHUSDT | 20 | 4 | 409 | 0.456 | -2.5 | -26.5 | 0.714 | 0.000 | -8.5 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| ETHUSDT | 40 | 2 | 806 | 0.511 | +2.9 | -21.1 | 0.524 | 0.000 | -3.1 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| ETHUSDT | 40 | 3 | 467 | 0.479 | +0.4 | -23.6 | 0.571 | 0.000 | -5.6 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |
| ETHUSDT | 40 | 4 | 320 | 0.475 | +11.5 | -12.5 | 0.286 | 0.000 | +5.5 | fail: auc_beats_null, gross_edge_beats_null, net_edge_positive_bp, deflated_sharpe, drawdown_ok |


# Findings: pre-registered grid v1 (spec 374cba88a8cf)

Run once on 2026-12-01 after the pre-registration commit `c707ec5`. Full table:
`grid-v1-results.md`. All 18 cells are reported.

## Result
**No cell passed the gates.** No detectable cost-adjusted edge in this setup.

| Measure | Result |
|---|---|
| Cells passing every gate | 0 of 18 |
| Net return per trade at 24 bp round trip | negative in all 18 (best -12.5 bp, worst -27.1 bp) |
| Gross return per trade (before costs) | -3.1 to +11.5 bp; mean +1.3 bp (BTC -0.2, ETH +2.8) |
| Cells with gross-edge p <= 0.05 vs shifted-label null | 0 (lowest p = 0.19; chance alone predicts ~0.9) |
| AUC range | 0.444 to 0.518; 6 of 18 below 0.5 |
| Best gross edge vs cost | +11.5 bp covers 48% of the 24 bp cost |
| Cheap-cost sensitivity (6 bp), net > 0 | 1 of 18 (ETH h=40, w=4: +5.5 bp), see below |

## Reading
- **Costs are not the main problem; the signal is.** Gross edge is statistically
  indistinguishable from zero in every cell. Cheaper fees would not rescue it.
- **One cell cleared the AUC null alone** (BTC h=40, w=4, AUC 0.511). With 18 trials, about one
  such result is expected by chance. Its gross edge (+5.5 bp, p = 0.33) and net return (-18.5 bp)
  did not follow.
- **The only positive low-cost cell is not evidence.** ETH h=40, w=4 has the fewest trades (320),
  an AUC below chance (0.475) and p_gross = 0.29. The pre-registration forbids selecting on the
  sensitivity column, and this cell shows why: it is what noise looks like in a wide-barrier,
  low-trade-count corner.
- **ETH AUCs below 0.5 in wide-barrier cells (0.44-0.48)** suggest patterns that fail to
  generalise across folds, possibly regime changes inside the window. This is a hypothesis, not a
  finding, and the sign must not be flipped after the fact.

## What this does not show
It does not show that markets are unpredictable. It shows that these features, this model class,
these horizons and this cost model found nothing in two months of BTC and ETH data. A different
information set (order-book microstructure, cross-asset or funding data), a longer window, or
cheaper execution would be new hypotheses and need a new pre-registration (v2) with a larger
trial count.

## Limits
One two-month window; overlapping labels (effective sample far below trade counts); flat cost
model; p-values resolved to 1/21 with 20 null runs; Deflated Sharpe uses all 18 trials.