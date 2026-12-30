# Summary of improvement experiments on touch_direction_h1_v2 (2026-11-29)

Note: all figures below were measured on 2026-11-29 with the holding limit of that time, 9 h; it is 8 h since 2026-12-29.

Background: after the most recent 42 trades lost (−6.0R, roughly Oct–Nov 2026, BTC down ~30% in one month), improvement directions were tried on the locked configuration `artifacts/1h_strategy_v2/config_locked.json` (touch_top 0.2, dir_top 0.1, limit_pullback, 5 trades, 1h apart, TP = SL = b, b = clip(σ_EWM168·√8, 1%, 5%), held for at most 9h).
Reproduced reference figures for the original configuration: dev (2022–2024) 571 trades / 119.69R, drawdown 23.0, R/drawdown 5.2; test (2025 → 2026-10-08) 376 trades / 80.45R, drawdown 9.5, R/drawdown 8.5; the 42 new trades −6.0R.

**Overall conclusion: no experiment beat the original configuration. Keep the locked configuration unchanged; continue validating with paper trading from Nov 2026.**
Rules used: select parameters on dev, lock them, and only then look at test; 5 seeds, report the worst seed. Later criteria (set by the user): total R, drawdown, R/drawdown (a high trade count is not required), at least 70 trades/year.

## 1. Stacked-entry gate, selected by walk-forward
- Only filters stacked entries (at least 1 same-direction trade already open). 22 fixed rules + a logistic branch; at the start of each quarter from 2023Q1, the best rule on data before that quarter is selected.
- The WF rule reverts to "base" (no filter) by itself from 2024Q2 → no fixed rule is more robust than "always stack".
- Logit WF: R/trade rises (0.231 → 0.250), but only because ~20% of trades are dropped; total R falls (177.6 → 141.8), R/drawdown on the worst seed 9.26 → 6.45; test 80.5R → 73.8R.
- Conclusion: no improvement, no gate locked.

## 2. TP/SL grid by b — FLAWED DESIGN, DO NOT USE THE RESULTS
- The touch and direction models are trained with symmetric ±b labels, so TP:SL must always be 1:1; a TP/SL grid other than 1:1 on the old signals is not a valid test.
- The figures (cell 1.5b/0.75b: test R/trade 0.194 → 0.263 but drawdown 9.5 → 21.5R, the 42 new trades −6.0R → −10.5R) are recorded only to avoid re-running them. The correct approach is to change b at the label level and retrain (sections 3 and 4).

## 3. V3: fast σ, vol_span 48 hours (full walk-forward retrain, 5 seeds)
- Dev: mean seed R/trade 0.196 → 0.102; mean total R 112.7 → 55.5; drawdown 17.7 → 21.7. 3 of 5 seeds do not reach the trades/year minimum.
- Cause: b hits the 1% floor more often (2023: 29.5% → 44.9%); AUC is almost unchanged.
- No improvement; test not run.

## 4. V1: b_mult 1.25, b floor 1.25%
- Dev: mean R/trade 0.196 → 0.153; mean total R 112.7 → 85.0; drawdown 17.7 → 22.2.
- Mechanism: trades ending by the 9h timeout rise from 29.6% to 46.4%; the TP/(TP+SL) ratio is unchanged (70% vs 71%) → R is lost because a larger b leaves price less time to reach the target within 9h, not because direction is worse.
- No improvement; test not run. (V2, b_mult 1.5, is expected to have even more timeouts and was not run.)

## 5. Partial take-profit (50% at 1b, 50% at 2b; SL for the second half → breakeven / +0.1b / +0.25b, or keep −1b)
- Dev: the split cells beat the original by ~+0.02 R/trade, but only the original cell reaches ≥150 trades/year on every seed.
- Test: all 4 split cells are worse than the original (total R 80.5 → 67.5–74.2; R/drawdown 8.5 → 5.9–6.3); the 42 new trades are −10 to −11R versus −6R.
- Consistent with theory: after +1b, the probability of touching +2b before returning to the entry price is ≈ 50%, so the runner half adds almost no expected R. No improvement.

## 6. Early-warning detector (pause new entries when indicators turn bad)
- Indicators are updated daily at 00:00 UTC, using only information already known: I1 = rolling direction AUC (14/30/60 days, stop when < 0.50/0.53/0.55); I2 = mean R of the last N=20/30/40 trades of the shadow trade book (stop when ≤ −0.1/0/+0.1). 18 cells + the original, each with ≥70 trades per dev year.
- The best cell on dev is the original cell itself (no blocking). Most cells wrongly block still-positive trades (R/trade of blocked trades 0.1–0.3), cutting test total R from 80.5R to 16–67R.
- The warning arrives late: AUC30d is only < 0.5 from ~Oct 24, R30 only turns negative from Nov 7; none of the 42 new trades (−6.0R) is blocked.
- Cell I2 R40≤−0.1 edges out the original on test (81.6R vs 80.5R, R/drawdown 8.59 vs 8.47) but is worse on dev (mean-seed R/drawdown 5.66 vs 6.66) → picking it after seeing test would be cherry-picking, so it is not used.
- No improvement.

## 7. Half-life of the time weighting in the touch model (540 → 270, 180 days), dev only
| | mean-seed R/DD | worst-seed R/DD | mean total R | mean drawdown | R/trade |
|---|---|---|---|---|---|
| Original 540 | 6.66 | 5.38 | 112.7 | 17.7 | 0.196 |
| H270 | 4.72 | 4.09 | 103.6 | 22.0 | 0.183 |
| H180 | 5.36 | 4.42 | 108.3 | 20.4 | 0.189 |
- Both are worse than the original on dev (R/DD down 29% and 20%); by year they are nearly level with the original, and the loss is mainly in drawdown. Test not run (proposed rule: test must be better AND dev R/DD must not fall by more than 10–15%; both violate the dev threshold). Test has ~376 trades, so the standard error of R/trade is ~0.05, and selecting on test invites cherry-picking.
- The opposite direction (a longer half-life, e.g. 1080) has not been tried.

## Side observations
- Quarterly direction AUC of the original configuration: Q3 is the lowest or close to lowest in 4 of 5 years (mean Q1 0.601, Q2 0.580, Q3 0.552, Q4 0.572), but quarterly R/trade is not consistent; the seasonality hypothesis has not been tested. 2026Q4 direction AUC is 0.484 on ~381 samples.
- The 42 most recent trades show a real directional weakness, but it may be temporary; there is no evidence that the current b is wrong.
- Remaining direction (needs a new design): a gate based on the market regime (high volatility) rather than on recent results.

## Experiment code and artifacts (kept)
The consolidation originally planned to delete the experiment scripts, but they were **kept** as the reproducible evidence behind the findings above: `model_training/exp_stack_gate.py`, `exp_tpsl_grid.py`, `exp_b_variant.py`, `exp_partial_tp.py`, `exp_early_warning.py` (results in `artifacts/1h_strategy_v2/exp_*`). Only the large retrain caches `artifacts/1h_strategy_v2_{vol48, b125, h270, h180}` are disposable. The locked configuration, the V0 fold cache and `exp_exec_variants.py` are required by every experiment and must not be removed.
