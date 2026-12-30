# Validation results

On the dev set (used to select the configuration), the strategy has 575 trades, a total of 115.23R, and an R-to-maximum-drawdown ratio of 5.65. On the validation set (2025 to 8 October 2026, labelled "test" in the code) there are 380 trades with a total of 78.61R, about 0.207R per trade. The trading parameters were locked on the dev set only. The blend of the direction models was selected on the validation set, so the validation result may be optimistic; the blend that ranked first on the dev set gave 0.170R per trade there over 395 trades. On the later test period (8 October to 16 December 2026) the strategy earned about 0.078R per trade after fees and funding over 66 trades, which is positive but too few trades to confirm an edge.

The configuration is locked. Many variants (a trade-stacking gate, a TP/SL grid, partial take profit, early warning, a different weighting half-life) were tried and none was adopted. Removing the limit of open trades gave more total R but about twice the maximum open risk, so the limit was kept.

In the first part of the test period, from 8 October to 28 November 2026, the backtest took 42 trades totalling -6.71R. This is a stretch of data where the model was weak.

Past results do not guarantee future results. The system runs as paper trading and does not use real money.

Against simple momentum and logistic regression rules the model did better on average on the validation set, but the 95% confidence interval of the difference contains zero, so the advantage over momentum is not statistically significant.

Backtest results include trading fees, but not slippage beyond the 1-minute fill assumption and not funding payments.
