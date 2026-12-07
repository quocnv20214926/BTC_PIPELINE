# Validation results

On the dev set (used to select the configuration), the strategy has 571 trades, a total of 119.69R, and an R-to-maximum-drawdown ratio of 5.20. On the test set (2025 to October 2026) there are 376 trades with a total of 80.45R, about 0.214R per trade. The trading parameters were locked on the dev set only, but the blend of the direction models was chosen after seeing test results, so the clean out-of-sample estimate is lower: 0.180R per trade over 390 trades.

The configuration is locked. Many variants (a trade-stacking gate, a TP/SL grid, partial take profit, early warning, a different weighting half-life) were tried and none was adopted. Removing the limit of open trades gave more total R but about twice the maximum open risk, so the limit was kept.

In the period from 8 October to 28 November 2026 the backtest took 42 trades totalling -6.0R. This is a stretch of data where the model was weak.

Past results do not guarantee future results. The system runs as paper trading and does not use real money.

Against simple momentum and logistic regression rules the model did better on average on the test set, but the 95% confidence interval of the difference contains zero, so the advantage over momentum is not statistically significant.

Backtest results include trading fees, but not slippage beyond the 1-minute fill assumption and not funding payments.
