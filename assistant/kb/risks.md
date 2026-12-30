# Risks and limitations

The strategy can lose many trades in a row; a losing streak is normal even with a backtest win rate of about 61% on the validation period. The edge comes from the selected probability of touching the barrier and from low fees thanks to maker orders, not from guessing every trade correctly.

Model risk: the market changes regime and the learned relationships weaken. Execution risk: limit orders may not fill, slippage may occur, the exchange may fail, or data may be missing.

This assistant does not give investment advice, does not predict prices and does not promise profits. You should not put all of your capital into a single strategy.

The feature explanation is an association inside the model, not a causal relationship with the market.

The system does not know your own positions, finances or risk tolerance. The stop loss and take profit it reports belong to its own paper trades, set when they were opened; they are not a recommendation for a position you opened yourself.

A falling or rising BTC price by itself is not a signal. The system only acts when both the touch filter and the direction filter pass at an hourly close, and most hours have no signal.

The system does not place real orders, hold anyone's funds or manage leverage. It is shared by all users and shows the same signals and paper trades to everyone.

Drawdowns happen: in the backtest from 2025 to October 2026 the maximum drawdown was 9.5R, about 9.25% of equity, and the third quarter of 2025 was negative. Future drawdowns can be larger.
