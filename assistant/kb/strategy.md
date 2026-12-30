# Strategy

The touch_direction_h1_v2 strategy trades BTC on the 1-hour timeframe. Every hour the model estimates two things: the probability that price touches a ±b barrier within the next few hours (the touch model) and a direction score for whether price is more likely to touch the upper or the lower barrier first (the direction model).

Entry conditions: the touch probability must be in the top 20% of the last 14 days, and the direction edge must be in the top 10% of the last 90 days, balanced between the long and short sides.

The direction model is a 50% XGBoost and 50% LSTM average, trained with 5 random seeds. Feature explanations are only available for XGBoost; the LSTM cannot be decomposed.

Take profit (TP) and stop loss (SL) are set symmetrically at a 1:1 ratio around the barrier b, where b = the 168-hour EWM volatility times the square root of 8, clipped to the range 1% to 5%. A trade is held for at most 8 hours.

Orders are entered as limit orders placed slightly back from the closing price and wait for up to 10 minutes; if filled, the maker fee of 0.02% applies and the exit is a taker order at 0.05%. At most 5 trades can be open at once, with at least 1 hour between entries.

Each trade risks 1% of the account (compounded). Results are measured in R, where 1R is the loss when the SL is hit.

Long and short signals balance over the whole validation period but not within a market regime: in many months almost all signals have the same side, so the open trades can all point in one direction. The direction score behaves much like price momentum.

How to read an hourly signal: at each hourly close a signal is given only if the touch filter passes (touch probability at or above its threshold) and then the direction filter passes (direction score at or above the threshold of the leaning side). A signal may still be skipped, for example when five trades are already open.
