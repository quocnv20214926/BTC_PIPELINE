"""BTCUSDT market data collection and processing package.

The pipeline receives data from Binance, normalizes it into immutable events, stores it in
PostgreSQL, then builds feature windows and publishes notifications through Kafka.
"""
