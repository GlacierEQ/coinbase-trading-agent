# Changelog — coinbase-trading-agent (Aurum)

## [0.2.0] - 2026-11-24

### Added
- `strategy.py`: `EMATrendStrategy`, `RSIMeanReversionStrategy`, `DonchianBreakoutStrategy`,
  and a regime-weighted `EnsembleStrategy` with `default_ensemble()`; confidence clamped to
  `[0, 1]` and dampened by regime and volatility.
- `risk.py`: `RiskManager` with fixed-fractional / ATR / capped-Kelly sizing, per-position
  notional cap, cash-aware scaling (fee + slippage), UTC daily-loss breaker, sticky
  max-drawdown breaker, and a durable kill switch (`trip`/`clear_kill_switch`).
  `state_dir=None` is ephemeral and touches nothing on disk.
- `portfolio.py`: `Position`, `Fill`, `Portfolio` with weighted average cost, realized PnL
  accumulation, mark-to-market equity, and `to_dict`/`from_dict`.
- `broker.py`: `PaperBroker` (slippage + taker fees, min/max size enforcement,
  `max_affordable_quantity`) and fail-closed `LiveBroker` with ES256 CDP JWT signing
  (JOSE raw R‖S form, verified by test round-trip) and idempotent `client_order_id`.
- `backtest.py`: event-driven `Backtester` executing at next-bar open; return, Sharpe,
  Sortino, max drawdown, win rate, profit factor, equity curve.
- `journal.py`: append-only JSONL journal with SHA-256 hash chain and `verify()`.
- `analysis.py`: `MarketStructure`, expert `describe()` commentary, optional
  `LLMAnalyst` second opinion (fails soft to `None`).
- `agent.py`: `AurumAgent` with staged `step()`, `run_once()`, and `run_session()` replay.
- CLI: `status`, `market`, `analyze`, `backtest`, `paper`, and gated `live`
  (exit 2 without `--confirm-real-money`, exit 3 when credentials are missing).

### Changed
- `LiveConfig.is_configured()` now accepts both `BEGIN EC PRIVATE KEY` and PKCS#8
  `BEGIN PRIVATE KEY` PEM bodies.
- Coverage/lint: `ruff check` and `ruff format --check` clean across `src` and `tests`.

### Fixed
- Fee and slippage are applied multiplicatively so cash estimates never under-reserve.
- Realized PnL survives full position closure and journal serialization.

## [0.1.0] - 2026-11-23
### Added
- `src/aurum/config.py`: Fail-closed `LiveConfig`, `PaperConfig`, `MarketDataConfig`, `RiskConfig` with `Decimal` validation and YAML/env overrides.
- `src/aurum/marketdata.py`: Coinbase Advanced Trade public market data client (`Product`, `Candle`, `Ticker`).
- `src/aurum/indicators.py`: Decimal technical indicators (`sma`, `ema`, `rsi`, `macd`, `atr`, `bollinger_bands`, `vwap`).
- `src/aurum/regime.py`: Adaptive `MarketRegime` and stateful `RegimeDetector`.
- `src/aurum/cli.py`: CLI entrypoint `aurum status` and `aurum analyze` with tests (`tests/test_cli.py`).
- Added `PyYAML>=6.0` dependency, `README.md`, `AGENTS.md`, `CHANGELOG.md`, and Apache-2.0 `LICENSE`.
