# Aurum (`coinbase-trading-agent`)

A fail-closed, Decimal-precision Coinbase Advanced Trade agent: market data → regime
classification → strategy ensemble → risk gates → execution → tamper-evident journal.

## Safety Posture

- **Paper by default.** `Config().mode == "paper"`, `LiveConfig.enabled == False`.
- **Fail-closed live guardrail.** Live trading requires *all* of:
  `AURUM_LIVE_ENABLED=true`, `AURUM_API_KEY_NAME=organizations/{org}/apiKeys/{key}`,
  `AURUM_API_KEY_SECRET=<PEM EC key>` **and** the CLI's `--confirm-real-money` flag.
  `LiveBroker.__init__` raises `RuntimeError` otherwise; the CLI maps that to exit code 3.
- **Exact arithmetic.** Every price, size, fee, and PnL figure is `decimal.Decimal`.
  Fees/slippage factors multiply (`(1+fee)·(1+slippage)`), never approximate.
- **No lookahead.** Backtests decide on bars `≤ i` and execute at bar `i+1`'s open.
- **Risk before execution.** Sizing, per-position cap, daily-loss limit, max-drawdown
  breaker, and a persisted kill switch all run before an order reaches a broker.
- **Auditable.** Append-only JSONL journal with a SHA-256 hash chain; `journal.verify()`
  detects alteration.

## Architecture

| Module | Role |
|---|---|
| `config.py` | `PaperConfig`, `LiveConfig`, `MarketDataConfig`, `RiskConfig`; YAML + `AURUM_*` env overrides; fail-closed validation |
| `marketdata.py` | Public Coinbase client (`Product`, `Candle`, `Ticker`), rate-limited with 429 backoff; parses the **live wire shapes** |
| `indicators.py` | `sma`, `ema`, `rsi`, `macd`, `atr`, `bollinger_bands`, `vwap` over Decimal series |
| `regime.py` | Trend/volatility classification (`MarketRegime`, `classify_market_regime`, `RegimeDetector`) |
| `strategy.py` | `EMATrendStrategy`, `RSIMeanReversionStrategy`, `DonchianBreakoutStrategy`, regime-weighted `EnsembleStrategy` |
| `risk.py` | Position sizing (fixed-fractional / ATR / capped-Kelly), circuit breakers, durable kill switch |
| `portfolio.py` | Cash, long positions, fills, realized/unrealized PnL, `to_dict`/`from_dict` |
| `broker.py` | `PaperBroker` (fees + slippage) and fail-closed `LiveBroker` with ES256 CDP JWT |
| `backtest.py` | Event-driven engine; return, Sharpe, Sortino, max drawdown, win rate, profit factor |
| `journal.py` | Hash-chained decision log |
| `analysis.py` | `MarketStructure` snapshot, expert commentary, optional LLM second opinion (fail-soft) |
| `agent.py` | `observe → analyze → decide → risk-check → execute → journal`, plus `run_session` replay |
| `cli.py` | `status`, `market`, `analyze`, `backtest`, `paper`, `live` |

## Commands

```bash
export PYTHONPATH=src
PY=/Users/kcbflux/workspace/.venv-312/bin/python   # Python 3.12 venv

$PY -m aurum.cli status --json                 # config + safety posture
$PY -m aurum.cli market --product BTC-USD      # live ticker (public endpoint)
$PY -m aurum.cli analyze --candles-json c.json --json
$PY -m aurum.cli backtest --candles-json c.json
$PY -m aurum.cli paper --candles-json c.json --ticks 48 \
    --journal run.jsonl --state-dir state/
$PY -m aurum.cli live --product BTC-USD        # refuses without --confirm-real-money
```

## Verification (evidence)

- `pytest`: **171 tests pass**, offline and deterministic.
- `ruff check src tests`: clean; `ruff format --check`: clean.
- Live public data: 300 × BTC-USD 1h candles fetched from `api.coinbase.com` and parsed.
- Live backtest: `return=-4.67% sharpe=-0.055 sortino=-0.060 maxDD=6.27% trades=18 fills=38`.
- Paper session: 48 ticks → 19 fills, 240 journal records, `journal.verify() == True`.
- Fail-closed proofs: `LiveBroker(Config())` raises; `aurum live` exits `2` without the
  confirmation flag and `3` without credentials.

## Enabling live trading

Live trading spends real funds and needs Operator authorization. To enable:

1. Create a Coinbase CDP API key with **Trade** permission; store the name and PEM key in
   the approved secret store (e.g. `~/.hermes/.env`, mode 0600).
2. Export `AURUM_LIVE_ENABLED=true`, `AURUM_API_KEY_NAME`, `AURUM_API_KEY_SECRET`.
3. Confirm `aurum status --json` reports `live_configured: true`.
4. Run `aurum live --product BTC-USD --confirm-real-money`.

Never commit credentials. Until step 4 is explicitly authorized, the agent trades paper only.

## Layout

```
src/aurum/        package (see table above)
tests/            unit suite mirroring the package
```
