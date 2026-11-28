# Whale-Maker Gap Closure Plan

**Target:** World-class live trading agent  
**Baseline:** Aurum v0.1.0 (188 tests passing, paper-verified)  
**Date:** 2026-11-25

---

## Gap 1: WebSocket Market Data / Orderbook  ⭐ HIGH ✅ DONE
**Impact:** Stale prices on fast moves  
**Effort:** Medium  
**Files:** `src/aurum/marketdata_ws.py`, `tests/test_marketdata_ws.py`, `pyproject.toml`

- [x] Add `websockets>=12.0` dependency
- [x] Implement `MarketDataClientWS` async client:
  - [x] Coinbase Advanced Trade WebSocket: `wss://advanced-trade-ws.coinbase.com`
  - [x] Subscribe to `level2` (orderbook) and `trades` channels
  - [x] Maintain local orderbook snapshot (bids/asks) with incremental updates
  - [x] Reconnection with exponential backoff
  - [x] Heartbeat/ping handling
- [x] Implement `SyncMarketDataClientWS` wrapper for sync code
- [x] Data structures: `OrderBook`, `OrderBookLevel`, `Trade`
- [x] Tests: 12 tests for data structures and core logic
- [x] `pytest-asyncio` configured for async tests

---

## Gap 2: Live Integration Test  ⭐ HIGH ✅ DONE
**Impact:** Unverified auth path  
**Effort:** Low  
**Files:** `scripts/live_smoke_test.py`, `README.md` (docs)

- [x] Create `scripts/live_smoke_test.py`:
  - [x] Load live config from env via `load_config_from_env()`
  - [x] Validate credentials format with `LiveConfig.is_configured()` and `validate_or_raise()`
  - [x] Test `MarketDataClient` (public, no auth)
  - [x] Test `LiveBroker` construction (validates auth via `validate_or_raise()`)
  - [x] Test JWT signing round-trip via `LiveBroker.build_jwt()` with generated test key
  - [x] Optional micro test order via `submit_order()` when `LIVE_SMOKE_TRADE=true`
- [x] Document CDP sandbox setup in script header
- [x] Exits with clear pass/fail, actionable error messages

---

## Gap 3: Multi-Product Portfolio Risk  ⭐ HIGH
**Impact:** No portfolio correlation risk  
**Effort:** Medium  
**Files:** `src/aurum/risk.py`, `src/aurum/portfolio.py`, `src/aurum/agent.py`, tests

- [ ] Extend `Portfolio` to track multiple products
- [ ] Add `RiskConfig.max_portfolio_risk_pct` (total exposure cap)
- [ ] Add `RiskConfig.correlation_window` (lookback for correlation matrix)
- [ ] Implement `RiskManager.evaluate_portfolio()`:
  - [ ] Compute pairwise correlations from recent returns
  - [ ] Block new positions that would exceed portfolio VaR
  - [ ] Sector/quote-currency concentration limits
- [ ] Update `AurumAgent` to accept `products: List[Product]`
- [ ] Tests: multi-product backtest, correlation breach scenarios

---

## Gap 4: Funding Rate / Perpetual Support  ⭐ MEDIUM ✅ DONE
**Impact:** Spot only (no perp/funding)  
**Effort:** Low  
**Files:** `src/aurum/marketdata.py` (extended `Product`, `Candle`), `src/aurum/cli.py`, `tests/test_marketdata.py`

- [x] Add `ProductType` enum: `SPOT`, `PERP`, `FUTURE`
- [x] Add `Product.product_type`, `funding_rate`, `next_funding_time` fields with defaults
- [x] Add `Product.is_perp_or_future()` helper
- [x] Add `Candle.funding_rate` field (optional, default 0)
- [x] Add `fetch_funding_rate()` method to `MarketDataClient`
- [x] Update `_synthetic_product` in `cli.py` for offline tests
- [x] Tests: 4 new tests for ProductType/funding, 1 for Candle funding_rate

---

## Gap 5: Approval TTL Configurable  ⭐ LOW ✅ DONE
**Impact:** May need tuning per venue  
**Effort:** Trivial  
**Files:** `src/aurum/config.py` (already has `approval_ttl_s`), `src/aurum/risk.py` (uses it), `src/aurum/approval.py`, `tests/test_approval.py`

- [x] `RiskConfig.approval_ttl_s` (default 60s) flows to `ApprovalSigner`
- [x] `AURUM_APPROVAL_TTL_S` env var already mapped in `config.py`
- [x] Test: `test_expired_approval` verifies TTL expiration blocks order

---

## Gap 6: Advanced Whale Features  ⭐ WORLD-CLASS
**Impact:** Differentiation / alpha  
**Effort:** Medium-High  
**Files:** New modules

- [ ] **TWAP/VWAP Execution** (`src/aurum/execution.py`):
  - [ ] Time-weighted average price slicer
  - [ ] Volume-weighted slicer with participation rate
  - [ ] POV (percentage of volume) algo
  - [ ] Integration with `LiveBroker` / `PaperBroker`
- [ ] **Smart Order Routing** (multi-venue):
  - [ ] Abstract `Venue` interface
  - [ ] Coinbase + (future) Binance/Kraken adapters
  - [ ] Best-price routing with fee adjustment
- [ ] **Portfolio Greeks** (`src/aurum/greeks.py`):
  - [ ] Delta, Gamma, Vega, Theta for option positions
  - [ ] Delta-hedge suggestions
- [ ] **ML Signal Enhancement** (`src/aurum/ml_signal.py`):
  - [ ] LightGBM/XGBoost on regime-labeled features
  - [ ] Online retraining pipeline
  - [ ] Feature store integration

---

## Execution Order

| Phase | Gaps | Rationale |
|---|---|---|
| 1 | 5 (TTL), 4 (Funding) | Trivial/Low, unblock live config |
| 2 | 2 (Live Smoke Test) | Validates auth path before WS |
| 3 | 1 (WebSocket) | Core infra for real-time |
| 4 | 3 (Multi-Product) | Portfolio risk foundation |
| 5 | 6 (Whale Features) | Alpha differentiation |

---

## Success Criteria

- [ ] All 188+ new tests pass
- [ ] `ruff check src tests` clean
- [ ] Live smoke test passes with CDP sandbox
- [ ] Paper backtest + WS replay match within 1 bps
- [ ] Multi-product paper session runs 1000 ticks no errors
- [ ] Documentation updated for each feature

---

**Status Tracking:** Update this file as gaps close. Commit per phase.