# AGENTS.md — coinbase-trading-agent (Aurum)

## Operating Contract
1. **Fail-Closed Live Execution:** Never enable `live.enabled=True` in defaults, fixtures, or tests. Always keep `Config()` defaulting to `paper` mode.
2. **Decimal Purity:** All currency, position sizing, fee bps, and indicator math in `src/aurum/` must use `decimal.Decimal` rather than `float`.
3. **Verification Gate:** Run the full `pytest` suite (`tests/`) after every edit before reporting readiness:
   ```bash
   PYTHONPATH=src pytest tests -v
   ```
