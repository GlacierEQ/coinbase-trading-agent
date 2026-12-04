"""Risk management: position sizing, circuit breakers, and a persisted kill switch.

Every order passes through :meth:`RiskManager.evaluate` before it reaches a broker, in
paper and live alike. Nothing here performs I/O except reading/writing the small JSON
state files that keep the kill switch and daily baseline durable across restarts.

Multi-product portfolio risk:
- Tracks total portfolio exposure vs. max_portfolio_risk_pct
- Computes correlation matrix from recent returns (correlation_window)
- Limits exposure to correlated asset groups (max_correlated_exposure_pct)
- Limits exposure per quote currency (quote_currency_limit_pct)
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from aurum.approval import Approval, ApprovalSigner, intent_from_order
from aurum.config import Config, RiskConfig
from aurum.marketdata import Product
from aurum.portfolio import Portfolio
from aurum.strategy import Side, Signal

ZERO = Decimal("0")
ONE = Decimal("1")
BPS = Decimal("10000")


@dataclass(frozen=True)
class RiskDecision:
    """Outcome of a risk evaluation."""

    allowed: bool
    reason: str
    quantity: Decimal = ZERO
    checks: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    approval: Approval | None = None

    @property
    def denied_reasons(self) -> list[str]:
        return list(self.reasons)


class RiskManager:
    """Position sizing + pre-trade risk gates with multi-product portfolio awareness."""

    def __init__(
        self,
        config: Config,
        portfolio: Portfolio,
        state_dir: Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        self.config = config
        self.risk: RiskConfig = config.risk
        self.portfolio = portfolio
        self.state_dir = Path(state_dir) if state_dir else None
        if self.state_dir is not None:
            self.state_dir.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._now = lambda: self._clock().timestamp()
        self.signer = ApprovalSigner(valid_for_s=self.risk.approval_ttl_s, clock=self._now)
        self._ephemeral_tripped = False
        self._ephemeral_reason: str | None = None
        self._state = self._load_state()
        # Correlation cache: product_id -> list of recent returns
        self._return_history: dict[str, list[float]] = {}

    # -- persisted state -------------------------------------------------
    @property
    def _state_path(self) -> Path | None:
        return self.state_dir / "risk_state.json" if self.state_dir else None

    @property
    def _kill_path(self) -> Path | None:
        return self.state_dir / "kill_switch.json" if self.state_dir else None

    def _load_state(self) -> dict:
        path = self._state_path
        if path is not None and path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (json.JSONDecodeError, OSError):
                pass
            self.trip("corrupt risk_state.json (fail-closed)")
        return {
            "daily_date": None,
            "daily_start_equity": None,
            "peak_equity": None,
        }

    def _save_state(self) -> None:
        path = self._state_path
        if path is None:
            return
        path.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    # -- kill switch -----------------------------------------------------
    def is_tripped(self) -> bool:
        if self._ephemeral_tripped:
            return True
        path = self._kill_path
        if path is None:
            return False
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return True
        if not isinstance(payload, dict):
            return True
        return bool(payload.get("tripped"))

    def trip(self, reason: str) -> None:
        self._ephemeral_tripped = True
        self._ephemeral_reason = reason
        path = self._kill_path
        if path is not None:
            path.write_text(
                json.dumps(
                    {"tripped": True, "reason": reason, "at": self._clock().isoformat()},
                    indent=2,
                ),
                encoding="utf-8",
            )

    def clear_kill_switch(self) -> None:
        self._ephemeral_tripped = False
        self._ephemeral_reason = None
        path = self._kill_path
        if path is not None and path.exists():
            path.unlink()

    def kill_reason(self) -> str | None:
        if not self.is_tripped():
            return None
        if self._kill_path is None:
            return self._ephemeral_reason
        try:
            payload = json.loads(self._kill_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload.get("reason") or self._ephemeral_reason
            return self._ephemeral_reason or "corrupt kill_switch.json (fail-closed)"
        except (json.JSONDecodeError, OSError):  # pragma: no cover - defensive
            return self._ephemeral_reason or "corrupt kill_switch.json (fail-closed)"

    # -- return history for correlation ----------------------------------
    def update_return_history(self, prices: dict[str, Decimal]) -> None:
        """Record per-product periodic returns for empirical correlation calculation."""
        equity = self.portfolio.equity(prices)
        if equity <= 0:
            return

        if not hasattr(self, "_last_prices"):
            self._last_prices: dict[str, Decimal] = {}
        for pid, px in prices.items():
            if px <= 0:
                continue
            prev = self._last_prices.get(pid)
            if prev is not None and prev > 0:
                ret = float((px - prev) / prev)
                hist = self._return_history.setdefault(pid, [])
                hist.append(ret)
                if len(hist) > 200:
                    del hist[:-200]
            self._last_prices[pid] = px

        today = self._clock().date().isoformat()
        if self._state.get("daily_date") != today:
            self._state["daily_date"] = today
            self._state["daily_start_equity"] = str(equity)

    def _compute_correlation_matrix(
        self, products: list[Product], prices: dict[str, Decimal]
    ) -> dict[tuple[str, str], Decimal]:
        """Compute empirical Pearson correlation from recorded returns (conservative prior if < 5 obs)."""
        from aurum.metrics import rolling_pearson_correlation

        n = len(products)
        if n <= 1:
            return {}

        product_ids = [p.product_id for p in products]
        corr: dict[tuple[str, str], Decimal] = {}

        for i in range(n):
            for j in range(i + 1, n):
                p1, p2 = product_ids[i], product_ids[j]
                h1 = self._return_history.get(p1, [])
                h2 = self._return_history.get(p2, [])
                k = min(len(h1), len(h2))
                if k >= 5:
                    emp = rolling_pearson_correlation(h1[-k:], h2[-k:])
                    c = Decimal(f"{emp:.6f}")
                else:
                    q1 = p1.split("-")[-1] if "-" in p1 else "USD"
                    q2 = p2.split("-")[-1] if "-" in p2 else "USD"
                    b1 = p1.split("-")[0] if "-" in p1 else p1
                    b2 = p2.split("-")[0] if "-" in p2 else p2
                    if b1 == b2:
                        c = Decimal("0.8")
                    elif q1 == q2:
                        c = Decimal("0.7")
                    else:
                        c = Decimal("0.1")

                corr[(p1, p2)] = c
                corr[(p2, p1)] = c

        return corr

    # -- portfolio risk evaluation ---------------------------------------
    def evaluate_portfolio(
        self,
        signal: Signal,
        product: Product,
        price: Decimal,
        all_products: list[Product],
        prices: dict[str, Decimal],
    ) -> RiskDecision:
        """Evaluate a signal in the context of the full portfolio.

        Runs all single-product checks plus portfolio-level checks:
        1. Total portfolio exposure limit
        2. Correlated asset group exposure limit
        3. Quote currency exposure limit
        """
        # First run single-product evaluation
        single_decision = self.evaluate(signal, product, price)
        if not single_decision.allowed:
            return single_decision

        # Portfolio-level checks
        checks = list(single_decision.checks)
        reasons = list(single_decision.reasons)

        def record(name: str, problem: str | None) -> None:
            checks.append(name)
            if problem:
                reasons.append(problem)

        # 1. Total portfolio exposure
        equity = self.portfolio.equity(prices)
        current_exposure = ZERO
        for pid, position in self.portfolio.positions.items():
            p_price = prices.get(pid)
            if p_price and p_price > 0:
                current_exposure += position.quantity * p_price

        # Add proposed trade notional
        proposed_notional = single_decision.quantity * price
        if signal.side == Side.BUY:
            new_exposure = current_exposure + proposed_notional
        else:
            new_exposure = current_exposure - proposed_notional

        max_exposure = equity * self.risk.max_portfolio_risk_pct
        if signal.side == Side.BUY and new_exposure > max_exposure:
            record(
                "portfolio_exposure",
                f"total exposure {new_exposure:.2f} would exceed limit {max_exposure:.2f} "
                f"({self.risk.max_portfolio_risk_pct:.1%} of equity)",
            )

        # 2. Correlated asset group exposure
        corr_matrix = self._compute_correlation_matrix(all_products, prices)
        if corr_matrix:
            # Group products by high correlation (>0.5)
            correlated_groups: dict[str, list[str]] = {}
            for (p1, p2), c in corr_matrix.items():
                if c > Decimal("0.5"):
                    # Use quote currency as group key
                    q1 = p1.split("-")[-1] if "-" in p1 else "USD"
                    key = f"corr_{q1}"
                    if key not in correlated_groups:
                        correlated_groups[key] = []
                    if p1 not in correlated_groups[key]:
                        correlated_groups[key].append(p1)
                    if p2 not in correlated_groups[key]:
                        correlated_groups[key].append(p2)

            for group_key, group_products in correlated_groups.items():
                group_exposure = ZERO
                for gp in group_products:
                    pos = self.portfolio.positions.get(gp)
                    gp_price = prices.get(gp)
                    if pos and gp_price and gp_price > 0:
                        group_exposure += pos.quantity * gp_price

                # Add proposed trade if in this group
                p_quote = product.product_id.split("-")[-1] if "-" in product.product_id else "USD"
                if f"corr_{p_quote}" == group_key:
                    if signal.side == Side.BUY:
                        group_exposure += proposed_notional
                    else:
                        group_exposure -= proposed_notional

                max_group_exposure = equity * self.risk.max_correlated_exposure_pct
                if signal.side == Side.BUY and group_exposure > max_group_exposure:
                    record(
                        "correlated_exposure",
                        f"correlated group {group_key} exposure {group_exposure:.2f} "
                        f"would exceed limit {max_group_exposure:.2f} "
                        f"({self.risk.max_correlated_exposure_pct:.1%} of equity)",
                    )

        # 3. Quote currency limit
        quote = product.product_id.split("-")[-1] if "-" in product.product_id else "USD"
        quote_exposure = ZERO
        for pid, position in self.portfolio.positions.items():
            if pid.split("-")[-1] == quote:
                p_price = prices.get(pid)
                if p_price and p_price > 0:
                    quote_exposure += position.quantity * p_price

        if signal.side == Side.BUY:
            quote_exposure += proposed_notional
        else:
            quote_exposure -= proposed_notional

        max_quote_exposure = equity * self.risk.quote_currency_limit_pct
        if signal.side == Side.BUY and quote_exposure > max_quote_exposure:
            record(
                "quote_currency_limit",
                f"{quote} exposure {quote_exposure:.2f} would exceed limit {max_quote_exposure:.2f} "
                f"({self.risk.quote_currency_limit_pct:.1%} of equity)",
            )

        if reasons:
            return RiskDecision(
                False,
                "; ".join(reasons),
                ZERO,
                checks=tuple(checks),
                reasons=tuple(reasons),
            )

        # All checks passed - sign approval
        intent = intent_from_order(product.product_id, signal.side.value, single_decision.quantity)
        approval = self.signer.sign(intent, checks=tuple(checks))
        return RiskDecision(
            True,
            "within risk limits (portfolio)",
            single_decision.quantity,
            checks=tuple(checks),
            reasons=(),
            approval=approval,
        )

    # -- sizing ----------------------------------------------------------
    def size_quantity(
        self,
        product: Product,
        price: Decimal,
        atr_value: Decimal | None = None,
        win_rate: Decimal | None = None,
        payoff: Decimal | None = None,
    ) -> Decimal:
        """Compute base-asset quantity for a new position, quantized to the product increment."""
        equity = self.portfolio.equity({product.product_id: price})
        max_notional = equity * self.risk.max_position_pct
        method = self.risk.position_sizing

        if method == "atr" and atr_value is not None and atr_value > 0:
            risk_amount = equity * self.risk.max_position_pct
            stop = atr_value * self.risk.atr_multiplier
            quantity = risk_amount / stop
        elif method == "kelly_capped" and win_rate is not None and payoff is not None:
            if payoff <= 0 or not (ZERO < win_rate < ONE):
                quantity = max_notional / price
            else:
                kelly_full = (win_rate * payoff - (ONE - win_rate)) / payoff
                if kelly_full <= 0:
                    return ZERO
                kelly = min(kelly_full * self.risk.kelly_fraction, self.risk.max_position_pct)
                quantity = equity * kelly / price
        else:  # fixed_fractional (default)
            quantity = max_notional / price

        # Never exceed the per-position notional cap.
        if price > 0:
            quantity = min(quantity, max_notional / price)

        # Quantize down to the product's base increment, then enforce minimum size.
        increment = product.base_increment
        if increment > 0:
            quantity = (quantity // increment) * increment
        if quantity < product.base_min_size:
            return ZERO
        return quantity

    # -- gates -----------------------------------------------------------
    def evaluate(
        self,
        signal: Signal,
        product: Product,
        price: Decimal,
        atr_value: Decimal | None = None,
    ) -> RiskDecision:
        """Decide whether a signal may trade, and in what size (single-product only).

        For multi-product evaluation, use evaluate_portfolio().
        """
        if signal.side == Side.HOLD:
            return RiskDecision(False, "no trade signal", ZERO)

        checks: list[str] = []
        reasons: list[str] = []

        def record(name: str, problem: str | None) -> None:
            checks.append(name)
            if problem:
                reasons.append(problem)

        quantity = ZERO

        # 1. Kill switch.
        try:
            record(
                "kill_switch",
                f"kill switch engaged: {self.kill_reason()}" if self.is_tripped() else None,
            )
        except Exception as exc:  # fail closed
            record("kill_switch", f"kill switch could not be evaluated: {exc.__class__.__name__}")

        equity = self.portfolio.equity({product.product_id: price})

        # 2. Daily-loss breaker (resets each UTC day).
        try:
            today = self._clock().date().isoformat()
            if self._state.get("daily_date") != today:
                self._state["daily_date"] = today
                self._state["daily_start_equity"] = str(equity)
            start_equity = Decimal(self._state["daily_start_equity"])
            breach = False
            if start_equity > 0:
                loss_pct = (start_equity - equity) / start_equity
                breach = loss_pct >= self.risk.max_daily_loss_pct
                if breach:
                    self.trip(
                        f"daily loss limit hit: {loss_pct:.4f} >= {self.risk.max_daily_loss_pct}"
                    )
            record("daily_loss", "daily loss limit reached" if breach else None)
        except Exception as exc:
            record(
                "daily_loss", f"daily loss could not be evaluated: {exc.__class__.__name__}: {exc}"
            )

        # 3. Max-drawdown breaker (sticky until cleared).
        try:
            peak = self._state.get("peak_equity")
            peak = Decimal(peak) if peak else equity
            peak = max(peak, equity)
            self._state["peak_equity"] = str(peak)
            breached = peak > 0 and equity < peak * (ONE - self.risk.max_drawdown_pct)
            if breached:
                floor = peak * (ONE - self.risk.max_drawdown_pct)
                self.trip(f"max drawdown breached: equity {equity} below {floor}")
            record("drawdown", "max drawdown circuit breaker" if breached else None)
        except Exception as exc:
            record("drawdown", f"drawdown could not be evaluated: {exc.__class__.__name__}: {exc}")

        if not self.is_tripped():
            self._save_state()

        # 4. Side-specific sizing.
        if signal.side == Side.SELL:
            held = self.portfolio.position_quantity(product.product_id)
            record("position_exists", None if held > 0 else f"no position in {product.product_id}")
            if held > 0:
                quantity = min(self.size_quantity(product, price, atr_value), held)
                record(
                    "sell_size",
                    None if quantity > 0 else "sell size below minimum",
                )
        else:
            try:
                quantity = self.size_quantity(product, price, atr_value)
                record(
                    "position_size",
                    None if quantity > 0 else "position size below product minimum",
                )
            except Exception as exc:
                record("position_size", f"sizing failed: {exc.__class__.__name__}: {exc}")

            fee_bps = Decimal(str(self.config.paper.taker_fee_bps))
            slip_bps = Decimal(str(self.config.paper.slippage_bps))
            cost_rate = (ONE + fee_bps / BPS) * (ONE + slip_bps / BPS)
            cost = quantity * price * cost_rate
            if cost > self.portfolio.cash:
                affordable = self.portfolio.cash / (price * cost_rate) if price > 0 else ZERO
                increment = product.base_increment
                quantity = (affordable // increment) * increment if increment > 0 else affordable
                if quantity < product.base_min_size:
                    record("cash_available", "insufficient cash for minimum size")
            else:
                record("cash_available", None)

        if reasons:
            return RiskDecision(
                False,
                "; ".join(reasons),
                ZERO,
                checks=tuple(checks),
                reasons=tuple(reasons),
            )

        intent = intent_from_order(product.product_id, signal.side.value, quantity)
        approval = self.signer.sign(intent, checks=tuple(checks))
        return RiskDecision(
            True,
            "within risk limits",
            quantity,
            checks=tuple(checks),
            reasons=(),
            approval=approval,
        )