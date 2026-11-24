"""Risk management: position sizing, circuit breakers, and a persisted kill switch.

Every order passes through :meth:`RiskManager.evaluate` before it reaches a broker, in
paper and live alike. Nothing here performs I/O except reading/writing the small JSON
state files that keep the kill switch and daily baseline durable across restarts.
"""

from __future__ import annotations

import json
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

ZERO = Decimal('0')
ONE = Decimal('1')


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
    """Position sizing + pre-trade risk gates."""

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
        # ``state_dir=None`` means ephemeral: nothing touches the filesystem.
        self.state_dir = Path(state_dir) if state_dir else None
        if self.state_dir is not None:
            self.state_dir.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._now = lambda: self._clock().timestamp()
        self.signer = ApprovalSigner(valid_for_s=self.risk.approval_ttl_s, clock=self._now)
        self._ephemeral_tripped = False
        self._ephemeral_reason: str | None = None
        self._state = self._load_state()

    # -- persisted state -------------------------------------------------
    @property
    def _state_path(self) -> Path | None:
        return self.state_dir / 'risk_state.json' if self.state_dir else None

    @property
    def _kill_path(self) -> Path | None:
        return self.state_dir / 'kill_switch.json' if self.state_dir else None

    def _load_state(self) -> dict:
        path = self._state_path
        if path is not None and path.exists():
            try:
                return json.loads(path.read_text(encoding='utf-8'))
            except (json.JSONDecodeError, OSError):
                pass
        return {
            'daily_date': None,
            'daily_start_equity': None,
            'peak_equity': None,
        }

    def _save_state(self) -> None:
        path = self._state_path
        if path is None:
            return
        path.write_text(json.dumps(self._state, indent=2), encoding='utf-8')

    # -- kill switch -----------------------------------------------------
    def is_tripped(self) -> bool:
        path = self._kill_path
        if path is None:
            return self._ephemeral_tripped
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (json.JSONDecodeError, OSError):
            return False
        return bool(payload.get('tripped'))

    def trip(self, reason: str) -> None:
        self._ephemeral_tripped = True
        self._ephemeral_reason = reason
        path = self._kill_path
        if path is not None:
            path.write_text(
                json.dumps(
                    {'tripped': True, 'reason': reason, 'at': self._clock().isoformat()},
                    indent=2,
                ),
                encoding='utf-8',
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
            return json.loads(self._kill_path.read_text(encoding='utf-8')).get('reason')
        except (json.JSONDecodeError, OSError):  # pragma: no cover - defensive
            return self._ephemeral_reason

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

        if method == 'atr' and atr_value is not None and atr_value > 0:
            risk_amount = equity * self.risk.max_position_pct
            stop = atr_value * self.risk.atr_multiplier
            quantity = risk_amount / stop
        elif method == 'kelly_capped' and win_rate is not None and payoff is not None:
            if payoff <= 0 or not (ZERO < win_rate < ONE):
                quantity = max_notional / price
            else:
                kelly = (win_rate * payoff - (ONE - win_rate)) / payoff
                kelly = min(kelly, self.risk.kelly_fraction)
                if kelly <= 0:
                    return ZERO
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
        """Decide whether a signal may trade, and in what size."""
        if signal.side == Side.HOLD:
            return RiskDecision(False, 'no trade signal', ZERO)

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
                'kill_switch',
                f'kill switch engaged: {self.kill_reason()}' if self.is_tripped() else None,
            )
        except Exception as exc:  # fail closed
            record('kill_switch', f'kill switch could not be evaluated: {exc.__class__.__name__}')

        equity = self.portfolio.equity({product.product_id: price})

        # 2. Daily-loss breaker (resets each UTC day).
        try:
            today = self._clock().date().isoformat()
            if self._state.get('daily_date') != today:
                self._state['daily_date'] = today
                self._state['daily_start_equity'] = str(equity)
            start_equity = Decimal(self._state['daily_start_equity'])
            breach = False
            if start_equity > 0:
                loss_pct = (start_equity - equity) / start_equity
                breach = loss_pct >= self.risk.max_daily_loss_pct
                if breach:
                    self.trip(
                        f'daily loss limit hit: {loss_pct:.4f} >= {self.risk.max_daily_loss_pct}'
                    )
            record('daily_loss', 'daily loss limit reached' if breach else None)
        except Exception as exc:
            record(
                'daily_loss', f'daily loss could not be evaluated: {exc.__class__.__name__}: {exc}'
            )

        # 3. Max-drawdown breaker (sticky until cleared).
        try:
            peak = self._state.get('peak_equity')
            peak = Decimal(peak) if peak else equity
            peak = max(peak, equity)
            self._state['peak_equity'] = str(peak)
            breached = peak > 0 and equity < peak * (ONE - self.risk.max_drawdown_pct)
            if breached:
                floor = peak * (ONE - self.risk.max_drawdown_pct)
                self.trip(f'max drawdown breached: equity {equity} below {floor}')
            record('drawdown', 'max drawdown circuit breaker' if breached else None)
        except Exception as exc:
            record('drawdown', f'drawdown could not be evaluated: {exc.__class__.__name__}: {exc}')

        self._save_state()

        # 4. Side-specific sizing.
        if signal.side == Side.SELL:
            held = self.portfolio.position_quantity(product.product_id)
            record('position_exists', None if held > 0 else f'no position in {product.product_id}')
            if held > 0:
                quantity = min(self.size_quantity(product, price, atr_value), held)
                record(
                    'sell_size',
                    None if quantity > 0 else 'sell size below minimum',
                )
        else:
            try:
                quantity = self.size_quantity(product, price, atr_value)
                record(
                    'position_size',
                    None if quantity > 0 else 'position size below product minimum',
                )
            except Exception as exc:
                record('position_size', f'sizing failed: {exc.__class__.__name__}: {exc}')

            fee_bps = Decimal(str(self.config.paper.taker_fee_bps))
            slip_bps = Decimal(str(self.config.paper.slippage_bps))
            cost_rate = (ONE + fee_bps / Decimal('10000')) * (ONE + slip_bps / Decimal('10000'))
            cost = quantity * price * cost_rate
            if cost > self.portfolio.cash:
                affordable = self.portfolio.cash / (price * cost_rate) if price > 0 else ZERO
                increment = product.base_increment
                quantity = (affordable // increment) * increment if increment > 0 else affordable
                if quantity < product.base_min_size:
                    record('cash_available', 'insufficient cash for minimum size')
            else:
                record('cash_available', None)

        if reasons:
            return RiskDecision(
                False,
                '; '.join(reasons),
                ZERO,
                checks=tuple(checks),
                reasons=tuple(reasons),
            )

        intent = intent_from_order(product.product_id, signal.side.value, quantity)
        approval = self.signer.sign(intent, checks=tuple(checks))
        return RiskDecision(
            True,
            'within risk limits',
            quantity,
            checks=tuple(checks),
            reasons=(),
            approval=approval,
        )
