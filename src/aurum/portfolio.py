"""Portfolio accounting: cash, positions, fills, PnL.

Long-only spot design. All quantities and money are ``Decimal`` and quantized to the
product's increments at the broker boundary, not here (this module stays product-agnostic).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

ZERO = Decimal('0')


@dataclass(frozen=True)
class Fill:
    """A single executed order."""

    fill_id: str
    product_id: str
    side: str  # "buy" | "sell"
    quantity: Decimal
    price: Decimal
    fee: Decimal = ZERO
    slippage: Decimal = ZERO
    notional: Decimal | None = None
    timestamp: str | None = None
    order_id: str | None = None
    status: str = 'filled'

    def __post_init__(self) -> None:
        if self.side not in ('buy', 'sell'):
            raise ValueError(f"side must be 'buy' or 'sell', got {self.side!r}")
        if self.quantity <= 0:
            raise ValueError('quantity must be positive')
        if self.price <= 0:
            raise ValueError('price must be positive')

    @property
    def effective_notional(self) -> Decimal:
        return self.notional if self.notional is not None else self.quantity * self.price


@dataclass
class Position:
    """A long position in one product."""

    product_id: str
    quantity: Decimal
    average_cost: Decimal
    realized_pnl: Decimal = ZERO

    @property
    def cost_basis(self) -> Decimal:
        return self.quantity * self.average_cost


class Portfolio:
    """Cash + long positions, with exact Decimal arithmetic."""

    def __init__(self, cash: Decimal):
        if cash < 0:
            raise ValueError('starting cash cannot be negative')
        self.cash: Decimal = cash
        self.positions: dict[str, Position] = {}
        self.fills: list[Fill] = []
        self.fees_paid: Decimal = ZERO
        self.realized_pnl_total: Decimal = ZERO

    # -- queries ---------------------------------------------------------
    def equity(self, prices: dict[str, Decimal]) -> Decimal:
        """Total equity = cash + mark-to-market value of all positions."""
        value = self.cash
        for product_id, position in self.positions.items():
            price = prices.get(product_id)
            if price is None:
                raise KeyError(f'missing mark price for {product_id}')
            value += position.quantity * price
        return value

    def unrealized_pnl(self, prices: dict[str, Decimal]) -> Decimal:
        pnl = ZERO
        for product_id, position in self.positions.items():
            price = prices.get(product_id)
            if price is None:
                raise KeyError(f'missing mark price for {product_id}')
            pnl += position.quantity * (price - position.average_cost)
        return pnl

    @property
    def realized_pnl(self) -> Decimal:
        return self.realized_pnl_total

    def position_quantity(self, product_id: str) -> Decimal:
        position = self.positions.get(product_id)
        return position.quantity if position else ZERO

    # -- mutations -------------------------------------------------------
    def apply_fill(self, fill: Fill) -> None:
        """Apply a fill to cash and positions.

        Raises:
            ValueError: if a sell exceeds the held quantity (long-only) or cash is insufficient.
        """
        if fill.side == 'buy':
            notional = fill.quantity * fill.price
            total_cost = notional + fill.fee
            if total_cost > self.cash:
                raise ValueError(f'insufficient cash: need {total_cost}, have {self.cash}')
            self.cash -= total_cost
            self.fees_paid += fill.fee
            position = self.positions.get(fill.product_id)
            if position is None:
                self.positions[fill.product_id] = Position(
                    fill.product_id, fill.quantity, fill.price, ZERO
                )
            else:
                new_qty = position.quantity + fill.quantity
                position.average_cost = (position.cost_basis + notional) / new_qty
                position.quantity = new_qty
        elif fill.side == 'sell':
            notional = fill.quantity * fill.price
            proceeds = notional - fill.fee
            position = self.positions.get(fill.product_id)
            if position is None or position.quantity <= 0:
                raise ValueError(f'no position to sell for {fill.product_id}')
            if fill.quantity > position.quantity:
                raise ValueError(f'sell {fill.quantity} exceeds held {position.quantity}')
            realized = fill.quantity * (fill.price - position.average_cost)
            position.realized_pnl += realized
            self.realized_pnl_total += realized
            position.quantity -= fill.quantity
            if position.quantity == 0:
                del self.positions[fill.product_id]
            self.cash += proceeds
            self.fees_paid += fill.fee
        else:  # pragma: no cover - guarded by Fill.__post_init__
            raise ValueError(f'unknown side {fill.side!r}')

        self.fills.append(fill)

    # -- serialization ---------------------------------------------------
    def to_dict(self) -> dict:
        return {
            'cash': str(self.cash),
            'fees_paid': str(self.fees_paid),
            'realized_pnl': str(self.realized_pnl_total),
            'positions': {
                pid: {
                    'product_id': p.product_id,
                    'quantity': str(p.quantity),
                    'average_cost': str(p.average_cost),
                    'realized_pnl': str(p.realized_pnl),
                }
                for pid, p in self.positions.items()
            },
            'fills': [
                {
                    'fill_id': f.fill_id,
                    'product_id': f.product_id,
                    'side': f.side,
                    'quantity': str(f.quantity),
                    'price': str(f.price),
                    'fee': str(f.fee),
                    'notional': str(f.effective_notional),
                    'timestamp': f.timestamp,
                    'order_id': f.order_id,
                    'status': f.status,
                }
                for f in self.fills
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Portfolio:
        portfolio = cls(Decimal(data['cash']))
        portfolio.fees_paid = Decimal(data.get('fees_paid', '0'))
        portfolio.realized_pnl_total = Decimal(data.get('realized_pnl', '0'))
        for pid, raw in data.get('positions', {}).items():
            portfolio.positions[pid] = Position(
                product_id=raw['product_id'],
                quantity=Decimal(raw['quantity']),
                average_cost=Decimal(raw['average_cost']),
                realized_pnl=Decimal(raw.get('realized_pnl', '0')),
            )
        for raw in data.get('fills', []):
            portfolio.fills.append(
                Fill(
                    fill_id=raw['fill_id'],
                    product_id=raw['product_id'],
                    side=raw['side'],
                    quantity=Decimal(raw['quantity']),
                    price=Decimal(raw['price']),
                    fee=Decimal(raw.get('fee', '0')),
                    slippage=Decimal(raw.get('slippage', '0')),
                    notional=Decimal(raw['notional']) if raw.get('notional') else None,
                    timestamp=raw.get('timestamp'),
                    order_id=raw.get('order_id'),
                    status=raw.get('status', 'filled'),
                )
            )
        return portfolio
