"""Event-driven backtesting over historical candles.

No lookahead: the decision at bar ``i`` uses only data through ``i`` and is executed at the
**next** bar's open. Fees and slippage come from the paper broker, so backtest friction matches
paper trading exactly.

Every run is benchmarked against two nulls: a buy-and-hold of the same capital over the same
window, and an ensemble of seeded random long/flat policies. A strategy that cannot beat those
has no demonstrated edge, however good its Sharpe looks.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from aurum.broker import PaperBroker
from aurum.config import Config
from aurum.marketdata import Candle, Product
from aurum.portfolio import Portfolio
from aurum.regime import classify_market_regime
from aurum.risk import RiskManager
from aurum.strategy import Side, Strategy

ZERO = Decimal('0')
ONE = Decimal('1')
BPS = Decimal('10000')


@dataclass(frozen=True)
class BacktestResult:
    """Outcome of a backtest run."""

    product_id: str
    starting_equity: Decimal
    ending_equity: Decimal
    total_return_pct: Decimal
    sharpe: Decimal
    sortino: Decimal
    max_drawdown_pct: Decimal
    win_rate: Decimal | None
    profit_factor: Decimal | None
    trades: int
    fills: int
    # Cost accounting and benchmarks.
    costs_quote: Decimal = ZERO
    costs_bps: Decimal = ZERO
    buy_hold_return_pct: Decimal = ZERO
    null_mean_return_pct: Decimal = ZERO
    null_median_return_pct: Decimal = ZERO
    max_drawdown_bars: int = 0
    expectancy: Decimal | None = None
    avg_win: Decimal | None = None
    avg_loss: Decimal | None = None
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    exposure_pct: Decimal = ZERO
    equity_curve: list[Decimal] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'product_id': self.product_id,
            'starting_equity': str(self.starting_equity),
            'ending_equity': str(self.ending_equity),
            'total_return_pct': str(self.total_return_pct),
            'sharpe': str(self.sharpe),
            'sortino': str(self.sortino),
            'max_drawdown_pct': str(self.max_drawdown_pct),
            'win_rate': str(self.win_rate) if self.win_rate is not None else None,
            'profit_factor': str(self.profit_factor) if self.profit_factor is not None else None,
            'trades': self.trades,
            'fills': self.fills,
            'costs_quote': str(self.costs_quote),
            'costs_bps': str(self.costs_bps),
            'buy_hold_return_pct': str(self.buy_hold_return_pct),
            'null_mean_return_pct': str(self.null_mean_return_pct),
            'null_median_return_pct': str(self.null_median_return_pct),
            'max_drawdown_bars': self.max_drawdown_bars,
            'expectancy': str(self.expectancy) if self.expectancy is not None else None,
            'avg_win': str(self.avg_win) if self.avg_win is not None else None,
            'avg_loss': str(self.avg_loss) if self.avg_loss is not None else None,
            'max_consecutive_wins': self.max_consecutive_wins,
            'max_consecutive_losses': self.max_consecutive_losses,
            'exposure_pct': str(self.exposure_pct),
        }


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


class Backtester:
    """Run a strategy against a candle series with realistic execution."""

    def __init__(
        self,
        config: Config,
        product: Product,
        strategy: Strategy,
        warmup: int = 60,
        state_dir: str | None = None,
        null_iterations: int = 50,
        null_seed: int = 20261124,
    ):
        self.config = config
        self.product = product
        self.strategy = strategy
        self.warmup = warmup
        self.state_dir = state_dir
        self.null_iterations = null_iterations
        self.null_seed = null_seed

    # -- benchmark helpers ----------------------------------------------
    def _cost_rate(self) -> Decimal:
        fee = Decimal(str(self.config.paper.taker_fee_bps))
        slip = Decimal(str(self.config.paper.slippage_bps))
        return (ONE + fee / BPS) * (ONE + slip / BPS)

    def buy_and_hold(self, candles: list[Candle], starting: Decimal) -> Decimal:
        entry = candles[self.warmup].open
        last = candles[-1].close
        if entry <= 0 or last <= 0:
            return ZERO
        rate = self._cost_rate()
        shares = starting / (entry * rate)
        end_value = shares * last / rate
        return (end_value - starting) / starting * Decimal('100')

    def random_null_returns(self, candles: list[Candle], starting: Decimal) -> list[Decimal]:
        """Seeded random long/flat policies, charged the same costs."""
        rate = self._cost_rate()
        results: list[Decimal] = []
        for iteration in range(self.null_iterations):
            rng = random.Random(self.null_seed + iteration)
            cash = starting
            units = ZERO
            for i in range(self.warmup, len(candles) - 1):
                want_long = rng.random() < 0.5
                price = candles[i + 1].open
                if want_long and units == 0 and price > 0:
                    units = cash / (price * rate)
                    cash = ZERO
                elif not want_long and units > 0:
                    cash = units * price / rate
                    units = ZERO
            final_price = candles[-1].close
            if units > 0:
                cash = units * final_price / rate
            results.append((cash - starting) / starting * Decimal('100'))
        return results

    # -- main loop ------------------------------------------------------
    def run(self, candles: list[Candle]) -> BacktestResult:
        if len(candles) <= self.warmup + 1:
            raise ValueError(f'need more than {self.warmup + 1} candles, got {len(candles)}')

        portfolio = Portfolio(self.config.paper.starting_cash)
        risk = RiskManager(
            self.config,
            portfolio,
            state_dir=Path(self.state_dir) if self.state_dir else None,
        )
        broker = PaperBroker(self.config, portfolio, signer=risk.signer)

        equity_curve: list[Decimal] = []
        returns: list[float] = []
        trade_pnls: list[Decimal] = []
        exposure_samples: list[Decimal] = []

        for i in range(self.warmup, len(candles) - 1):
            history = candles[: i + 1]
            closes = [c.close for c in history]
            regime = classify_market_regime(closes, history)
            signal = self.strategy.generate(history, regime)

            price = candles[i].close
            decision = risk.evaluate(signal, self.product, price)
            realized_before = portfolio.realized_pnl

            if decision.allowed and decision.quantity > 0:
                quantity = decision.quantity
                if signal.side == Side.BUY:
                    affordable = broker.max_affordable_quantity(self.product, candles[i + 1].open)
                    quantity = min(quantity, affordable)
                    if quantity < self.product.base_min_size:
                        continue
                    if quantity != decision.quantity:
                        # Size changed after approval: the signed intent no longer matches.
                        continue
                broker.submit_order(
                    self.product,
                    signal.side.value,
                    quantity,
                    ref_price=candles[i + 1].open,
                    timestamp=str(candles[i + 1].timestamp),
                    approval=decision.approval,
                )
                delta = portfolio.realized_pnl - realized_before
                if delta != 0:
                    trade_pnls.append(delta)

            mark = candles[i + 1].close
            equity = portfolio.equity({self.product.product_id: mark})
            position_value = portfolio.position_quantity(self.product.product_id) * mark
            if equity > 0:
                exposure_samples.append(position_value / equity * Decimal('100'))
            if equity_curve:
                prev = equity_curve[-1]
                if prev > 0:
                    returns.append(float((equity - prev) / prev))
            equity_curve.append(equity)

        starting = self.config.paper.starting_cash
        ending = equity_curve[-1] if equity_curve else starting
        total_return = ((ending - starting) / starting) if starting > 0 else ZERO

        mean_ret = _mean(returns)
        sigma = _std(returns)
        sharpe = Decimal(str(mean_ret / sigma)) if sigma > 0 else ZERO
        downside = [r for r in returns if r < 0]
        downside_sigma = _std(downside)
        sortino = Decimal(str(mean_ret / downside_sigma)) if downside_sigma > 0 else ZERO

        peak = starting
        max_dd = ZERO
        drawdown_bars = 0
        max_drawdown_bars = 0
        for value in equity_curve:
            peak = max(peak, value)
            if peak > 0:
                drawdown = (peak - value) / peak
                if drawdown > max_dd:
                    max_dd = drawdown
            if value < peak:
                drawdown_bars += 1
                max_drawdown_bars = max(max_drawdown_bars, drawdown_bars)
            else:
                drawdown_bars = 0

        wins = sum(1 for pnl in trade_pnls if pnl > 0)
        losses = sum(1 for pnl in trade_pnls if pnl < 0)
        gross_profit = sum((pnl for pnl in trade_pnls if pnl > 0), ZERO)
        gross_loss = sum((-pnl for pnl in trade_pnls if pnl < 0), ZERO)

        closed_trades = wins + losses
        win_rate = Decimal(str(wins / closed_trades)) if closed_trades > 0 else None
        profit_factor = (
            Decimal(str(float(gross_profit) / float(gross_loss))) if gross_loss > 0 else None
        )
        expectancy = sum(trade_pnls, ZERO) / Decimal(len(trade_pnls)) if trade_pnls else None
        avg_win = gross_profit / Decimal(wins) if wins > 0 else None
        avg_loss = gross_loss / Decimal(losses) if losses > 0 else None

        streak_wins = streak_losses = 0
        max_wins = max_losses = 0
        for pnl in trade_pnls:
            if pnl > 0:
                streak_wins += 1
                streak_losses = 0
            elif pnl < 0:
                streak_losses += 1
                streak_wins = 0
            max_wins = max(max_wins, streak_wins)
            max_losses = max(max_losses, streak_losses)

        costs = portfolio.fees_paid
        null_returns = self.random_null_returns(candles, starting)
        null_floats = [float(value) for value in null_returns]

        return BacktestResult(
            product_id=self.product.product_id,
            starting_equity=starting,
            ending_equity=ending,
            total_return_pct=total_return * Decimal('100'),
            sharpe=sharpe,
            sortino=sortino,
            max_drawdown_pct=max_dd * Decimal('100'),
            win_rate=win_rate,
            profit_factor=profit_factor,
            trades=closed_trades,
            fills=len(portfolio.fills),
            costs_quote=costs,
            costs_bps=(costs / starting * BPS) if starting > 0 else ZERO,
            buy_hold_return_pct=self.buy_and_hold(candles, starting),
            null_mean_return_pct=Decimal(str(_mean(null_floats))),
            null_median_return_pct=Decimal(str(statistics.median(null_floats)))
            if null_floats
            else ZERO,
            max_drawdown_bars=max_drawdown_bars,
            expectancy=expectancy,
            avg_win=avg_win,
            avg_loss=avg_loss,
            max_consecutive_wins=max_wins,
            max_consecutive_losses=max_losses,
            exposure_pct=(
                sum(exposure_samples, ZERO) / Decimal(len(exposure_samples))
                if exposure_samples
                else ZERO
            ),
            equity_curve=equity_curve,
        )
