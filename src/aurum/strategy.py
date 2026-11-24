"""Pluggable trading strategies with regime-aware ensemble voting.

Deterministic by design: every signal is a pure function of candles and regime,
so the same input always yields the same output (auditable and backtestable).
All monetary/quantity math is ``Decimal``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum

from aurum.indicators import ema
from aurum.indicators import rsi as rsi_fn
from aurum.marketdata import Candle
from aurum.regime import MarketRegime, RegimeClassification

ZERO = Decimal('0')
ONE = Decimal('1')


def _clamp(value: Decimal, lo: Decimal = ZERO, hi: Decimal = ONE) -> Decimal:
    """Clamp a Decimal into [lo, hi]."""
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


class Side(Enum):
    """Order side."""

    BUY = 'buy'
    SELL = 'sell'
    HOLD = 'hold'


@dataclass(frozen=True)
class Signal:
    """A trading decision with an explicit rationale and confidence."""

    side: Side
    confidence: Decimal
    rationale: str
    strategy: str
    details: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (ZERO <= self.confidence <= ONE):
            raise ValueError(f'confidence must be in [0, 1], got {self.confidence}')

    @property
    def signed_confidence(self) -> Decimal:
        """Confidence signed by direction (+buy, -sell, 0 hold)."""
        if self.side == Side.BUY:
            return self.confidence
        if self.side == Side.SELL:
            return -self.confidence
        return ZERO


class Strategy(ABC):
    """Base class for a deterministic trading strategy."""

    name: str = 'base'

    @abstractmethod
    def generate(
        self,
        candles: list[Candle],
        regime: RegimeClassification | None = None,
    ) -> Signal:
        """Return a Signal for the given candle series."""

    # -- shared helpers -------------------------------------------------
    @staticmethod
    def _regime_damping(regime: RegimeClassification | None) -> Decimal:
        """Confidence multiplier implied by the current regime."""
        if regime is None:
            return ONE
        factor = ONE
        if regime.trend == MarketRegime.RANGING:
            factor *= Decimal('0.85')
        if regime.volatility == MarketRegime.HIGH_VOLATILITY:
            factor *= Decimal('0.6')
        if regime.volatility == MarketRegime.LOW_VOLATILITY:
            factor *= Decimal('1.1')
        return _clamp(factor, Decimal('0.2'), ONE)


class EMATrendStrategy(Strategy):
    """EMA crossover + trend-filter alignment strategy."""

    name = 'ema_trend'

    def __init__(self, fast: int = 12, slow: int = 26, trend_filter: int = 50):
        self.fast = fast
        self.slow = slow
        self.trend_filter = trend_filter

    def generate(
        self,
        candles: list[Candle],
        regime: RegimeClassification | None = None,
    ) -> Signal:
        closes = [c.close for c in candles]
        if len(closes) < max(self.slow, self.trend_filter) + 2:
            return Signal(Side.HOLD, ZERO, 'insufficient history', self.name)

        ema_fast = ema(closes, self.fast)[-1]
        ema_slow = ema(closes, self.slow)[-1]
        trend = ema(closes, self.trend_filter)[-1]
        price = closes[-1]

        spread = abs(ema_fast - ema_slow) / price if price != 0 else ZERO
        confidence = _clamp(spread * Decimal('150') + Decimal('0.15'))
        confidence = _clamp(confidence * self._regime_damping(regime))

        if ema_fast > ema_slow and price > trend:
            return Signal(
                Side.BUY,
                confidence,
                f'EMA{self.fast}>{self.slow} and price above EMA{self.trend_filter}',
                self.name,
                {'ema_fast': str(ema_fast), 'ema_slow': str(ema_slow), 'price': str(price)},
            )
        if ema_fast < ema_slow and price < trend:
            return Signal(
                Side.SELL,
                confidence,
                f'EMA{self.fast}<{self.slow} and price below EMA{self.trend_filter}',
                self.name,
                {'ema_fast': str(ema_fast), 'ema_slow': str(ema_slow), 'price': str(price)},
            )
        return Signal(
            Side.HOLD,
            ZERO,
            'EMA alignment and trend filter disagree',
            self.name,
            {'ema_fast': str(ema_fast), 'ema_slow': str(ema_slow), 'price': str(price)},
        )


class RSIMeanReversionStrategy(Strategy):
    """RSI oversold/overbought mean-reversion strategy."""

    name = 'rsi_reversion'

    def __init__(
        self,
        period: int = 14,
        oversold: Decimal = Decimal('30'),
        overbought: Decimal = Decimal('70'),
    ):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought

    def generate(
        self,
        candles: list[Candle],
        regime: RegimeClassification | None = None,
    ) -> Signal:
        closes = [c.close for c in candles]
        values = rsi_fn(closes, self.period)
        if not values:
            return Signal(Side.HOLD, ZERO, 'insufficient history for RSI', self.name)

        last = values[-1]
        factor = self._regime_damping(regime)
        # Counter-trend work is dangerous in a strong trend
        if regime is not None and regime.is_trending():
            factor *= Decimal('0.5')

        if last <= self.oversold:
            confidence = (
                _clamp((self.oversold - last) / self.oversold * Decimal('1.5') + Decimal('0.2'))
                * factor
            )
            return Signal(
                Side.BUY,
                _clamp(confidence),
                f'RSI {last:.1f} at/below oversold {self.oversold}',
                self.name,
                {'rsi': str(last)},
            )
        if last >= self.overbought:
            confidence = (
                _clamp(
                    (last - self.overbought) / (Decimal('100') - self.overbought) * Decimal('1.5')
                    + Decimal('0.2')
                )
                * factor
            )
            return Signal(
                Side.SELL,
                _clamp(confidence),
                f'RSI {last:.1f} at/above overbought {self.overbought}',
                self.name,
                {'rsi': str(last)},
            )
        return Signal(
            Side.HOLD,
            ZERO,
            f'RSI {last:.1f} inside neutral band',
            self.name,
            {'rsi': str(last)},
        )


class DonchianBreakoutStrategy(Strategy):
    """Donchian channel breakout (previous N-bar high/low)."""

    name = 'donchian_breakout'

    def __init__(self, period: int = 20):
        self.period = period

    def generate(
        self,
        candles: list[Candle],
        regime: RegimeClassification | None = None,
    ) -> Signal:
        if len(candles) < self.period + 1:
            return Signal(Side.HOLD, ZERO, 'insufficient history', self.name)

        window = candles[-(self.period + 1) : -1]  # exclude the current bar
        upper = max(c.high for c in window)
        lower = min(c.low for c in window)
        price = candles[-1].close
        factor = self._regime_damping(regime)
        if regime is not None and regime.trend == MarketRegime.RANGING:
            factor *= Decimal('0.5')  # false breakouts are common in ranges

        if price > upper and upper != 0:
            distance = (price - upper) / price
            confidence = _clamp(distance * Decimal('200') + Decimal('0.2')) * factor
            return Signal(
                Side.BUY,
                _clamp(confidence),
                f'close {price} broke above {self.period}-bar high {upper}',
                self.name,
                {'upper': str(upper), 'lower': str(lower)},
            )
        if price < lower:
            distance = (lower - price) / price if price != 0 else ZERO
            confidence = _clamp(distance * Decimal('200') + Decimal('0.2')) * factor
            return Signal(
                Side.SELL,
                _clamp(confidence),
                f'close {price} broke below {self.period}-bar low {lower}',
                self.name,
                {'upper': str(upper), 'lower': str(lower)},
            )
        return Signal(
            Side.HOLD,
            ZERO,
            f'close {price} inside [{lower}, {upper}]',
            self.name,
            {'upper': str(upper), 'lower': str(lower)},
        )


# Regime -> strategy suitability weights used by the default ensemble.
DEFAULT_WEIGHTS: dict[MarketRegime, dict[str, Decimal]] = {
    MarketRegime.TRENDING_UP: {
        'ema_trend': Decimal('1.0'),
        'donchian_breakout': Decimal('0.9'),
        'rsi_reversion': Decimal('0.35'),
    },
    MarketRegime.TRENDING_DOWN: {
        'ema_trend': Decimal('1.0'),
        'donchian_breakout': Decimal('0.9'),
        'rsi_reversion': Decimal('0.35'),
    },
    MarketRegime.RANGING: {
        'rsi_reversion': Decimal('1.0'),
        'ema_trend': Decimal('0.35'),
        'donchian_breakout': Decimal('0.25'),
    },
}

UNKNOWN_WEIGHTS: dict[str, Decimal] = {
    'ema_trend': Decimal('0.5'),
    'donchian_breakout': Decimal('0.5'),
    'rsi_reversion': Decimal('0.5'),
}


class EnsembleStrategy(Strategy):
    """Weighted vote across member strategies, gated by regime suitability."""

    name = 'ensemble'

    def __init__(
        self,
        strategies: list[Strategy],
        weights: dict[MarketRegime, dict[str, Decimal]] | None = None,
        threshold: Decimal = Decimal('0.15'),
    ):
        self.strategies = list(strategies)
        self.weights = weights or DEFAULT_WEIGHTS
        self.threshold = threshold

    def generate(
        self,
        candles: list[Candle],
        regime: RegimeClassification | None = None,
    ) -> Signal:
        trend = regime.trend if regime is not None else MarketRegime.UNKNOWN
        weight_map = self.weights.get(trend, UNKNOWN_WEIGHTS)

        members: list[dict] = []
        score = ZERO
        for strategy in self.strategies:
            sig = strategy.generate(candles, regime)
            weight = weight_map.get(strategy.name, Decimal('0.5'))
            contribution = weight * sig.signed_confidence
            score += contribution
            members.append(
                {
                    'strategy': strategy.name,
                    'side': sig.side.value,
                    'confidence': str(sig.confidence),
                    'weight': str(weight),
                    'contribution': str(contribution),
                    'rationale': sig.rationale,
                }
            )

        score = _clamp(score, -ONE, ONE)
        if score > self.threshold:
            side = Side.BUY
        elif score < -self.threshold:
            side = Side.SELL
        else:
            side = Side.HOLD

        if side == Side.HOLD:
            return Signal(
                Side.HOLD,
                _clamp(abs(score)),
                'ensemble score inside no-trade band',
                self.name,
                {'score': str(score), 'members': members},
            )
        return Signal(
            side,
            _clamp(abs(score)),
            f'ensemble score {score:.3f} beyond ±{self.threshold}',
            self.name,
            {'score': str(score), 'members': members},
        )


def default_ensemble() -> EnsembleStrategy:
    """The standard Aurum ensemble: trend, reversion and breakout."""
    return EnsembleStrategy(
        [
            EMATrendStrategy(),
            RSIMeanReversionStrategy(),
            DonchianBreakoutStrategy(),
        ]
    )
