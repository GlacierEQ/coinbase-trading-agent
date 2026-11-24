"""Market regime detection for adaptive strategy selection."""

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

from aurum.indicators import atr, ema
from aurum.marketdata import Candle


class MarketRegime(Enum):
    """Market regime classification."""

    TRENDING_UP = 'trending_up'
    TRENDING_DOWN = 'trending_down'
    RANGING = 'ranging'
    HIGH_VOLATILITY = 'high_volatility'
    LOW_VOLATILITY = 'low_volatility'
    UNKNOWN = 'unknown'


@dataclass(frozen=True)
class RegimeClassification:
    """Complete market regime classification."""

    trend: MarketRegime
    volatility: MarketRegime
    confidence: Decimal  # 0-1

    def is_trending(self) -> bool:
        return self.trend in (MarketRegime.TRENDING_UP, MarketRegime.TRENDING_DOWN)

    def is_ranging(self) -> bool:
        return self.trend == MarketRegime.RANGING

    def is_favorable_for_trend(self) -> bool:
        return self.is_trending() and self.volatility != MarketRegime.HIGH_VOLATILITY

    def is_favorable_for_mean_reversion(self) -> bool:
        return self.is_ranging() and self.volatility != MarketRegime.LOW_VOLATILITY


def detect_trend(
    prices: list[Decimal],
    ema_fast: list[Decimal],
    ema_slow: list[Decimal],
) -> MarketRegime:
    """Detect trend regime from price and EMA alignment."""
    if len(prices) < 2 or len(ema_fast) < 2 or len(ema_slow) < 2:
        return MarketRegime.UNKNOWN

    # Align EMAs to price index (EMA arrays start at 0, same as prices)
    # Check EMA alignment: fast > slow = uptrend, fast < slow = downtrend
    fast_above_slow = 0
    slow_above_fast = 0
    crosses = 0

    for i in range(1, min(len(ema_fast), len(ema_slow))):
        if ema_fast[i] > ema_slow[i]:
            fast_above_slow += 1
        elif ema_fast[i] < ema_slow[i]:
            slow_above_fast += 1

        # Count crosses
        prev_fast_above = ema_fast[i - 1] > ema_slow[i - 1]
        curr_fast_above = ema_fast[i] > ema_slow[i]
        if prev_fast_above != curr_fast_above:
            crosses += 1

    total = fast_above_slow + slow_above_fast
    if total == 0:
        return MarketRegime.UNKNOWN

    fast_pct = fast_above_slow / total
    cross_rate = crosses / total if total > 0 else 0

    # High cross rate = ranging
    if cross_rate > 0.3:
        return MarketRegime.RANGING

    # Strong directional bias
    if fast_pct > 0.7:
        return MarketRegime.TRENDING_UP
    elif fast_pct < 0.3:
        return MarketRegime.TRENDING_DOWN

    return MarketRegime.RANGING


def detect_volatility_regime(
    atr_values: list[Decimal],
    lookback: int = 20,
    high_threshold_pct: Decimal = Decimal('0.75'),
    low_threshold_pct: Decimal = Decimal('0.25'),
) -> MarketRegime:
    """Detect volatility regime from ATR percentile."""
    if len(atr_values) < lookback:
        return MarketRegime.UNKNOWN

    recent_atr = atr_values[-lookback:]
    current_atr = recent_atr[-1]

    # Calculate percentile of current ATR in recent history
    sorted_atr = sorted(recent_atr)
    below_count = sum(1 for v in sorted_atr if v < current_atr)
    percentile = Decimal(below_count) / Decimal(len(sorted_atr))

    if percentile >= high_threshold_pct:
        return MarketRegime.HIGH_VOLATILITY
    elif percentile <= low_threshold_pct:
        return MarketRegime.LOW_VOLATILITY

    return MarketRegime.UNKNOWN


def classify_market_regime(
    prices: list[Decimal],
    candles: list[Candle],
    trend_ema_fast: int = 12,
    trend_ema_slow: int = 26,
    vol_lookback: int = 20,
) -> RegimeClassification:
    """Full market regime classification combining trend and volatility."""
    ema_fast = ema(prices, trend_ema_fast)
    ema_slow = ema(prices, trend_ema_slow)
    atr_values = atr(candles, 14)

    trend = detect_trend(prices, ema_fast, ema_slow)
    volatility = detect_volatility_regime(atr_values, vol_lookback)

    # Confidence based on how decisive the signals are
    confidence = Decimal('0.5')
    if trend != MarketRegime.UNKNOWN and volatility != MarketRegime.UNKNOWN:
        confidence = Decimal('0.8')
    elif trend != MarketRegime.UNKNOWN or volatility != MarketRegime.UNKNOWN:
        confidence = Decimal('0.6')

    return RegimeClassification(
        trend=trend,
        volatility=volatility,
        confidence=confidence,
    )


class RegimeDetector:
    """Stateful regime detector with history."""

    def __init__(
        self,
        trend_ema_fast: int = 12,
        trend_ema_slow: int = 26,
        vol_lookback: int = 20,
    ):
        self.trend_ema_fast = trend_ema_fast
        self.trend_ema_slow = trend_ema_slow
        self.vol_lookback = vol_lookback
        self._history: list[RegimeClassification] = []

    def update(self, prices: list[Decimal], candles: list[Candle]) -> RegimeClassification:
        """Update regime with new data."""
        regime = classify_market_regime(
            prices, candles, self.trend_ema_fast, self.trend_ema_slow, self.vol_lookback
        )
        self._history.append(regime)
        # Keep last 100 classifications
        if len(self._history) > 100:
            self._history = self._history[-100:]
        return regime

    def get_current(self) -> RegimeClassification | None:
        return self._history[-1] if self._history else None

    def get_history(self) -> list[RegimeClassification]:
        return self._history.copy()

    def get_regime_persistence(self, regime: MarketRegime, min_bars: int = 5) -> bool:
        """Check if a regime has persisted for minimum bars."""
        if len(self._history) < min_bars:
            return False
        recent = self._history[-min_bars:]
        return all(r.trend == regime or r.volatility == regime for r in recent)
