"""Tests for market regime detection."""

from decimal import Decimal

import pytest

from aurum.indicators import ema
from aurum.marketdata import Candle
from aurum.regime import (
    MarketRegime,
    RegimeDetector,
    classify_market_regime,
    detect_trend,
    detect_volatility_regime,
)


class TestMarketRegime:
    def test_regime_enum_values(self):
        assert MarketRegime.TRENDING_UP.value == 'trending_up'
        assert MarketRegime.TRENDING_DOWN.value == 'trending_down'
        assert MarketRegime.RANGING.value == 'ranging'
        assert MarketRegime.HIGH_VOLATILITY.value == 'high_volatility'
        assert MarketRegime.LOW_VOLATILITY.value == 'low_volatility'
        assert MarketRegime.UNKNOWN.value == 'unknown'


class TestDetectTrend:
    def test_uptrend_ema_alignment(self):
        # Prices consistently rising, EMAs aligned bullish
        prices = [Decimal(str(100 + i * 2)) for i in range(50)]
        ema_fast = ema(prices, 12)
        ema_slow = ema(prices, 26)
        regime = detect_trend(prices, ema_fast, ema_slow)
        assert regime == MarketRegime.TRENDING_UP

    def test_downtrend_ema_alignment(self):
        # Prices consistently falling, EMAs aligned bearish
        prices = [Decimal(str(200 - i * 2)) for i in range(50)]
        ema_fast = ema(prices, 12)
        ema_slow = ema(prices, 26)
        regime = detect_trend(prices, ema_fast, ema_slow)
        assert regime == MarketRegime.TRENDING_DOWN

    def test_ranging_mixed_emas(self):
        # Oscillating prices around a center, EMAs crossing frequently
        # Create a clear ranging pattern: sine wave
        import math

        prices = [Decimal(str(100 + 10 * math.sin(i * 0.5))) for i in range(100)]
        ema_fast = ema(prices, 12)
        ema_slow = ema(prices, 26)
        regime = detect_trend(prices, ema_fast, ema_slow)
        assert regime == MarketRegime.RANGING


class TestDetectVolatilityRegime:
    def test_high_volatility(self):
        from aurum.indicators import atr

        # Create candles with increasing ranges (high volatility at the end)
        candles = []
        base = Decimal('100')
        for i in range(50):
            # First half: small ranges, second half: large ranges
            if i < 25:
                rng = Decimal('1')
            else:
                rng = Decimal('10')  # 10x larger
            candles.append(Candle(i, base, base + rng, base, base + rng / 2, Decimal('1000')))
            base += Decimal('0.1')
        atr_values = atr(candles, 14)
        regime = detect_volatility_regime(atr_values, lookback=20)
        assert regime == MarketRegime.HIGH_VOLATILITY

    def test_low_volatility(self):
        from aurum.indicators import atr

        # Create candles with decreasing ranges (low volatility at the end)
        candles = []
        base = Decimal('100')
        for i in range(50):
            # First half: large ranges, second half: small ranges
            if i < 25:
                rng = Decimal('10')
            else:
                rng = Decimal('1')  # 10x smaller
            candles.append(Candle(i, base, base + rng, base, base + rng / 2, Decimal('1000')))
            base += Decimal('0.1')
        atr_values = atr(candles, 14)
        regime = detect_volatility_regime(atr_values, lookback=20)
        assert regime == MarketRegime.LOW_VOLATILITY

    def test_insufficient_atr_data(self):
        atr_values = [Decimal('1')]
        regime = detect_volatility_regime(atr_values, lookback=20)
        assert regime == MarketRegime.UNKNOWN


class TestClassifyMarketRegime:
    def test_full_classification_trending_up_low_vol(self):
        # Steady uptrend with low volatility
        prices = [Decimal(str(100 + i * 0.5)) for i in range(100)]
        candles = [
            Candle(
                i,
                Decimal(str(100 + i * 0.5)),
                Decimal(str(100 + i * 0.5 + 1)),
                Decimal(str(100 + i * 0.5)),
                Decimal(str(100 + i * 0.5 + 0.5)),
                Decimal('1000'),
            )
            for i in range(100)
        ]
        result = classify_market_regime(prices, candles)
        assert result.trend == MarketRegime.TRENDING_UP
        assert result.volatility in (MarketRegime.LOW_VOLATILITY, MarketRegime.UNKNOWN)

    def test_full_classification_ranging_high_vol(self):
        # Wide ranging market with increasing volatility at the end
        import math

        prices = []
        candles = []
        for i in range(100):
            center = Decimal(str(round(100 + 20 * math.sin(i * 0.3), 6)))
            prices.append(center)
            # Ranges increase in the second half for high volatility
            if i < 50:
                rng = Decimal('5')
            else:
                rng = Decimal('20')  # 4x larger in second half
            candles.append(
                Candle(
                    i,
                    center - rng / Decimal('2'),
                    center + rng / Decimal('2'),
                    center,
                    center,
                    Decimal('1000'),
                )
            )
        result = classify_market_regime(prices, candles)
        assert result.trend == MarketRegime.RANGING
        assert result.volatility == MarketRegime.HIGH_VOLATILITY


class TestRegimeDetector:
    def test_detector_initialization(self):
        detector = RegimeDetector()
        assert detector.trend_ema_fast == 12
        assert detector.trend_ema_slow == 26
        assert detector.vol_lookback == 20

    def test_detector_update(self):
        detector = RegimeDetector()
        prices = [Decimal(str(100 + i)) for i in range(50)]
        candles = [
            Candle(
                i,
                Decimal(str(100 + i)),
                Decimal(str(101 + i)),
                Decimal(str(100 + i)),
                Decimal(str(100 + i + 0.5)),
                Decimal('1000'),
            )
            for i in range(50)
        ]
        regime = detector.update(prices, candles)
        assert regime.trend == MarketRegime.TRENDING_UP

    def test_detector_history(self):
        detector = RegimeDetector()
        prices = [Decimal(str(100 + i)) for i in range(50)]
        candles = [
            Candle(
                i,
                Decimal(str(100 + i)),
                Decimal(str(101 + i)),
                Decimal(str(100 + i)),
                Decimal(str(100 + i + 0.5)),
                Decimal('1000'),
            )
            for i in range(50)
        ]
        detector.update(prices, candles)
        history = detector.get_history()
        assert len(history) == 1
        assert history[0].trend == MarketRegime.TRENDING_UP


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
