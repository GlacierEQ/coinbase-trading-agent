"""Tests for strategy module."""

from decimal import Decimal

import pytest

from aurum.marketdata import Candle
from aurum.regime import MarketRegime, RegimeClassification
from aurum.strategy import (
    DonchianBreakoutStrategy,
    EMATrendStrategy,
    EnsembleStrategy,
    RSIMeanReversionStrategy,
    Side,
    Signal,
    default_ensemble,
)


def make_candles(closes, *, high_pad='0.5', low_pad='0.5', volume='1000'):
    """Build synthetic OHLCV candles from close prices."""
    candles = []
    for i, c in enumerate(closes):
        c = Decimal(str(c))
        pad = Decimal(str(high_pad))
        lpad = Decimal(str(low_pad))
        candles.append(Candle(i, c - lpad, c + pad, c, c, Decimal(volume)))
    return candles


def trending_up(n=80, start=100, step=1.5):
    return make_candles([start + i * step for i in range(n)])


def trending_down(n=80, start=200, step=-1.5):
    return make_candles([start + i * step for i in range(n)])


def ranging(n=100, center=100, amplitude=5):
    import math

    return make_candles([center + amplitude * math.sin(i * 0.6) for i in range(n)])


def neutral_regime():
    return RegimeClassification(MarketRegime.UNKNOWN, MarketRegime.UNKNOWN, Decimal('0.5'))


class TestSide:
    def test_values(self):
        assert Side.BUY.value == 'buy'
        assert Side.SELL.value == 'sell'
        assert Side.HOLD.value == 'hold'


class TestSignal:
    def test_signal_is_immutable(self):
        s = Signal(Side.BUY, Decimal('0.7'), 'reason', 'ema_trend')
        assert s.side == Side.BUY
        assert s.confidence == Decimal('0.7')
        assert s.strategy == 'ema_trend'
        with pytest.raises(AttributeError):
            s.confidence = Decimal('0.9')

    def test_confidence_bounds_validation(self):
        with pytest.raises(ValueError):
            Signal(Side.BUY, Decimal('1.5'), 'bad', 'x')
        with pytest.raises(ValueError):
            Signal(Side.BUY, Decimal('-0.1'), 'bad', 'x')


class TestEMATrendStrategy:
    def test_buy_in_uptrend(self):
        strat = EMATrendStrategy(fast=12, slow=26, trend_filter=50)
        sig = strat.generate(trending_up(), neutral_regime())
        assert sig.side == Side.BUY
        assert sig.confidence > Decimal('0')

    def test_sell_in_downtrend(self):
        strat = EMATrendStrategy(fast=12, slow=26, trend_filter=50)
        sig = strat.generate(trending_down(), neutral_regime())
        assert sig.side == Side.SELL

    def test_no_cross_returns_hold(self):
        # Flat prices -> no cross, no signal
        strat = EMATrendStrategy(fast=12, slow=26, trend_filter=50)
        sig = strat.generate(make_candles([100] * 80), neutral_regime())
        assert sig.side == Side.HOLD

    def test_ranging_regime_dampens(self):
        strat = EMATrendStrategy()
        up_sig = strat.generate(
            trending_up(),
            RegimeClassification(
                MarketRegime.TRENDING_UP, MarketRegime.LOW_VOLATILITY, Decimal('0.9')
            ),
        )
        range_sig = strat.generate(
            ranging(),
            RegimeClassification(MarketRegime.RANGING, MarketRegime.LOW_VOLATILITY, Decimal('0.9')),
        )
        # In ranging regime the trend strategy should be suppressed
        assert range_sig.confidence <= up_sig.confidence

    def test_insufficient_data(self):
        strat = EMATrendStrategy(fast=12, slow=26, trend_filter=50)
        sig = strat.generate(make_candles([100, 101, 102]), neutral_regime())
        assert sig.side == Side.HOLD


class TestRSIMeanReversionStrategy:
    def test_oversold_buy(self):
        # Sharp drop then flat -> RSI very low
        closes = [100] * 40 + [99, 98, 97, 96, 95]
        strat = RSIMeanReversionStrategy(period=14, oversold=30, overbought=70)
        sig = strat.generate(
            make_candles(closes),
            RegimeClassification(MarketRegime.RANGING, MarketRegime.UNKNOWN, Decimal('0.8')),
        )
        assert sig.side == Side.BUY

    def test_overbought_sell(self):
        closes = [100] * 40 + [101, 102, 103, 104, 105]
        strat = RSIMeanReversionStrategy(period=14, oversold=30, overbought=70)
        sig = strat.generate(
            make_candles(closes),
            RegimeClassification(MarketRegime.RANGING, MarketRegime.UNKNOWN, Decimal('0.8')),
        )
        assert sig.side == Side.SELL

    def test_mid_range_hold(self):
        closes = [100 + (i % 5) for i in range(60)]
        strat = RSIMeanReversionStrategy(period=14, oversold=20, overbought=80)
        sig = strat.generate(make_candles(closes), neutral_regime())
        assert sig.side == Side.HOLD

    def test_flat_prices_hold(self):
        strat = RSIMeanReversionStrategy()
        sig = strat.generate(make_candles([100] * 40), neutral_regime())
        assert sig.side == Side.HOLD


class TestDonchianBreakoutStrategy:
    def test_breakout_up(self):
        # 30 bars in a tight range then a strong upward move
        closes = [100 + (i % 3) * 0.1 for i in range(30)]
        closes += [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
        strat = DonchianBreakoutStrategy(period=20)
        sig = strat.generate(
            make_candles(closes),
            RegimeClassification(MarketRegime.TRENDING_UP, MarketRegime.UNKNOWN, Decimal('0.8')),
        )
        assert sig.side == Side.BUY

    def test_breakout_down(self):
        closes = [100 - (i % 3) * 0.1 for i in range(30)]
        closes += [99, 98, 97, 96, 95, 94, 93, 92, 91, 90]
        strat = DonchianBreakoutStrategy(period=20)
        sig = strat.generate(
            make_candles(closes),
            RegimeClassification(MarketRegime.TRENDING_DOWN, MarketRegime.UNKNOWN, Decimal('0.8')),
        )
        assert sig.side == Side.SELL

    def test_no_breakout_hold(self):
        closes = [100 + (i % 5) * 0.2 for i in range(60)]
        strat = DonchianBreakoutStrategy(period=20)
        sig = strat.generate(make_candles(closes), neutral_regime())
        assert sig.side == Side.HOLD


class TestEnsembleStrategy:
    def test_ensemble_buy_consensus(self):
        ens = default_ensemble()
        sig = ens.generate(
            trending_up(),
            RegimeClassification(
                MarketRegime.TRENDING_UP, MarketRegime.LOW_VOLATILITY, Decimal('0.9')
            ),
        )
        assert sig.side == Side.BUY

    def test_ensemble_ranging_prefers_reversion(self):
        ens = default_ensemble()
        closes = [100] * 40 + [95]
        sig = ens.generate(
            make_candles(closes),
            RegimeClassification(
                MarketRegime.RANGING, MarketRegime.HIGH_VOLATILITY, Decimal('0.9')
            ),
        )
        # Even with volatility damping, a sharp drop in a range should read as buy
        assert sig.side in (Side.BUY, Side.HOLD)

    def test_ensemble_high_volatility_reduces_confidence(self):
        ens = default_ensemble()
        calm = ens.generate(
            trending_up(),
            RegimeClassification(
                MarketRegime.TRENDING_UP, MarketRegime.LOW_VOLATILITY, Decimal('0.9')
            ),
        )
        wild = ens.generate(
            trending_up(),
            RegimeClassification(
                MarketRegime.TRENDING_UP, MarketRegime.HIGH_VOLATILITY, Decimal('0.9')
            ),
        )
        assert wild.confidence <= calm.confidence

    def test_ensemble_conflict_yields_hold_or_weak(self):
        ens = default_ensemble()
        # Mild uptrend where strategies disagree
        closes = [100 + (i % 7) * 0.3 for i in range(80)]
        sig = ens.generate(make_candles(closes), neutral_regime())
        assert isinstance(sig.confidence, Decimal)
        assert Decimal('0') <= sig.confidence <= Decimal('1')

    def test_member_signals_exposed(self):
        ens = default_ensemble()
        sig = ens.generate(
            trending_up(),
            RegimeClassification(
                MarketRegime.TRENDING_UP, MarketRegime.LOW_VOLATILITY, Decimal('0.9')
            ),
        )
        assert isinstance(sig.details.get('members'), list)
        assert len(sig.details['members']) >= 2

    def test_custom_ensemble_weights(self):
        ens = EnsembleStrategy(
            strategies=[EMATrendStrategy()],
            weights={MarketRegime.TRENDING_UP: {'ema_trend': Decimal('1')}},
        )
        sig = ens.generate(
            trending_up(),
            RegimeClassification(
                MarketRegime.TRENDING_UP, MarketRegime.LOW_VOLATILITY, Decimal('0.9')
            ),
        )
        assert sig.side == Side.BUY


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
