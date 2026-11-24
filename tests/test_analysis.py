"""Tests for market-structure analysis."""

from decimal import Decimal

import pytest

from aurum.analysis import LLMAnalyst, build_structure, describe
from aurum.marketdata import Candle
from aurum.regime import MarketRegime, RegimeClassification

D = Decimal


def make_candles(closes):
    out = []
    for i, c in enumerate(closes):
        c = D(str(c))
        out.append(Candle(i, c - D('0.5'), c + D('0.5'), c, c, D('1000')))
    return out


def uptrend(n=120, start=100, step=1.2):
    return make_candles([start + i * step for i in range(n)])


class TestBuildStructure:
    def test_populates_indicators(self):
        s = build_structure(uptrend(), 'BTC-USD')
        assert s.product_id == 'BTC-USD'
        assert s.price > 0
        assert s.sma_20 is not None
        assert s.sma_50 is not None
        assert s.rsi_14 is not None
        assert s.atr_14 is not None
        assert s.bb_upper is not None and s.bb_lower is not None
        assert s.candle_count == 120

    def test_regime_propagated(self):
        regime = RegimeClassification(
            MarketRegime.TRENDING_UP, MarketRegime.LOW_VOLATILITY, D('0.9')
        )
        s = build_structure(uptrend(), 'BTC-USD', regime)
        assert s.regime.trend == MarketRegime.TRENDING_UP

    def test_atr_pct(self):
        s = build_structure(uptrend(), 'BTC-USD')
        assert s.atr_pct is not None
        assert s.atr_pct > 0

    def test_empty_candles_raise(self):
        with pytest.raises(ValueError):
            build_structure([], 'BTC-USD')


class TestDescribe:
    def test_mentions_product_and_regime(self):
        text = describe(build_structure(uptrend(), 'BTC-USD'))
        assert 'BTC-USD' in text
        assert 'trending up' in text or 'ranging' in text or 'trending down' in text

    def test_mentions_rsi(self):
        text = describe(build_structure(uptrend(), 'BTC-USD'))
        assert 'RSI14' in text

    def test_handles_missing_fields_gracefully(self):
        # Short series -> several indicators missing; must not raise.
        text = describe(build_structure(make_candles([100, 101, 102, 103]), 'BTC-USD'))
        assert isinstance(text, str) and text


class TestLLMAnalyst:
    def test_unconfigured_returns_none(self, monkeypatch):
        for key in ('AURUM_LLM_BASE_URL', 'AURUM_LLM_API_KEY'):
            monkeypatch.delenv(key, raising=False)
        analyst = LLMAnalyst()
        assert analyst.configured is False
        assert analyst.comment(None, 'buy', 'text') is None

    def test_configured_flag(self):
        analyst = LLMAnalyst(base_url='http://127.0.0.1:1/v1', api_key='x')
        assert analyst.configured is True

    def test_failure_returns_none(self, monkeypatch):
        analyst = LLMAnalyst(base_url='http://127.0.0.1:1/v1', api_key='x', timeout=0.2)
        assert analyst.comment(None, 'buy', 'text') is None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
