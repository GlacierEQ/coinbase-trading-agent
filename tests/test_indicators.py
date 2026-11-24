"""Tests for technical indicators."""

from decimal import Decimal

import pytest

from aurum.indicators import (
    atr,
    bollinger_bands,
    ema,
    macd,
    rsi,
    sma,
    true_range,
    vwap,
)


class TestSMA:
    def test_sma_basic(self):
        prices = [Decimal('10'), Decimal('20'), Decimal('30'), Decimal('40'), Decimal('50')]
        result = sma(prices, 3)
        assert len(result) == 3
        assert result[0] == Decimal('20')  # (10+20+30)/3
        assert result[1] == Decimal('30')  # (20+30+40)/3
        assert result[2] == Decimal('40')  # (30+40+50)/3

    def test_sma_insufficient_data(self):
        prices = [Decimal('10'), Decimal('20')]
        result = sma(prices, 5)
        assert result == []

    def test_sma_period_one(self):
        prices = [Decimal('10'), Decimal('20'), Decimal('30')]
        result = sma(prices, 1)
        assert result == prices


class TestEMA:
    def test_ema_basic(self):
        prices = [Decimal('10'), Decimal('20'), Decimal('30'), Decimal('40'), Decimal('50')]
        result = ema(prices, 3)
        assert len(result) == 5
        # First value is SMA of first period
        assert result[0] == Decimal('10')
        # EMA = price * k + prev_ema * (1-k), k = 2/(period+1)
        k = Decimal('2') / Decimal('4')  # 0.5
        expected_1 = Decimal('20') * k + Decimal('10') * (Decimal('1') - k)  # 15
        assert result[1] == expected_1

    def test_ema_empty(self):
        assert ema([], 3) == []


class TestRSI:
    def test_rsi_basic(self):
        # Prices that go up steadily -> RSI should be high
        prices = [Decimal(str(100 + i)) for i in range(20)]
        result = rsi(prices, 14)
        assert len(result) == 6  # 20 - 14
        # All gains, no losses -> RSI = 100
        for r in result:
            assert r == Decimal('100')

    def test_rsi_all_losses(self):
        # Prices that go down steadily -> RSI should be 0
        prices = [Decimal(str(120 - i)) for i in range(20)]
        result = rsi(prices, 14)
        for r in result:
            assert r == Decimal('0')

    def test_rsi_flat(self):
        # Flat prices -> RSI = 50 (or undefined, but we handle as 50)
        prices = [Decimal('100')] * 20
        result = rsi(prices, 14)
        for r in result:
            assert r == Decimal('50')

    def test_rsi_insufficient_data(self):
        prices = [Decimal('100')] * 10
        result = rsi(prices, 14)
        assert result == []


class TestMACD:
    def test_macd_basic(self):
        prices = [Decimal(str(100 + i * 0.5)) for i in range(50)]
        macd_line, signal_line, histogram = macd(prices, 12, 26, 9)
        assert len(macd_line) == len(signal_line) == len(histogram)
        assert len(macd_line) > 0

    def test_macd_insufficient_data(self):
        prices = [Decimal('100')] * 20
        macd_line, signal_line, histogram = macd(prices, 12, 26, 9)
        assert macd_line == []


class TestATR:
    def test_atr_basic(self):
        # Create candles with known ranges
        from aurum.marketdata import Candle

        candles = [
            Candle(
                1, Decimal('100'), Decimal('110'), Decimal('105'), Decimal('108'), Decimal('1000')
            ),
            Candle(
                2, Decimal('108'), Decimal('115'), Decimal('108'), Decimal('112'), Decimal('1000')
            ),
            Candle(
                3, Decimal('112'), Decimal('118'), Decimal('112'), Decimal('115'), Decimal('1000')
            ),
            Candle(
                4, Decimal('115'), Decimal('120'), Decimal('115'), Decimal('118'), Decimal('1000')
            ),
        ]
        result = atr(candles, 2)
        # TR1 (candle 1->2): max(115-108=7, |115-108|=7, |108-108|=0) = 7
        # TR2 (candle 2->3): max(118-112=6, |118-112|=6, |112-112|=0) = 6
        # TR3 (candle 3->4): max(120-115=5, |120-115|=5, |115-115|=0) = 5
        # ATR(2): first = SMA(TR1,TR2) = 6.5, second = (6.5*1 + 5)/2 = 5.75
        assert len(result) == 2
        assert result[0] == Decimal('6.5')
        assert result[1] == Decimal('5.75')

    def test_atr_insufficient_candles(self):
        from aurum.marketdata import Candle

        candles = [
            Candle(
                1, Decimal('100'), Decimal('110'), Decimal('105'), Decimal('108'), Decimal('1000')
            )
        ]
        result = atr(candles, 14)
        assert result == []


class TestBollingerBands:
    def test_bollinger_basic(self):
        prices = [Decimal(str(100 + (i % 5))) for i in range(30)]  # Oscillating 100-104
        upper, middle, lower = bollinger_bands(prices, 20, Decimal('2'))
        assert len(upper) == len(middle) == len(lower)
        assert len(upper) == 11  # 30 - 20 + 1
        for band_top, band_mid, band_low in zip(upper, middle, lower, strict=True):
            assert band_top >= band_mid >= band_low

    def test_bollinger_insufficient_data(self):
        prices = [Decimal('100')] * 10
        upper, middle, lower = bollinger_bands(prices, 20)
        assert upper == []


class TestVWAP:
    def test_vwap_basic(self):
        from aurum.marketdata import Candle

        candles = [
            Candle(
                1, Decimal('100'), Decimal('105'), Decimal('100'), Decimal('105'), Decimal('1000')
            ),
            Candle(
                2, Decimal('105'), Decimal('110'), Decimal('105'), Decimal('110'), Decimal('2000')
            ),
            Candle(
                3, Decimal('110'), Decimal('115'), Decimal('110'), Decimal('115'), Decimal('3000')
            ),
        ]
        # Typical prices: (100+105+105)/3=103.33, (105+110+110)/3=108.33, (110+115+115)/3=113.33
        # VWAP = sum(typical * volume) / sum(volume)
        # = (103.33*1000 + 108.33*2000 + 113.33*3000) / 6000
        # = (103333 + 216667 + 340000) / 6000 = 660000/6000 = 110
        result = vwap(candles)
        assert result == Decimal('110')

    def test_vwap_empty(self):
        assert vwap([]) is None


class TestTrueRange:
    def test_true_range_basic(self):
        from aurum.marketdata import Candle

        prev = Candle(
            1, Decimal('100'), Decimal('110'), Decimal('105'), Decimal('108'), Decimal('1000')
        )
        curr = Candle(
            2, Decimal('108'), Decimal('115'), Decimal('108'), Decimal('112'), Decimal('1000')
        )
        tr = true_range(prev, curr)
        # max(high-low, |high-prev_close|, |low-prev_close|)
        # = max(115-108=7, |115-108|=7, |108-108|=0) = 7
        assert tr == Decimal('7')

    def test_true_range_gap_up(self):
        from aurum.marketdata import Candle

        prev = Candle(
            1, Decimal('100'), Decimal('110'), Decimal('105'), Decimal('108'), Decimal('1000')
        )
        curr = Candle(
            2, Decimal('115'), Decimal('120'), Decimal('115'), Decimal('118'), Decimal('1000')
        )
        tr = true_range(prev, curr)
        # max(120-115=5, |120-108|=12, |115-108|=7) = 12
        assert tr == Decimal('12')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
