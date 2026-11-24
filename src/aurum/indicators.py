"""Technical indicators for trading analysis.

All calculations use Decimal for exact arithmetic.
"""

from decimal import Decimal

from aurum.marketdata import Candle


def sma(values: list[Decimal], period: int) -> list[Decimal]:
    """Simple Moving Average."""
    if period <= 0 or len(values) < period:
        return []
    result = []
    for i in range(period - 1, len(values)):
        window = values[i - period + 1 : i + 1]
        avg = sum(window) / Decimal(period)
        result.append(avg)
    return result


def ema(values: list[Decimal], period: int) -> list[Decimal]:
    """Exponential Moving Average."""
    if period <= 0 or not values:
        return []

    k = Decimal('2') / Decimal(period + 1)
    result = [values[0]]  # First EMA = first value (or SMA of first period)

    for i in range(1, len(values)):
        ema_val = values[i] * k + result[-1] * (Decimal('1') - k)
        result.append(ema_val)
    return result


def rsi(prices: list[Decimal], period: int = 14) -> list[Decimal]:
    """Relative Strength Index."""
    if period <= 0 or len(prices) <= period:
        return []

    # Calculate price changes
    changes = [prices[i] - prices[i - 1] for i in range(1, len(prices))]

    # Initial averages (first period)
    gains = [max(c, Decimal('0')) for c in changes[:period]]
    losses = [max(-c, Decimal('0')) for c in changes[:period]]

    avg_gain = sum(gains) / Decimal(period)
    avg_loss = sum(losses) / Decimal(period)

    result = []
    if avg_gain == 0 and avg_loss == 0:
        result.append(Decimal('50'))  # Flat market
    elif avg_loss == 0:
        result.append(Decimal('100'))
    else:
        rs = avg_gain / avg_loss
        result.append(Decimal('100') - Decimal('100') / (Decimal('1') + rs))

    # Subsequent values using Wilder's smoothing
    for i in range(period, len(changes)):
        gain = max(changes[i], Decimal('0'))
        loss = max(-changes[i], Decimal('0'))

        avg_gain = (avg_gain * Decimal(period - 1) + gain) / Decimal(period)
        avg_loss = (avg_loss * Decimal(period - 1) + loss) / Decimal(period)

        if avg_gain == 0 and avg_loss == 0:
            result.append(Decimal('50'))
        elif avg_loss == 0:
            result.append(Decimal('100'))
        else:
            rs = avg_gain / avg_loss
            result.append(Decimal('100') - Decimal('100') / (Decimal('1') + rs))

    return result


def macd(
    prices: list[Decimal],
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> tuple[list[Decimal], list[Decimal], list[Decimal]]:
    """MACD: (MACD line, Signal line, Histogram)."""
    if len(prices) < slow_period:
        return [], [], []

    fast_ema = ema(prices, fast_period)
    slow_ema = ema(prices, slow_period)

    # Align: slow_ema starts later, so we need to offset fast_ema
    offset = slow_period - fast_period
    macd_line = [f - s for f, s in zip(fast_ema[offset:], slow_ema, strict=False)]

    signal_line = ema(macd_line, signal_period)
    histogram = [m - s for m, s in zip(macd_line[-len(signal_line) :], signal_line, strict=False)]

    return macd_line, signal_line, histogram


def true_range(prev: Candle, curr: Candle) -> Decimal:
    """True Range = max(high-low, |high-prev_close|, |low-prev_close|)."""
    high_low = curr.high - curr.low
    high_prev_close = abs(curr.high - prev.close)
    low_prev_close = abs(curr.low - prev.close)
    return max(high_low, high_prev_close, low_prev_close)


def atr(candles: list[Candle], period: int = 14) -> list[Decimal]:
    """Average True Range."""
    if len(candles) <= period:
        return []

    # Calculate true ranges
    trs = [true_range(candles[i - 1], candles[i]) for i in range(1, len(candles))]

    # Initial ATR = SMA of first period TRs
    result = []
    initial_atr = sum(trs[:period]) / Decimal(period)
    result.append(initial_atr)

    # Subsequent ATR using Wilder's smoothing
    for i in range(period, len(trs)):
        atr_val = (result[-1] * Decimal(period - 1) + trs[i]) / Decimal(period)
        result.append(atr_val)

    return result


def bollinger_bands(
    prices: list[Decimal],
    period: int = 20,
    num_std: Decimal = Decimal('2'),
) -> tuple[list[Decimal], list[Decimal], list[Decimal]]:
    """Bollinger Bands: (Upper, Middle/SMA, Lower)."""
    if len(prices) < period:
        return [], [], []

    middle = sma(prices, period)
    upper = []
    lower = []

    for i in range(period - 1, len(prices)):
        window = prices[i - period + 1 : i + 1]
        mean = middle[i - period + 1]
        variance = sum((x - mean) ** 2 for x in window) / Decimal(period)
        std_dev = variance.sqrt() if variance > 0 else Decimal('0')

        upper.append(mean + num_std * std_dev)
        lower.append(mean - num_std * std_dev)

    return upper, middle, lower


def vwap(candles: list[Candle]) -> Decimal | None:
    """Volume Weighted Average Price."""
    if not candles:
        return None

    total_pv = Decimal('0')
    total_volume = Decimal('0')

    for candle in candles:
        typical_price = (candle.high + candle.low + candle.close) / Decimal('3')
        total_pv += typical_price * candle.volume
        total_volume += candle.volume

    if total_volume == 0:
        return None

    return total_pv / total_volume
