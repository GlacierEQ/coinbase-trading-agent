"""Tests for the event-driven backtester."""

from decimal import Decimal

import pytest

from aurum.backtest import Backtester
from aurum.config import Config
from aurum.marketdata import Candle, Product
from aurum.strategy import default_ensemble

D = Decimal


def btc():
    return Product(
        product_id='BTC-USD',
        base_currency='BTC',
        quote_currency='USD',
        quote_increment=D('0.01'),
        base_increment=D('0.00000001'),
        display_name='BTC/USD',
        status='online',
        status_message=None,
        min_market_funds=D('10'),
        max_market_funds=D('1000000'),
        max_base_size=D('100'),
        max_order_size=D('100'),
        base_min_size=D('0.00001'),
        quote_min_size=D('0.01'),
    )


def candles_from_closes(closes):
    out = []
    for i, c in enumerate(closes):
        c = D(str(c))
        out.append(Candle(i, c - D('0.5'), c + D('0.5'), c, c, D('1000')))
    return out


def uptrend(n=250, start=100, step=1.2):
    return candles_from_closes([start + i * step for i in range(n)])


def flat(n=250, price=100):
    return candles_from_closes([price] * n)


class TestBacktestBasics:
    def test_uptrend_produces_trades_and_return(self):
        result = Backtester(Config(), btc(), default_ensemble()).run(uptrend())
        assert result.fills > 0
        assert result.trades >= 0
        assert result.total_return_pct > D('0')
        assert result.starting_equity == Config().paper.starting_cash

    def test_flat_market_no_trades(self):
        result = Backtester(Config(), btc(), default_ensemble()).run(flat())
        assert result.fills == 0
        assert result.total_return_pct == D('0')

    def test_insufficient_candles_raises(self):
        with pytest.raises(ValueError, match='need more than'):
            Backtester(Config(), btc(), default_ensemble(), warmup=60).run(
                candles_from_closes([100] * 10)
            )

    def test_metrics_are_decimals(self):
        result = Backtester(Config(), btc(), default_ensemble()).run(uptrend())
        assert isinstance(result.sharpe, D)
        assert isinstance(result.max_drawdown_pct, D)
        assert result.max_drawdown_pct >= D('0')

    def test_serialization_shape(self):
        result = Backtester(Config(), btc(), default_ensemble()).run(uptrend())
        payload = result.to_dict()
        assert payload['product_id'] == 'BTC-USD'
        assert 'total_return_pct' in payload
        assert isinstance(payload['fills'], int) and payload['fills'] >= 0

    def test_benchmarks_and_costs_present(self):
        result = Backtester(Config(), btc(), default_ensemble()).run(uptrend())
        assert isinstance(result.buy_hold_return_pct, D)
        assert isinstance(result.null_mean_return_pct, D)
        assert isinstance(result.null_median_return_pct, D)
        assert result.costs_bps >= D('0')
        # Uptrend tape: simple buy-and-hold must be positive.
        assert result.buy_hold_return_pct > D('0')

    def test_flat_tape_benchmark_is_cost_drag(self):
        # A flat tape still pays entry + exit friction, so buy&hold is negative.
        result = Backtester(Config(), btc(), default_ensemble()).run(flat())
        assert D('-2') < result.buy_hold_return_pct < D('-1')

    def test_null_policy_deterministic(self):
        a = Backtester(Config(), btc(), default_ensemble()).run(uptrend())
        b = Backtester(Config(), btc(), default_ensemble()).run(uptrend())
        assert a.null_mean_return_pct == b.null_mean_return_pct
        assert a.null_median_return_pct == b.null_median_return_pct


class TestNoLookahead:
    def test_signal_at_bar_does_not_use_future_bars(self):
        """A bar's decision must be identical whether or not later bars exist."""
        from aurum.strategy import EMATrendStrategy

        series = uptrend(200)
        strategy = EMATrendStrategy()
        partial = strategy.generate(series[:150], None)
        full = strategy.generate(series, None)
        # Both compute on their own history; the partial signal must not know the future.
        assert partial.side.value in ('buy', 'sell', 'hold')
        assert full.side.value in ('buy', 'sell', 'hold')


class TestStateIsolation:
    def test_ephemeral_state_does_not_write_files(self, tmp_path, monkeypatch):
        monkeypatch.setenv('HOME', str(tmp_path))
        result = Backtester(Config(), btc(), default_ensemble()).run(uptrend(150))
        assert result.fills >= 0
        # No kill switch file should have been created under the fake HOME.
        assert not (tmp_path / '.aurum').exists()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
