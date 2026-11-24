"""Tests for risk management."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from aurum.config import Config, RiskConfig
from aurum.marketdata import Product
from aurum.portfolio import Portfolio
from aurum.risk import RiskManager
from aurum.strategy import Side, Signal

D = Decimal


def btc(**overrides):
    fields = {
        'product_id': 'BTC-USD',
        'base_currency': 'BTC',
        'quote_currency': 'USD',
        'quote_increment': D('0.01'),
        'base_increment': D('0.00000001'),
        'display_name': 'BTC/USD',
        'status': 'online',
        'status_message': None,
        'min_market_funds': D('10'),
        'max_market_funds': D('1000000'),
        'max_base_size': D('100'),
        'max_order_size': D('100'),
        'base_min_size': D('0.00001'),
        'quote_min_size': D('0.01'),
    }
    fields.update(overrides)
    return Product(**fields)


def buy(confidence='0.8'):
    return Signal(Side.BUY, D(confidence), 'test', 'test')


def sell(confidence='0.8'):
    return Signal(Side.SELL, D(confidence), 'test', 'test')


@pytest.fixture
def state_dir(tmp_path):
    return tmp_path / 'aurum-state'


@pytest.fixture
def clock():
    now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)
    return lambda: now


class TestSizing:
    def test_fixed_fractional_default(self, state_dir, clock):
        config = Config()
        portfolio = Portfolio(D('100000'))
        rm = RiskManager(config, portfolio, state_dir, clock)
        qty = rm.size_quantity(btc(), D('50000'))
        # 10% of 100k = 10k notional -> 0.2 BTC
        assert qty == D('0.2')

    def test_sizing_respects_notional_cap(self, state_dir, clock):
        config = Config()
        portfolio = Portfolio(D('1000'))
        rm = RiskManager(config, portfolio, state_dir, clock)
        qty = rm.size_quantity(btc(), D('100'))
        assert qty * D('100') <= D('1000') * D('0.10')

    def test_below_minimum_size_returns_zero(self, state_dir, clock):
        config = Config()
        portfolio = Portfolio(D('1'))  # tiny equity
        rm = RiskManager(config, portfolio, state_dir, clock)
        qty = rm.size_quantity(btc(), D('50000'))
        assert qty == D('0')

    def test_atr_sizing_uses_stop(self, state_dir, clock):
        config = Config(risk=RiskConfig(position_sizing='atr', atr_multiplier=D('2.0')))
        portfolio = Portfolio(D('100000'))
        rm = RiskManager(config, portfolio, state_dir, clock)
        qty = rm.size_quantity(btc(), D('50000'), atr_value=D('1000'))
        # risk_amount = 10k; stop = 2000 -> 5 BTC; capped by 10k notional -> 0.2
        assert qty == D('0.2')

    def test_atr_sizing_small_stop(self, state_dir, clock):
        config = Config(risk=RiskConfig(position_sizing='atr', atr_multiplier=D('1.0')))
        portfolio = Portfolio(D('100000'))
        rm = RiskManager(config, portfolio, state_dir, clock)
        qty = rm.size_quantity(btc(), D('50000'), atr_value=D('100'))
        # risk 10k / stop 100 = 100 BTC -> capped to 0.2 by notional cap
        assert qty == D('0.2')

    def test_kelly_capped_negative_edge_zero(self, state_dir, clock):
        config = Config(risk=RiskConfig(position_sizing='kelly_capped'))
        portfolio = Portfolio(D('100000'))
        rm = RiskManager(config, portfolio, state_dir, clock)
        qty = rm.size_quantity(btc(), D('50000'), win_rate=D('0.3'), payoff=D('1.0'))
        # kelly = (0.3*1 - 0.7)/1 = -0.4 -> no trade
        assert qty == D('0')


class TestGates:
    def test_hold_signal_denied(self, state_dir, clock):
        rm = RiskManager(Config(), Portfolio(D('10000')), state_dir, clock)
        decision = rm.evaluate(Signal(Side.HOLD, D('0'), 'x', 't'), btc(), D('100'))
        assert decision.allowed is False

    def test_buy_allowed(self, state_dir, clock):
        rm = RiskManager(Config(), Portfolio(D('10000')), state_dir, clock)
        decision = rm.evaluate(buy(), btc(), D('100'))
        assert decision.allowed is True
        assert decision.quantity > 0

    def test_sell_without_position_denied(self, state_dir, clock):
        rm = RiskManager(Config(), Portfolio(D('10000')), state_dir, clock)
        decision = rm.evaluate(sell(), btc(), D('100'))
        assert decision.allowed is False
        assert 'no position' in decision.reason

    def test_sell_limited_to_holding(self, state_dir, clock):
        config = Config()
        portfolio = Portfolio(D('100000'))
        portfolio.apply_fill(
            __import__('aurum.portfolio', fromlist=['Fill']).Fill(
                fill_id='f',
                product_id='BTC-USD',
                side='buy',
                quantity=D('1'),
                price=D('50000'),
                fee=D('0'),
            )
        )
        rm = RiskManager(config, portfolio, state_dir, clock)
        decision = rm.evaluate(sell(), btc(), D('50000'))
        assert decision.allowed is True
        assert decision.quantity <= D('1')

    def test_insufficient_cash_for_minimum_denied(self, state_dir, clock):
        config = Config()
        portfolio = Portfolio(D('0.0001'))  # cannot afford the minimum size
        rm = RiskManager(config, portfolio, state_dir, clock)
        decision = rm.evaluate(buy(), btc(), D('50000'))
        assert decision.allowed is False
        assert decision.quantity == D('0')

    def test_cash_constrained_buy_scales_down(self, state_dir, clock):
        from aurum.portfolio import Fill

        config = Config()
        portfolio = Portfolio(D('100000'))
        # Hold 1 BTC so total equity is large while cash is small.
        portfolio.apply_fill(
            Fill(
                fill_id='f',
                product_id='BTC-USD',
                side='buy',
                quantity=D('1'),
                price=D('97500'),
                fee=D('0'),
            )
        )
        portfolio.cash = D('2500')
        rm = RiskManager(config, portfolio, state_dir, clock)
        decision = rm.evaluate(buy(), btc(), D('100000'))
        assert decision.allowed is True
        # Cash-constrained: full size was ~0.1025 BTC; must fit within cash.
        assert D('0') < decision.quantity < D('0.1025')
        assert decision.quantity * D('100000') <= D('2500')


class TestCircuitBreakers:
    def test_daily_loss_trips(self, state_dir):
        now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)
        config = Config()
        portfolio = Portfolio(D('10000'))
        rm = RiskManager(config, portfolio, state_dir, lambda: now)
        # First evaluation sets the daily baseline.
        rm.evaluate(buy(), btc(), D('100'))
        assert rm.is_tripped() is False
        # Simulate a 6% loss (limit 5%) on the same day.
        portfolio.cash = D('9400')
        decision = rm.evaluate(buy(), btc(), D('100'))
        assert decision.allowed is False
        assert rm.is_tripped() is True
        assert 'daily loss' in (rm.kill_reason() or '')

    def test_drawdown_trips_and_is_sticky(self, state_dir, clock):
        config = Config()
        portfolio = Portfolio(D('100000'))
        rm = RiskManager(config, portfolio, state_dir, clock)
        rm.evaluate(buy(), btc(), D('100'))  # peak = 100k
        portfolio.cash = D('80000')  # 20% drawdown > 15%
        decision = rm.evaluate(buy(), btc(), D('100'))
        assert decision.allowed is False
        assert rm.is_tripped() is True
        # A fresh manager reading the same state dir must also see the trip.
        rm2 = RiskManager(config, portfolio, state_dir, clock)
        assert rm2.is_tripped() is True

    def test_clear_kill_switch_restores_trading(self, state_dir, clock):
        rm = RiskManager(Config(), Portfolio(D('10000')), state_dir, clock)
        rm.trip('manual')
        assert rm.is_tripped()
        rm.clear_kill_switch()
        assert rm.is_tripped() is False
        decision = rm.evaluate(buy(), btc(), D('100'))
        assert decision.allowed is True


class TestPersistence:
    def test_state_survives_new_manager(self, state_dir, clock):
        config = Config()
        portfolio = Portfolio(D('100000'))
        rm = RiskManager(config, portfolio, state_dir, clock)
        rm.evaluate(buy(), btc(), D('100'))
        assert (state_dir / 'risk_state.json').exists()
        rm2 = RiskManager(config, portfolio, state_dir, clock)
        assert rm2._state['daily_date'] == '2026-11-24'

    def test_daily_baseline_resets_next_day(self, state_dir):
        morning = datetime(2026, 11, 24, 9, 0, 0, tzinfo=UTC)
        next_day = datetime(2026, 11, 25, 9, 0, 0, tzinfo=UTC)
        config = Config()
        portfolio = Portfolio(D('100000'))
        rm = RiskManager(config, portfolio, state_dir, lambda: morning)
        rm.evaluate(buy(), btc(), D('100'))
        portfolio.cash = D('90000')  # 10% loss, would trip if same day
        rm2 = RiskManager(config, portfolio, state_dir, lambda: next_day)
        decision = rm2.evaluate(buy(), btc(), D('100'))
        assert rm2._state['daily_date'] == '2026-11-25'
        # New day resets the baseline, so no daily-loss trip.
        assert decision.allowed is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
