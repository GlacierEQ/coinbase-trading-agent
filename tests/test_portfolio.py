"""Tests for portfolio accounting."""

from decimal import Decimal

import pytest

from aurum.portfolio import Fill, Portfolio

D = Decimal


def fill(**kwargs):
    defaults = {
        'fill_id': 'f1',
        'product_id': 'BTC-USD',
        'side': 'buy',
        'quantity': D('0.1'),
        'price': D('100'),
        'fee': D('0.6'),
    }
    defaults.update(kwargs)
    return Fill(**defaults)


class TestFill:
    def test_notional_defaults_to_qty_times_price(self):
        f = fill()
        assert f.effective_notional == D('10')

    def test_invalid_side_rejected(self):
        with pytest.raises(ValueError, match='side must be'):
            fill(side='hold')

    def test_nonpositive_quantity_rejected(self):
        with pytest.raises(ValueError):
            fill(quantity=D('0'))

    def test_nonpositive_price_rejected(self):
        with pytest.raises(ValueError):
            fill(price=D('0'))


class TestPortfolioInit:
    def test_starting_cash(self):
        p = Portfolio(D('1000'))
        assert p.cash == D('1000')
        assert p.equity({}) == D('1000')

    def test_negative_cash_rejected(self):
        with pytest.raises(ValueError):
            Portfolio(D('-1'))


class TestBuyAccounting:
    def test_buy_updates_cash_and_position(self):
        p = Portfolio(D('1000'))
        p.apply_fill(fill(quantity=D('0.1'), price=D('100'), fee=D('0.6')))
        assert p.cash == D('989.4')  # 1000 - 10 - 0.6
        pos = p.positions['BTC-USD']
        assert pos.quantity == D('0.1')
        assert pos.average_cost == D('100')

    def test_average_cost_weights(self):
        p = Portfolio(D('10000'))
        p.apply_fill(fill(quantity=D('1'), price=D('100'), fee=D('0')))
        p.apply_fill(fill(quantity=D('1'), price=D('200'), fee=D('0')))
        pos = p.positions['BTC-USD']
        assert pos.quantity == D('2')
        assert pos.average_cost == D('150')

    def test_insufficient_cash_rejected(self):
        p = Portfolio(D('1'))
        with pytest.raises(ValueError, match='insufficient cash'):
            p.apply_fill(fill(quantity=D('1'), price=D('100')))

    def test_fees_accumulate(self):
        p = Portfolio(D('1000'))
        p.apply_fill(fill(fee=D('0.6')))
        p.apply_fill(fill(fee=D('0.4')))
        assert p.fees_paid == D('1.0')


class TestSellAccounting:
    def test_sell_realizes_pnl(self):
        p = Portfolio(D('10000'))
        p.apply_fill(fill(quantity=D('1'), price=D('100'), fee=D('0')))
        p.apply_fill(fill(side='sell', quantity=D('1'), price=D('150'), fee=D('0')))
        assert p.realized_pnl == D('50')
        assert 'BTC-USD' not in p.positions

    def test_partial_sell_keeps_position(self):
        p = Portfolio(D('10000'))
        p.apply_fill(fill(quantity=D('2'), price=D('100'), fee=D('0')))
        p.apply_fill(fill(side='sell', quantity=D('0.5'), price=D('120'), fee=D('0')))
        pos = p.positions['BTC-USD']
        assert pos.quantity == D('1.5')
        assert pos.average_cost == D('100')
        assert pos.realized_pnl == D('10')

    def test_sell_more_than_held_rejected(self):
        p = Portfolio(D('10000'))
        p.apply_fill(fill(quantity=D('1'), price=D('100'), fee=D('0')))
        with pytest.raises(ValueError, match='exceeds held'):
            p.apply_fill(fill(side='sell', quantity=D('2'), price=D('100')))

    def test_sell_without_position_rejected(self):
        p = Portfolio(D('10000'))
        with pytest.raises(ValueError, match='no position to sell'):
            p.apply_fill(fill(side='sell', quantity=D('1'), price=D('100')))


class TestEquityAndPnl:
    def test_equity_marks_to_market(self):
        p = Portfolio(D('1000'))
        p.apply_fill(fill(quantity=D('1'), price=D('100'), fee=D('0')))
        # cash 900 + position 1 * 120 = 1020
        assert p.equity({'BTC-USD': D('120')}) == D('1020')
        assert p.unrealized_pnl({'BTC-USD': D('120')}) == D('20')

    def test_equity_missing_price_raises(self):
        p = Portfolio(D('1000'))
        p.apply_fill(fill(quantity=D('1'), price=D('100'), fee=D('0')))
        with pytest.raises(KeyError):
            p.equity({})

    def test_position_quantity_default_zero(self):
        p = Portfolio(D('1000'))
        assert p.position_quantity('ETH-USD') == D('0')


class TestSerialization:
    def test_round_trip(self):
        p = Portfolio(D('10000'))
        p.apply_fill(fill(quantity=D('1'), price=D('100'), fee=D('0.5')))
        p.apply_fill(fill(side='sell', quantity=D('0.25'), price=D('140'), fee=D('0.2')))
        restored = Portfolio.from_dict(p.to_dict())
        assert restored.cash == p.cash
        assert restored.fees_paid == p.fees_paid
        assert restored.positions['BTC-USD'].quantity == p.positions['BTC-USD'].quantity
        assert restored.realized_pnl == p.realized_pnl
        assert len(restored.fills) == len(p.fills)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
