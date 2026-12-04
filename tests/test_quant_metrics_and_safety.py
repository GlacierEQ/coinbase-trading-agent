from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

import pytest

from aurum.approval import ApprovalError, ApprovalSigner, intent_from_order
from aurum.config import Config, RiskConfig
from aurum.indicators import ema, macd
from aurum.marketdata import Product
from aurum.portfolio import Portfolio
from aurum.risk import RiskManager
from aurum.strategy import Side, Signal

D = Decimal


def test_quant_metrics_empyrical_parity_and_tail_risk() -> None:
    from aurum.metrics import (
        annual_volatility,
        cagr,
        calmar_ratio,
        conditional_value_at_risk,
        downside_risk,
        fractional_kelly_fraction,
        max_drawdown,
        rolling_pearson_correlation,
        sharpe_ratio,
        sortino_ratio,
        value_at_risk,
        volatility_target_weight,
    )

    rets = [0.02, -0.01, 0.03, -0.04, 0.01, 0.02, -0.02, 0.05]
    assert max_drawdown(rets) == pytest.approx(-0.04, abs=1e-12)
    assert annual_volatility(rets, periods_per_year=252) > 0.0
    assert downside_risk(rets, required_return=0.0, periods_per_year=252) == pytest.approx(
        math.sqrt((0.01**2 + 0.04**2 + 0.02**2) / len(rets)) * math.sqrt(252.0),
        rel=1e-12,
    )

    sr = sharpe_ratio(rets, risk_free=0.0, periods_per_year=252)
    so = sortino_ratio(rets, required_return=0.0, periods_per_year=252)
    assert sr > 0.0
    assert so > sr

    ann_ret = cagr(rets, periods_per_year=252)
    assert calmar_ratio(rets, periods_per_year=252) == pytest.approx(
        ann_ret / abs(max_drawdown(rets)), rel=1e-9
    )

    var_95 = value_at_risk(rets, confidence=0.95)
    cvar_95 = conditional_value_at_risk(rets, confidence=0.95)
    assert cvar_95 <= var_95 < 0.0

    w = volatility_target_weight(rets, target_annual_vol=0.15, max_weight=1.0, periods_per_year=252)
    assert 0.0 < w <= 1.0

    fk = fractional_kelly_fraction(win_rate=0.6, payoff=2.0, kelly_scale=0.25, max_fraction=0.25)
    assert fk == pytest.approx(0.10, rel=1e-12)

    assert rolling_pearson_correlation([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(
        1.0, abs=1e-12
    )
    assert rolling_pearson_correlation([1.0, 2.0, 3.0, 4.0], [8.0, 6.0, 4.0, 2.0]) == pytest.approx(
        -1.0, abs=1e-12
    )


def test_macd_is_strictly_aligned_at_every_bar_no_lookahead() -> None:
    prices = [D(str(100 + i + (i % 3))) for i in range(40)]
    macd_line, signal_line, histogram = macd(
        prices, fast_period=12, slow_period=26, signal_period=9
    )
    fast = ema(prices, 12)
    slow = ema(prices, 26)
    assert len(macd_line) == len(prices)
    for t in range(len(prices)):
        assert macd_line[t] == fast[t] - slow[t]
    assert len(signal_line) == len(macd_line)
    assert histogram[-1] == macd_line[-1] - signal_line[-1]


def _btc() -> Product:
    return Product(
        product_id='BTC-USD',
        base_currency='BTC',
        quote_currency='USD',
        quote_increment=D('0.01'),
        base_increment=D('0.0001'),
        display_name='BTC/USD',
        status='online',
        status_message=None,
        min_market_funds=D('10'),
        max_market_funds=D('1000000'),
        max_base_size=D('100'),
        max_order_size=D('100'),
        base_min_size=D('0.0001'),
        quote_min_size=D('0.01'),
    )


def test_kill_switch_and_risk_state_fail_closed_on_corruption(tmp_path: Path) -> None:
    (tmp_path / 'kill_switch.json').write_text('{corrupt json!!!', encoding='utf-8')
    rm = RiskManager(Config(), Portfolio(D('10000')), state_dir=tmp_path)
    assert rm.is_tripped() is True
    prod = _btc()
    decision = rm.evaluate(Signal(Side.BUY, D('0.8'), 'test', 's'), prod, D('50000'))
    assert decision.allowed is False

    (tmp_path / 'kill_switch.json').write_text('[1, 2, 3]', encoding='utf-8')
    rm_list = RiskManager(Config(), Portfolio(D('10000')), state_dir=tmp_path)
    assert rm_list.is_tripped() is True
    assert rm_list.kill_reason() is not None

    state_dir2 = tmp_path / 'corrupt_state'
    state_dir2.mkdir()
    (state_dir2 / 'risk_state.json').write_text('{corrupt!', encoding='utf-8')
    rm_corrupt = RiskManager(Config(), Portfolio(D('10000')), state_dir=state_dir2)
    assert rm_corrupt.is_tripped() is True
    assert (
        rm_corrupt.evaluate(Signal(Side.BUY, D('0.8'), 'test', 's'), prod, D('50000')).allowed
        is False
    )
    rm_restarted = RiskManager(Config(), Portfolio(D('10000')), state_dir=state_dir2)
    assert rm_restarted.is_tripped() is True


def test_approval_nonce_blocks_replay_attacks() -> None:
    signer = ApprovalSigner(valid_for_s=60)
    intent = intent_from_order('BTC-USD', 'buy', D('0.1'))
    approval = signer.sign(intent, checks=['cash'], now=1_700_000_000)
    assert len(approval.nonce) >= 16

    signer.verify_or_raise(intent, approval, now=1_700_000_010)
    with pytest.raises(ApprovalError, match='replay|consumed'):
        signer.verify_or_raise(intent, approval, now=1_700_000_011)


def test_fractional_kelly_scales_properly_and_portfolio_allows_derisking_sell(
    tmp_path: Path,
) -> None:
    cfg = Config(
        risk=RiskConfig(
            position_sizing='kelly_capped',
            kelly_fraction=D('0.25'),
            max_position_pct=D('0.50'),
            max_portfolio_risk_pct=D('0.20'),
            max_correlated_exposure_pct=D('0.20'),
            quote_currency_limit_pct=D('0.20'),
        )
    )
    portfolio = Portfolio(D('100000'))
    rm = RiskManager(cfg, portfolio, state_dir=tmp_path)
    prod = _btc()

    qty = rm.size_quantity(prod, D('50000'), win_rate=D('0.6'), payoff=D('2.0'))
    assert qty == D('0.2000')

    # Even if current exposure ($60k) exceeds 20% portfolio cap, a de-risking SELL must be allowed!
    portfolio.positions['BTC-USD'] = (
        portfolio.positions.get('BTC-USD')
        or type('Pos', (), {'quantity': D('1.2'), 'avg_entry': D('50000')})()
    )
    sell_dec = rm.evaluate_portfolio(
        Signal(Side.SELL, D('0.9'), 'trim', 's'),
        prod,
        D('50000'),
        [prod],
        {'BTC-USD': D('50000')},
    )
    assert sell_dec.allowed is True


def test_live_broker_forbids_disabling_approval_and_normalizes_brokerage_url() -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    from aurum.broker import LiveBroker
    from aurum.config import LiveConfig

    priv = ec.generate_private_key(ec.SECP256R1())
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode('utf-8')
    cfg = Config(
        live=LiveConfig(
            enabled=True,
            api_key_name='organizations/org/apiKeys/key',
            api_key_secret=pem,
            base_url='https://api.coinbase.com',
        )
    )
    with pytest.raises(ValueError, match='approval'):
        LiveBroker(cfg, require_approval=False)

    broker = LiveBroker(cfg, signer=ApprovalSigner())
    assert broker.base_url == 'https://api.coinbase.com/api/v3/brokerage'
    fill = broker._parse_fill(
        {'success': True},
        _btc(),
        'buy',
        D('0.1'),
        'ord-1',
        ref_price=D('50000'),
    )
    assert fill.price == D('50000')
