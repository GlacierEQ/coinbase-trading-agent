"""Tests for the agent loop."""

from decimal import Decimal

import pytest

from aurum.agent import AurumAgent
from aurum.broker import PaperBroker
from aurum.config import Config
from aurum.journal import Journal
from aurum.marketdata import Candle, Product
from aurum.portfolio import Portfolio
from aurum.risk import RiskManager
from aurum.strategy import Side, default_ensemble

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


def make_candles(closes, volume='1000'):
    out = []
    for i, c in enumerate(closes):
        c = D(str(c))
        out.append(Candle(i, c - D('0.5'), c + D('0.5'), c, c, D(volume)))
    return out


def uptrend(n=160, start=100, step=1.2):
    return make_candles([start + i * step for i in range(n)])


class FakeMarket:
    def __init__(self, candles, ticker=None):
        self._candles = candles
        self._ticker = ticker

    def fetch_candles(self, product_id, granularity, start=None, end=None, limit=300):
        return self._candles[-limit:]

    def fetch_ticker(self, product_id):
        return self._ticker


@pytest.fixture
def harness(tmp_path):
    config = Config()
    product = btc()
    portfolio = Portfolio(config.paper.starting_cash)
    risk = RiskManager(config, portfolio, state_dir=tmp_path / 'state')
    broker = PaperBroker(config, portfolio, signer=risk.signer)
    journal = Journal(tmp_path / 'journal.jsonl')
    agent = AurumAgent(
        config=config,
        product=product,
        market=FakeMarket(uptrend()),
        broker=broker,
        portfolio=portfolio,
        strategy=default_ensemble(),
        risk_manager=risk,
        journal=journal,
        lookback=200,
    )
    return agent, journal, portfolio, risk


class TestAgentLoop:
    def test_run_once_produces_report_and_journal(self, harness):
        agent, journal, portfolio, _ = harness
        report = agent.run_once()
        assert report.product_id == 'BTC-USD'
        assert report.price > 0
        assert journal.verify() is True
        kinds = [record['kind'] for record in journal.read_all()]
        for expected in ('observation', 'analysis', 'signal', 'risk'):
            assert expected in kinds

    def test_uptrend_buys(self, harness):
        agent, journal, portfolio, _ = harness
        report = agent.run_once()
        assert report.signal.side == Side.BUY
        assert report.traded is True
        assert portfolio.position_quantity('BTC-USD') > 0
        kinds = [record['kind'] for record in journal.read_all()]
        assert 'order' in kinds

    def test_flat_market_holds(self, tmp_path):
        config = Config()
        portfolio = Portfolio(config.paper.starting_cash)
        agent = AurumAgent(
            config=config,
            product=btc(),
            market=FakeMarket(make_candles([100] * 160)),
            broker=PaperBroker(config, portfolio),
            portfolio=portfolio,
            strategy=default_ensemble(),
            risk_manager=RiskManager(config, portfolio, state_dir=tmp_path / 's'),
            journal=Journal(tmp_path / 'j.jsonl'),
            lookback=200,
        )
        report = agent.run_once()
        assert report.signal.side == Side.HOLD
        assert report.traded is False
        assert portfolio.position_quantity('BTC-USD') == 0

    def test_kill_switch_blocks_execution(self, harness):
        agent, journal, portfolio, risk = harness
        risk.trip('operator test')
        report = agent.run_once()
        assert report.risk.allowed is False
        assert report.traded is False

    def test_model_comment_absent_without_llm(self, harness, monkeypatch):
        for key in ('AURUM_LLM_BASE_URL', 'AURUM_LLM_API_KEY'):
            monkeypatch.delenv(key, raising=False)
        agent, *_ = harness
        report = agent.run_once()
        assert report.model_comment is None

    def test_report_serializes(self, harness):
        agent, *_ = harness
        payload = agent.run_once().to_dict()
        assert payload['product_id'] == 'BTC-USD'
        assert payload['traded'] in (True, False)

    def test_empty_candles_raise(self, tmp_path):
        config = Config()
        portfolio = Portfolio(D('1000'))
        agent = AurumAgent(
            config=config,
            product=btc(),
            market=FakeMarket([]),
            broker=PaperBroker(config, portfolio, require_approval=False),
            portfolio=portfolio,
            strategy=default_ensemble(),
            risk_manager=RiskManager(config, portfolio, state_dir=tmp_path / 's'),
            journal=Journal(tmp_path / 'j.jsonl'),
        )
        with pytest.raises(RuntimeError, match='no candles'):
            agent.run_once()

    def test_shadow_signal_is_journaled(self, harness):
        agent, journal, *_ = harness
        agent.run_once()
        kinds = [record['kind'] for record in journal.read_all()]
        assert 'shadow_signal' in kinds

    def test_judge_veto_blocks_execution(self, tmp_path):
        class VetoAnalyst:
            def judge(self, structure, summary):
                return False

            def comment(self, structure, summary, analysis):
                return None

        config = Config()
        portfolio = Portfolio(config.paper.starting_cash)
        risk = RiskManager(config, portfolio, state_dir=tmp_path / 'state')
        agent = AurumAgent(
            config=config,
            product=btc(),
            market=FakeMarket(uptrend()),
            broker=PaperBroker(config, portfolio, signer=risk.signer),
            portfolio=portfolio,
            strategy=default_ensemble(),
            risk_manager=risk,
            journal=Journal(tmp_path / 'journal.jsonl'),
            analyst=VetoAnalyst(),
        )
        report = agent.run_once()
        assert report.judge_veto is True
        assert report.traded is False
        assert portfolio.position_quantity('BTC-USD') == 0
        kinds = [r['kind'] for r in agent.journal.read_all()]
        assert 'judge_veto' in kinds


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
