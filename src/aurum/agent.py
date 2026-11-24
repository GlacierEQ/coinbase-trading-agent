"""The Aurum agent loop: observe -> analyze -> decide -> risk-check -> execute -> journal.

Everything is deterministic and auditable. The optional LLM analyst adds commentary but can
never change a signal, a size, or an execution path.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from aurum.analysis import Analyst, LLMAnalyst, MarketStructure, build_structure, describe
from aurum.broker import Broker
from aurum.config import Config
from aurum.journal import Journal
from aurum.marketdata import Candle, Product, Ticker
from aurum.portfolio import Fill, Portfolio
from aurum.regime import RegimeClassification, classify_market_regime
from aurum.risk import RiskDecision, RiskManager
from aurum.strategy import Side, Signal, Strategy


class MarketClient(Protocol):
    """Minimal market-data surface the agent depends on."""

    def fetch_candles(
        self,
        product_id: str,
        granularity: str,
        start: int | None = None,
        end: int | None = None,
        limit: int = 300,
    ) -> list[Candle]: ...

    def fetch_ticker(self, product_id: str) -> Ticker | None: ...


@dataclass(frozen=True)
class AgentReport:
    """Outcome of one agent cycle."""

    product_id: str
    price: Decimal
    regime: RegimeClassification
    signal: Signal
    risk: RiskDecision
    analysis: str
    model_comment: str | None
    fill: Fill | None
    judge_veto: bool = False

    @property
    def traded(self) -> bool:
        return self.fill is not None

    def to_dict(self) -> dict:
        return {
            'product_id': self.product_id,
            'price': str(self.price),
            'trend': self.regime.trend.value,
            'volatility': self.regime.volatility.value,
            'signal_side': self.signal.side.value,
            'signal_confidence': str(self.signal.confidence),
            'signal_rationale': self.signal.rationale,
            'risk_allowed': self.risk.allowed,
            'risk_reason': self.risk.reason,
            'risk_quantity': str(self.risk.quantity),
            'analysis': self.analysis,
            'model_comment': self.model_comment,
            'traded': self.traded,
            'judge_veto': self.judge_veto,
            'fill_id': self.fill.fill_id if self.fill else None,
        }


class AurumAgent:
    """Deterministic trading agent with an auditable decision trail."""

    def __init__(
        self,
        config: Config,
        product: Product,
        market: MarketClient,
        broker: Broker,
        portfolio: Portfolio,
        strategy: Strategy,
        risk_manager: RiskManager,
        journal: Journal,
        analyst: Analyst | None = None,
        granularity: str = 'ONE_HOUR',
        lookback: int = 200,
    ):
        self.config = config
        self.product = product
        self.market = market
        self.broker = broker
        self.portfolio = portfolio
        self.strategy = strategy
        self.risk = risk_manager
        self.journal = journal
        self.analyst = analyst or LLMAnalyst()
        self.granularity = granularity
        self.lookback = lookback

    # -- stages ---------------------------------------------------------
    def observe(self, product_id: str | None = None) -> list[Candle]:
        """Fetch the candle window for a product."""
        product_id = product_id or self.product.product_id
        candles = self.market.fetch_candles(product_id, self.granularity, limit=self.lookback)
        if not candles:
            raise RuntimeError(f'no candles returned for {product_id}')
        return candles

    def analyze(self, candles: list[Candle]) -> tuple[MarketStructure, RegimeClassification]:
        closes = [c.close for c in candles]
        regime = classify_market_regime(closes, candles)
        structure = build_structure(candles, self.product.product_id, regime)
        self.journal.record(
            'analysis',
            {
                'price': str(structure.price),
                'trend': regime.trend.value,
                'volatility': regime.volatility.value,
                'rsi_14': str(structure.rsi_14) if structure.rsi_14 else None,
                'atr_14': str(structure.atr_14) if structure.atr_14 else None,
                'summary': describe(structure),
            },
        )
        return structure, regime

    def decide(self, candles: list[Candle], regime: RegimeClassification) -> Signal:
        signal = self.strategy.generate(candles, regime)
        self.journal.record(
            'signal',
            {
                'strategy': signal.strategy,
                'side': signal.side.value,
                'confidence': str(signal.confidence),
                'rationale': signal.rationale,
            },
        )
        return signal

    def evaluate_risk(
        self, signal: Signal, price: Decimal, atr_value: Decimal | None
    ) -> RiskDecision:
        decision = self.risk.evaluate(signal, self.product, price, atr_value)
        self.journal.record(
            'risk',
            {
                'allowed': decision.allowed,
                'reason': decision.reason,
                'quantity': str(decision.quantity),
            },
        )
        return decision

    def execute(
        self,
        signal: Signal,
        decision: RiskDecision,
        ref_price: Decimal,
        timestamp: str | None = None,
    ) -> Fill | None:
        if not decision.allowed or decision.quantity <= 0:
            self.journal.record(
                'order_skipped', {'side': signal.side.value, 'reason': decision.reason}
            )
            return None
        if signal.side == Side.HOLD:
            return None
        fill = self.broker.submit_order(
            self.product,
            signal.side.value,
            decision.quantity,
            ref_price=ref_price,
            timestamp=timestamp,
            approval=decision.approval,
        )
        self.journal.record(
            'order',
            {
                'fill_id': fill.fill_id,
                'order_id': fill.order_id,
                'side': fill.side,
                'quantity': str(fill.quantity),
                'price': str(fill.price),
                'fee': str(fill.fee),
            },
        )
        return fill

    # -- orchestration --------------------------------------------------
    def step(self, candles: list[Candle]) -> AgentReport:
        """Run one decision cycle over a candle window (no fetching)."""
        self.journal.record(
            'observation',
            {
                'product_id': self.product.product_id,
                'granularity': self.granularity,
                'candles': len(candles),
                'last_ts': candles[-1].timestamp,
            },
        )
        structure, regime = self.analyze(candles)
        signal = self.decide(candles, regime)
        decision = self.evaluate_risk(signal, structure.price, structure.atr_14)

        # Shadow record: what the engine would have done, regardless of risk.
        if self.config.shadow_signals and signal.side != Side.HOLD:
            try:
                if signal.side == Side.SELL:
                    shadow_qty = min(
                        self.risk.size_quantity(self.product, structure.price, structure.atr_14),
                        self.portfolio.position_quantity(self.product.product_id),
                    )
                else:
                    shadow_qty = self.risk.size_quantity(
                        self.product, structure.price, structure.atr_14
                    )
            except Exception:
                shadow_qty = None
            self.journal.record(
                'shadow_signal',
                {
                    'side': signal.side.value,
                    'confidence': str(signal.confidence),
                    'quantity': str(shadow_qty) if shadow_qty is not None else None,
                    'risk_allowed': decision.allowed,
                    'risk_reason': decision.reason,
                },
            )

        # Optional LLM judge: it may veto, never originate.
        judge_veto = False
        if self.analyst is not None and decision.allowed:
            verdict = self.analyst.judge(
                structure, f'{signal.side.value} {signal.confidence} ({signal.rationale})'
            )
            if verdict is False:
                judge_veto = True
                self.journal.record(
                    'judge_veto', {'side': signal.side.value, 'rationale': signal.rationale}
                )

        model_comment = None
        if self.analyst is not None:
            model_comment = self.analyst.comment(
                structure,
                f'{signal.side.value} {signal.confidence} ({signal.rationale})',
                describe(structure),
            )
            if model_comment:
                self.journal.record('model_comment', {'text': model_comment})

        if judge_veto:
            self.journal.record(
                'order_skipped', {'side': signal.side.value, 'reason': 'judge veto'}
            )
            fill = None
        else:
            fill = self.execute(
                signal, decision, structure.price, timestamp=str(candles[-1].timestamp)
            )
        return AgentReport(
            product_id=self.product.product_id,
            price=structure.price,
            regime=regime,
            signal=signal,
            risk=decision,
            analysis=describe(structure),
            model_comment=model_comment,
            fill=fill,
            judge_veto=judge_veto,
        )

    def run_once(self, product_id: str | None = None) -> AgentReport:
        """Fetch the latest window, then run one decision cycle."""
        return self.step(self.observe(product_id))

    def run_session(self, candles: list[Candle], ticks: int | None = None) -> list[AgentReport]:
        """Replay ``ticks`` bars through the agent using only past data at each step."""
        if not candles:
            raise ValueError('cannot run a session without candles')
        start = 0
        if ticks is not None:
            start = max(0, len(candles) - ticks)
        return [self.step(candles[: i + 1]) for i in range(start, len(candles))]
