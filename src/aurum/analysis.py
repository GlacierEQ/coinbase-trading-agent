"""Market-structure analysis and expert commentary.

The deterministic engine produces a :class:`MarketStructure` snapshot and a plain-language
read on it. When an OpenAI-compatible endpoint is configured, :class:`LLMAnalyst` can add a
second opinion; it fails soft to ``None`` so the trading path never depends on the model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from aurum.indicators import atr, bollinger_bands, ema, rsi, sma, vwap
from aurum.marketdata import Candle
from aurum.regime import RegimeClassification, classify_market_regime


@dataclass(frozen=True)
class MarketStructure:
    """A compact, comparable read of the current market state."""

    product_id: str
    price: Decimal
    candle_count: int
    sma_20: Decimal | None
    sma_50: Decimal | None
    ema_12: Decimal | None
    ema_26: Decimal | None
    rsi_14: Decimal | None
    atr_14: Decimal | None
    vwap: Decimal | None
    bb_upper: Decimal | None
    bb_lower: Decimal | None
    regime: RegimeClassification

    @property
    def atr_pct(self) -> Decimal | None:
        if self.atr_14 is None or self.price == 0:
            return None
        return self.atr_14 / self.price * Decimal('100')


def build_structure(
    candles: list[Candle],
    product_id: str,
    regime: RegimeClassification | None = None,
) -> MarketStructure:
    """Compute the indicator snapshot used by strategies, risk, and commentary."""
    closes = [c.close for c in candles]
    if not closes:
        raise ValueError('cannot build structure from empty candles')

    sma20 = sma(closes, 20)
    sma50 = sma(closes, 50)
    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)
    rsi14 = rsi(closes, 14)
    atr14 = atr(candles, 14)
    bb_upper, _bb_mid, bb_lower = bollinger_bands(closes, 20)

    return MarketStructure(
        product_id=product_id,
        price=closes[-1],
        candle_count=len(candles),
        sma_20=sma20[-1] if sma20 else None,
        sma_50=sma50[-1] if sma50 else None,
        ema_12=ema12[-1] if ema12 else None,
        ema_26=ema26[-1] if ema26 else None,
        rsi_14=rsi14[-1] if rsi14 else None,
        atr_14=atr14[-1] if atr14 else None,
        vwap=vwap(candles),
        bb_upper=bb_upper[-1] if bb_upper else None,
        bb_lower=bb_lower[-1] if bb_lower else None,
        regime=regime or classify_market_regime(closes, candles),
    )


def _fmt(value: Decimal | None, digits: int = 2) -> str:
    return f'{value:.{digits}f}' if value is not None else 'n/a'


def describe(structure: MarketStructure) -> str:
    """Render a terse expert read of the market structure."""
    parts: list[str] = []
    trend = structure.regime.trend.value.replace('_', ' ')
    vol = structure.regime.volatility.value.replace('_', ' ')
    parts.append(
        f'{structure.product_id} at {_fmt(structure.price)} over '
        f'{structure.candle_count} bars: {trend}, {vol} '
        f'(confidence {structure.regime.confidence}).'
    )

    if structure.sma_50 is not None:
        relation = 'above' if structure.price > structure.sma_50 else 'below'
        parts.append(f'Price is {relation} the 50-bar mean ({_fmt(structure.sma_50)}).')

    if structure.ema_12 is not None and structure.ema_26 is not None:
        cross = 'bullish' if structure.ema_12 > structure.ema_26 else 'bearish'
        parts.append(f'EMA12/EMA26 alignment is {cross}.')

    if structure.rsi_14 is not None:
        if structure.rsi_14 >= 70:
            tone = 'overbought'
        elif structure.rsi_14 <= 30:
            tone = 'oversold'
        else:
            tone = 'neutral'
        parts.append(f'RSI14 at {_fmt(structure.rsi_14)} reads {tone}.')

    if structure.atr_pct is not None:
        parts.append(f'ATR14 is {_fmt(structure.atr_pct)}% of price.')

    if (
        structure.bb_upper is not None
        and structure.bb_lower is not None
        and structure.bb_upper != structure.bb_lower
    ):
        band = (structure.price - structure.bb_lower) / (structure.bb_upper - structure.bb_lower)
        parts.append(f'Price sits at the {_fmt(band * 100, 1)}th percentile of the 20-bar band.')

    return ' '.join(parts)


class Analyst(Protocol):
    """Surface the agent needs from an analyst: optional commentary and veto."""

    def judge(self, structure: MarketStructure, signal_summary: str) -> bool | None: ...

    def comment(
        self,
        structure: MarketStructure,
        signal_summary: str,
        analysis: str,
    ) -> str | None: ...


class LLMAnalyst:
    """Optional second opinion from any OpenAI-compatible chat endpoint.

    Reads ``AURUM_LLM_BASE_URL``, ``AURUM_LLM_API_KEY`` and ``AURUM_LLM_MODEL``. Every failure
    mode returns ``None`` so the deterministic path is unaffected.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 8.0,
    ):
        self.base_url = base_url or os.environ.get('AURUM_LLM_BASE_URL')
        self.api_key = api_key or os.environ.get('AURUM_LLM_API_KEY')
        self.model = model or os.environ.get('AURUM_LLM_MODEL', 'gpt-4o-mini')
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    def judge(
        self,
        structure: MarketStructure,
        signal_summary: str,
    ) -> bool | None:
        """Optional second opinion that may *veto* a trade, never originate one.

        Returns ``False`` to block, ``True`` to concur, or ``None`` to abstain (unconfigured,
        error, or unparsable reply). The deterministic engine keeps full control of signals.
        """
        base_url = self.base_url
        if not base_url:
            return None
        try:
            import requests

            prompt = (
                'You are a skeptical risk judge for a crypto trading desk. Reply with exactly '
                'ALLOW or VETO and one short reason. VETO only if the proposed action is clearly '
                'against the stated structure.\n\n'
                f'Structure: {describe(structure)}\nProposal: {signal_summary}'
            )
            response = requests.post(
                f'{base_url.rstrip("/")}/chat/completions',
                headers={
                    'Authorization': f'Bearer {self.api_key or ""}',
                    'Content-Type': 'application/json',
                },
                json={
                    'model': self.model,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'temperature': 0.0,
                },
                timeout=self.timeout,
            )
            if response.status_code >= 400:
                return None
            text = response.json()['choices'][0]['message']['content'].strip().upper()
            if 'VETO' in text:
                return False
            if 'ALLOW' in text:
                return True
            return None
        except Exception:
            return None

    def comment(
        self,
        structure: MarketStructure,
        signal_summary: str,
        analysis: str,
    ) -> str | None:
        base_url = self.base_url
        if not base_url:
            return None
        try:
            import requests

            prompt = (
                'You are a disciplined crypto trading analyst. Given the market structure and '
                'a deterministic signal, give at most three sentences: the dominant risk, the '
                'most likely path, and the level that would invalidate the view.\n\n'
                f'Structure: {analysis}\nSignal: {signal_summary}'
            )
            response = requests.post(
                f'{base_url.rstrip("/")}/chat/completions',
                headers={
                    'Authorization': f'Bearer {self.api_key or ""}',
                    'Content-Type': 'application/json',
                },
                json={
                    'model': self.model,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'temperature': 0.2,
                },
                timeout=self.timeout,
            )
            if response.status_code >= 400:
                return None
            data = response.json()
            return data['choices'][0]['message']['content']
        except Exception:
            return None
