"""CLI entrypoint for the Aurum Coinbase Advanced Trade agent."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

from aurum import __version__
from aurum.agent import AurumAgent
from aurum.backtest import Backtester
from aurum.broker import LiveBroker, PaperBroker
from aurum.config import Config
from aurum.journal import Journal
from aurum.marketdata import Candle, MarketDataClient, Product, ProductType, Ticker
from aurum.portfolio import Portfolio
from aurum.regime import classify_market_regime
from aurum.risk import RiskManager
from aurum.strategy import default_ensemble


class _StaticMarket:
    """Market adapter that serves a fixed candle window (used by offline commands)."""

    def __init__(self, candles: list[Candle], ticker: Ticker | None = None):
        self._candles = candles
        self._ticker = ticker

    def fetch_candles(self, product_id, granularity, start=None, end=None, limit=300):
        return self._candles[-limit:]

    def fetch_ticker(self, product_id):
        return self._ticker


def _load_candles(path: Path) -> list[Candle]:
    raw = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(raw, dict):
        raw = raw.get('candles', [])
    return [Candle.from_json(item) for item in raw]


def _sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _synthetic_product(product_id: str = "BTC-USD") -> Product:
    """Offline product definition for backtests/replays (no network dependency)."""
    return Product(
        product_id=product_id,
        base_currency=product_id.split("-")[0],
        quote_currency=product_id.split("-")[-1],
        quote_increment=Decimal("0.01"),
        base_increment=Decimal("0.00000001"),
        display_name=product_id,
        status="online",
        status_message=None,
        min_market_funds=Decimal("1"),
        max_market_funds=Decimal("1000000"),
        max_base_size=Decimal("100"),
        max_order_size=Decimal("100"),
        base_min_size=Decimal("0.00001"),
        quote_min_size=Decimal("0.01"),
        product_type=ProductType.SPOT,
        funding_rate=Decimal("0"),
        next_funding_time=None,
    )


def _resolve_product(client: MarketDataClient, product_id: str) -> Product:
    for product in client.fetch_products():
        if product.product_id == product_id:
            if not product.is_tradable():
                raise SystemExit(f'{product_id} is not tradable (status={product.status})')
            return product
    raise SystemExit(f'product {product_id} not found')


def _make_agent(
    config: Config,
    product: Product,
    market,
    journal_path: Path,
    state_dir: Path | None,
) -> AurumAgent:
    portfolio = Portfolio(config.paper.starting_cash)
    risk = RiskManager(config, portfolio, state_dir=state_dir)
    broker = PaperBroker(config, portfolio, signer=risk.signer)
    return AurumAgent(
        config=config,
        product=product,
        market=market,
        broker=broker,
        portfolio=portfolio,
        strategy=default_ensemble(),
        risk_manager=risk,
        journal=Journal(journal_path),
        lookback=config.market_data.lookback_candles,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='aurum',
        description='Aurum — fail-closed Coinbase Advanced Trade agent',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    st = sub.add_parser('status', help='Show configuration and safety posture')
    st.add_argument('--json', action='store_true')

    mk = sub.add_parser('market', help='Fetch live ticker and latest candle for a product')
    mk.add_argument('--product', required=True)
    mk.add_argument('--json', action='store_true')

    an = sub.add_parser('analyze', help='Analyze an OHLCV candles JSON file')
    an.add_argument('--candles-json', type=Path, required=True)
    an.add_argument('--json', action='store_true')

    br = sub.add_parser('brief', help='Live market brief: ticker, regime, and ensemble signal')
    br.add_argument('--product', default='BTC-USD')
    br.add_argument('--json', action='store_true')

    bt = sub.add_parser('backtest', help='Backtest the default ensemble on candles JSON')
    bt.add_argument('--candles-json', type=Path, required=True)
    bt.add_argument('--product', default='BTC-USD')
    bt.add_argument('--warmup', type=int, default=60)
    bt.add_argument('--json', action='store_true')

    pp = sub.add_parser('paper', help='Replay the agent bar-by-bar in paper mode')
    pp.add_argument('--candles-json', type=Path, required=True)
    pp.add_argument('--product', default='BTC-USD')
    pp.add_argument('--ticks', type=int, default=None)
    pp.add_argument('--journal', type=Path, default=Path('aurum-journal.jsonl'))
    pp.add_argument('--state-dir', type=Path, default=None)
    pp.add_argument('--json', action='store_true')

    lv = sub.add_parser('live', help='Run one LIVE cycle (requires explicit authorization)')
    lv.add_argument('--product', required=True)
    lv.add_argument(
        '--confirm-real-money',
        action='store_true',
        help='Acknowledge that real funds may be committed',
    )
    lv.add_argument('--journal', type=Path, default=Path('aurum-journal.jsonl'))
    lv.add_argument('--state-dir', type=Path, default=None)
    lv.add_argument('--json', action='store_true')
    return parser


def _cmd_status(args) -> int:
    cfg = Config()
    payload = {
        'name': 'aurum',
        'version': __version__,
        'mode': cfg.mode,
        'live_enabled': cfg.live.enabled,
        'live_configured': cfg.live.is_configured(),
        'paper_starting_cash': str(cfg.paper.starting_cash),
        'taker_fee_bps': cfg.paper.taker_fee_bps,
        'slippage_bps': cfg.paper.slippage_bps,
        'max_position_pct': str(cfg.risk.max_position_pct),
        'max_daily_loss_pct': str(cfg.risk.max_daily_loss_pct),
        'max_drawdown_pct': str(cfg.risk.max_drawdown_pct),
        'position_sizing': cfg.risk.position_sizing,
        'granularity': cfg.market_data.candle_granularity,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f'Aurum v{__version__} | mode={cfg.mode} | live_configured={cfg.live.is_configured()}'
        )
        risk = cfg.risk
        print(
            f'risk: position<={risk.max_position_pct} '
            f'daily_loss<={risk.max_daily_loss_pct} '
            f'drawdown<={risk.max_drawdown_pct}'
        )
    return 0


def _cmd_market(args) -> int:
    client = MarketDataClient(Config())
    product = _resolve_product(client, args.product)
    ticker = client.fetch_ticker(product.product_id)
    candles = client.fetch_candles(
        product.product_id, Config().market_data.candle_granularity, limit=5
    )
    payload = {
        'product_id': product.product_id,
        'tradable': product.is_tradable(),
        'base_increment': str(product.base_increment),
        'quote_increment': str(product.quote_increment),
        'ticker': {
            'price': str(ticker.price) if ticker else None,
            'best_bid': str(ticker.best_bid) if ticker else None,
            'best_ask': str(ticker.best_ask) if ticker else None,
            'spread': str(ticker.spread) if ticker else None,
        },
        'last_candle': {
            'timestamp': candles[-1].timestamp if candles else None,
            'close': str(candles[-1].close) if candles else None,
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        price = ticker.price if ticker else 'n/a'
        print(
            f'{product.product_id}: {price} (bid {payload["ticker"]["best_bid"]} / '
            f'ask {payload["ticker"]["best_ask"]})'
        )
    return 0


def _cmd_analyze(args) -> int:
    candles = _load_candles(args.candles_json)
    closes = [c.close for c in candles]
    regime = classify_market_regime(closes, candles)
    from aurum.indicators import ema, rsi, sma

    sma20 = sma(closes, 20)
    ema12 = ema(closes, 12)
    rsi14 = rsi(closes, 14)
    payload = {
        'candle_count': len(candles),
        'last_close': str(closes[-1]) if closes else None,
        'trend_regime': regime.trend.value,
        'volatility_regime': regime.volatility.value,
        'confidence': str(regime.confidence),
        'sma_20': str(sma20[-1]) if sma20 else None,
        'ema_12': str(ema12[-1]) if ema12 else None,
        'rsi_14': str(rsi14[-1]) if rsi14 else None,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f'trend={regime.trend.value} vol={regime.volatility.value} conf={regime.confidence}')
    return 0


def _cmd_brief(args) -> int:
    """Read-only live brief: ticker + regime + ensemble signal."""
    from aurum.analysis import build_structure, describe

    config = Config()
    client = MarketDataClient(config)
    product = _resolve_product(client, args.product)
    ticker = client.fetch_ticker(product.product_id)
    candles = client.fetch_candles(
        product.product_id,
        config.market_data.candle_granularity,
        limit=config.market_data.lookback_candles,
    )
    closes = [c.close for c in candles]
    regime = classify_market_regime(closes, candles)
    structure = build_structure(candles, product.product_id, regime)
    signal = default_ensemble().generate(candles, regime)

    payload = {
        'product_id': product.product_id,
        'price': str(ticker.price) if ticker else None,
        'best_bid': str(ticker.best_bid) if ticker else None,
        'best_ask': str(ticker.best_ask) if ticker else None,
        'trend': regime.trend.value,
        'volatility': regime.volatility.value,
        'confidence': str(regime.confidence),
        'signal': signal.side.value,
        'signal_confidence': str(signal.confidence),
        'signal_rationale': signal.rationale,
        'analysis': describe(structure),
        'risk_posture': {
            'max_position_pct': str(config.risk.max_position_pct),
            'max_daily_loss_pct': str(config.risk.max_daily_loss_pct),
            'max_drawdown_pct': str(config.risk.max_drawdown_pct),
            'live_configured': config.live.is_configured(),
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        price = payload['price'] or 'n/a'
        print(f'{product.product_id} {price} | {payload["trend"]} / {payload["volatility"]}')
        print(
            f'signal: {payload["signal"]} ({payload["signal_confidence"]}) '
            f'- {payload["signal_rationale"]}'
        )
        print(describe(structure))
    return 0


def _cmd_backtest(args) -> int:
    candles = _load_candles(args.candles_json)
    product = _synthetic_product(args.product)
    result = Backtester(Config(), product, default_ensemble(), warmup=args.warmup).run(candles)
    dataset_sha256 = _sha256_file(args.candles_json)
    if args.json:
        payload = result.to_dict()
        payload['dataset_sha256'] = dataset_sha256
        print(json.dumps(payload, indent=2))
    else:
        print(
            f'return={result.total_return_pct:.2f}% sharpe={result.sharpe:.3f} '
            f'sortino={result.sortino:.3f} maxDD={result.max_drawdown_pct:.2f}% '
            f'trades={result.trades} fills={result.fills}'
        )
        print(
            f'costs={result.costs_quote:.2f} ({result.costs_bps:.1f} bps) | '
            f'buy&hold={result.buy_hold_return_pct:.2f}% | '
            f'random-null mean={result.null_mean_return_pct:.2f}% '
            f'median={result.null_median_return_pct:.2f}%'
        )
        print(f'dataset_sha256={dataset_sha256}')
    return 0


def _cmd_paper(args) -> int:
    candles = _load_candles(args.candles_json)
    if len(candles) < 2:
        raise SystemExit('need at least 2 candles')
    product = _synthetic_product(args.product)
    agent = _make_agent(Config(), product, _StaticMarket(candles), args.journal, args.state_dir)
    agent.journal.record(
        'dataset',
        {
            'source': str(args.candles_json),
            'sha256': _sha256_file(args.candles_json),
            'candles': len(candles),
        },
    )
    reports = agent.run_session(candles, ticks=args.ticks)
    trades = [r for r in reports if r.traded]
    payload = {
        'ticks': len(reports),
        'trades': len(trades),
        'last_price': str(reports[-1].price),
        'journal': str(args.journal),
        'journal_verified': agent.journal.verify(),
        'final_signal': reports[-1].signal.side.value,
        'judge_vetoes': sum(1 for r in reports if r.judge_veto),
        'shadow_signals': sum(
            1 for record in agent.journal.read_all() if record['kind'] == 'shadow_signal'
        ),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f'paper session: {len(reports)} ticks, {len(trades)} trades, '
            f'journal_ok={payload["journal_verified"]}'
        )
    return 0


def _cmd_live(args) -> int:
    if not args.confirm_real_money:
        print(
            'refusing live cycle: pass --confirm-real-money to acknowledge that real funds '
            'may be committed',
            file=sys.stderr,
        )
        return 2
    try:
        config = Config()
        # Fail-closed guard: raises unless enabled AND fully credentialed.
        risk = RiskManager(config, Portfolio(config.paper.starting_cash), state_dir=args.state_dir)
        broker = LiveBroker(config, signer=risk.signer)
        client = MarketDataClient(config)
        product = _resolve_product(client, args.product)
        portfolio = Portfolio(config.paper.starting_cash)
        agent = AurumAgent(
            config=config,
            product=product,
            market=client,
            broker=broker,
            portfolio=portfolio,
            strategy=default_ensemble(),
            risk_manager=risk,
            journal=Journal(args.journal),
            lookback=config.market_data.lookback_candles,
        )
        report = agent.run_once(product.product_id)
    except (RuntimeError, SystemExit) as exc:
        message = str(exc)
        print(f'live cycle refused: {message}', file=sys.stderr)
        return 3
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.analysis)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    handlers = {
        'status': _cmd_status,
        'market': _cmd_market,
        'brief': _cmd_brief,
        'analyze': _cmd_analyze,
        'backtest': _cmd_backtest,
        'paper': _cmd_paper,
        'live': _cmd_live,
    }
    try:
        return handlers[args.command](args)
    except SystemExit as exc:
        message = str(exc)
        if message:
            print(message, file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
