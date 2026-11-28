"""Configuration for Aurum trading agent.

All monetary values use Decimal for exact arithmetic. Live trading is fail-closed:
enabled=True + valid credentials required, otherwise raises RuntimeError.
"""

import os
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PaperConfig:
    """Paper trading configuration."""

    starting_cash: Decimal = Decimal('100000')
    taker_fee_bps: int = 60  # 0.60%
    maker_fee_bps: int = 40  # 0.40%
    slippage_bps: int = 5


@dataclass(frozen=True)
class LiveConfig:
    """Live trading configuration. Fail-closed: requires explicit enable + full credentials."""

    enabled: bool = False
    api_key_name: str | None = None  # organizations/{org_id}/apiKeys/{key_id}
    api_key_secret: str | None = None  # PEM EC private key
    passphrase: str | None = None  # Optional for CDP keys
    base_url: str = 'https://api.coinbase.com'
    jwt_ttl_seconds: int = 110  # 2 min minus buffer

    def is_configured(self) -> bool:
        """Return True only if all required credentials are present."""
        return (
            self.enabled
            and bool(self.api_key_name)
            and bool(self.api_key_secret)
            and self.api_key_name.startswith('organizations/')
            and (
                'BEGIN EC PRIVATE KEY' in (self.api_key_secret or '')
                or 'BEGIN PRIVATE KEY' in (self.api_key_secret or '')
            )
        )

    def validate_or_raise(self) -> None:
        """Validate live config; raise RuntimeError if not ready for live trading."""
        if not self.enabled:
            raise RuntimeError('Live trading not enabled (AURUM_LIVE_ENABLED=true)')
        if not self.is_configured():
            raise RuntimeError(
                'Live trading not configured: requires AURUM_LIVE_ENABLED=true, '
                'AURUM_API_KEY_NAME (organizations/.../apiKeys/...), '
                'and AURUM_API_KEY_SECRET (PEM EC private key)'
            )


@dataclass(frozen=True)
class MarketDataConfig:
    """Market data configuration."""

    candle_granularity: str = 'ONE_HOUR'
    lookback_candles: int = 500
    rate_limit_rps: float = 8.0  # Conservative public endpoint limit


@dataclass(frozen=True)
class RiskConfig:
    """Risk management configuration."""

    max_position_pct: Decimal = Decimal("0.10")  # 10% per position
    max_daily_loss_pct: Decimal = Decimal("0.05")  # 5% daily loss limit
    max_drawdown_pct: Decimal = Decimal("0.15")  # 15% max drawdown
    position_sizing: str = "fixed_fractional"  # fixed_fractional | atr | kelly_capped
    atr_period: int = 14
    atr_multiplier: Decimal = Decimal("2.0")
    kelly_fraction: Decimal = Decimal("0.25")  # Quarter Kelly
    approval_ttl_s: float = 60.0  # Risk approvals expire quickly; stale intents are refused

    # Multi-product portfolio risk
    max_portfolio_risk_pct: Decimal = Decimal("0.50")  # 50% max total exposure
    correlation_window: int = 100  # Lookback for correlation matrix
    max_correlated_exposure_pct: Decimal = Decimal("0.30")  # 30% max in correlated group
    quote_currency_limit_pct: Decimal = Decimal("0.40")  # 40% max per quote currency

    def __post_init__(self):
        if not (Decimal("0") < self.max_position_pct <= Decimal("1")):
            raise ValueError("max_position_pct must be in (0, 1]")
        if not (Decimal("0") < self.max_daily_loss_pct <= Decimal("1")):
            raise ValueError("max_daily_loss_pct must be in (0, 1]")
        if not (Decimal("0") < self.max_drawdown_pct <= Decimal("1")):
            raise ValueError("max_drawdown_pct must be in (0, 1]")
        if not (Decimal("0") < self.max_portfolio_risk_pct <= Decimal("1")):
            raise ValueError("max_portfolio_risk_pct must be in (0, 1]")
        if not (Decimal("0") < self.max_correlated_exposure_pct <= Decimal("1")):
            raise ValueError("max_correlated_exposure_pct must be in (0, 1]")
        if not (Decimal("0") < self.quote_currency_limit_pct <= Decimal("1")):
            raise ValueError("quote_currency_limit_pct must be in (0, 1]")


@dataclass(frozen=True)
class Config:
    """Main configuration container."""

    mode: str = 'paper'  # paper | live
    shadow_signals: bool = True  # Journal what would have traded, even when risk refuses
    paper: PaperConfig = field(default_factory=PaperConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    market_data: MarketDataConfig = field(default_factory=MarketDataConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)

    def __post_init__(self):
        if self.mode not in ('paper', 'live'):
            raise ValueError(f"mode must be 'paper' or 'live', got {self.mode!r}")


def _parse_decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _load_yaml_config(path: Path) -> dict[str, Any]:
    if path.exists():
        with path.open('r') as f:
            return yaml.safe_load(f) or {}
    return {}


def _apply_env_overrides(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Apply environment variable overrides to config dict."""
    env_mapping = {
        "AURUM_MODE": ("mode", str),
        "AURUM_SHADOW_SIGNALS": ("shadow_signals", lambda v: v.lower() == "true"),
        "AURUM_STARTING_CASH": ("paper.starting_cash", _parse_decimal),
        "AURUM_TAKER_FEE_BPS": ("paper.taker_fee_bps", int),
        "AURUM_MAKER_FEE_BPS": ("paper.maker_fee_bps", int),
        "AURUM_SLIPPAGE_BPS": ("paper.slippage_bps", int),
        "AURUM_LIVE_ENABLED": ("live.enabled", lambda v: v.lower() == "true"),
        "AURUM_API_KEY_NAME": ("live.api_key_name", str),
        "AURUM_API_KEY_SECRET": ("live.api_key_secret", str),
        "AURUM_PASSPHRASE": ("live.passphrase", str),
        "AURUM_BASE_URL": ("live.base_url", str),
        "AURUM_CANDLE_GRANULARITY": ("market_data.candle_granularity", str),
        "AURUM_LOOKBACK_CANDLES": ("market_data.lookback_candles", int),
        "AURUM_MAX_POSITION_PCT": ("risk.max_position_pct", _parse_decimal),
        "AURUM_MAX_DAILY_LOSS_PCT": ("risk.max_daily_loss_pct", _parse_decimal),
        "AURUM_MAX_DRAWDOWN_PCT": ("risk.max_drawdown_pct", _parse_decimal),
        "AURUM_POSITION_SIZING": ("risk.position_sizing", str),
        "AURUM_APPROVAL_TTL_S": ("risk.approval_ttl_s", float),
        "AURUM_MAX_PORTFOLIO_RISK_PCT": ("risk.max_portfolio_risk_pct", _parse_decimal),
        "AURUM_CORRELATION_WINDOW": ("risk.correlation_window", int),
        "AURUM_MAX_CORRELATED_EXPOSURE_PCT": ("risk.max_correlated_exposure_pct", _parse_decimal),
        "AURUM_QUOTE_CURRENCY_LIMIT_PCT": ("risk.quote_currency_limit_pct", _parse_decimal),
    }

    for env_key, (config_path, converter) in env_mapping.items():
        if env_key in os.environ:
            value = converter(os.environ[env_key])
            # Navigate nested dict
            parts = config_path.split('.')
            d = config_dict
            for part in parts[:-1]:
                d = d.setdefault(part, {})
            d[parts[-1]] = value

    return config_dict


def _dict_to_config(d: dict[str, Any]) -> Config:
    """Convert nested dict to Config dataclass."""
    paper = PaperConfig(
        starting_cash=_parse_decimal(d.get('paper', {}).get('starting_cash', '100000')),
        taker_fee_bps=d.get('paper', {}).get('taker_fee_bps', 60),
        maker_fee_bps=d.get('paper', {}).get('maker_fee_bps', 40),
        slippage_bps=d.get('paper', {}).get('slippage_bps', 5),
    )
    live = LiveConfig(
        enabled=d.get('live', {}).get('enabled', False),
        api_key_name=d.get('live', {}).get('api_key_name'),
        api_key_secret=d.get('live', {}).get('api_key_secret'),
        passphrase=d.get('live', {}).get('passphrase'),
        base_url=d.get('live', {}).get('base_url', 'https://api.coinbase.com'),
        jwt_ttl_seconds=d.get('live', {}).get('jwt_ttl_seconds', 110),
    )
    market_data = MarketDataConfig(
        candle_granularity=d.get('market_data', {}).get('candle_granularity', 'ONE_HOUR'),
        lookback_candles=d.get('market_data', {}).get('lookback_candles', 500),
        rate_limit_rps=d.get('market_data', {}).get('rate_limit_rps', 8.0),
    )
    risk = RiskConfig(
            max_position_pct=_parse_decimal(d.get("risk", {}).get("max_position_pct", "0.10")),
            max_daily_loss_pct=_parse_decimal(d.get("risk", {}).get("max_daily_loss_pct", "0.05")),
            max_drawdown_pct=_parse_decimal(d.get("risk", {}).get("max_drawdown_pct", "0.15")),
            position_sizing=d.get("risk", {}).get("position_sizing", "fixed_fractional"),
            atr_period=d.get("risk", {}).get("atr_period", 14),
            atr_multiplier=_parse_decimal(d.get("risk", {}).get("atr_multiplier", "2.0")),
            kelly_fraction=_parse_decimal(d.get("risk", {}).get("kelly_fraction", "0.25")),
            approval_ttl_s=float(d.get("risk", {}).get("approval_ttl_s", 60.0)),
            max_portfolio_risk_pct=_parse_decimal(d.get("risk", {}).get("max_portfolio_risk_pct", "0.50")),
            correlation_window=d.get("risk", {}).get("correlation_window", 100),
            max_correlated_exposure_pct=_parse_decimal(d.get("risk", {}).get("max_correlated_exposure_pct", "0.30")),
            quote_currency_limit_pct=_parse_decimal(d.get("risk", {}).get("quote_currency_limit_pct", "0.40")),
        )
    return Config(
        mode=d.get('mode', 'paper'),
        shadow_signals=bool(d.get('shadow_signals', True)),
        paper=paper,
        live=live,
        market_data=market_data,
        risk=risk,
    )


def load_config(config_path: Path | None = None) -> Config:
    """Load configuration from file and environment.

    Priority: defaults < YAML file < environment variables.
    """
    config_dict: dict[str, Any] = {}

    if config_path:
        config_dict = _load_yaml_config(config_path)

    config_dict = _apply_env_overrides(config_dict)
    return _dict_to_config(config_dict)


def load_config_from_env() -> Config:
    """Load configuration from environment variables only."""
    config_dict = _apply_env_overrides({})
    return _dict_to_config(config_dict)
