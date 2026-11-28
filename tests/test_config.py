"""Tests for config module."""

import os
import tempfile
from decimal import Decimal
from pathlib import Path

import pytest

from aurum.config import (
    Config,
    LiveConfig,
    PaperConfig,
    RiskConfig,
    load_config,
    load_config_from_env,
)


class TestConfig:
    def test_default_config_creates_valid_object(self):
        config = Config()
        assert config.mode == 'paper'
        assert config.risk.max_position_pct == Decimal('0.10')
        assert config.risk.max_daily_loss_pct == Decimal('0.05')
        assert config.risk.max_drawdown_pct == Decimal('0.15')
        assert config.risk.position_sizing == 'fixed_fractional'
        assert config.market_data.candle_granularity == 'ONE_HOUR'
        assert config.market_data.lookback_candles == 500

    def test_paper_config_defaults(self):
        paper = PaperConfig()
        assert paper.starting_cash == Decimal('100000')
        assert paper.taker_fee_bps == 60  # 0.60%
        assert paper.maker_fee_bps == 40  # 0.40%
        assert paper.slippage_bps == 5

    def test_live_config_defaults_disabled(self):
        live = LiveConfig()
        assert live.enabled is False
        assert live.api_key_name is None
        assert live.api_key_secret is None
        assert live.passphrase is None
        assert live.base_url == 'https://api.coinbase.com'
        assert live.jwt_ttl_seconds == 110  # 2 min minus buffer

    def test_risk_config_validation_max_position(self):
        with pytest.raises(ValueError, match='max_position_pct must be in'):
            RiskConfig(max_position_pct=Decimal('1.5'))

    def test_risk_config_validation_negative(self):
        with pytest.raises(ValueError, match='max_position_pct must be in'):
            RiskConfig(max_position_pct=Decimal('-0.1'))

    def test_live_config_fail_closed_no_credentials(self):
        live = LiveConfig(enabled=True, api_key_name='', api_key_secret='')
        assert live.is_configured() is False
        with pytest.raises(RuntimeError, match='Live trading not configured'):
            live.validate_or_raise()

    def test_live_config_fail_closed_partial_credentials(self):
        live = LiveConfig(enabled=True, api_key_name='org/key', api_key_secret='')
        assert live.is_configured() is False
        with pytest.raises(RuntimeError, match='Live trading not configured'):
            live.validate_or_raise()

    def test_live_config_configured_with_credentials(self):
        live = LiveConfig(
            enabled=True,
            api_key_name='organizations/123/apiKeys/abc',
            api_key_secret='-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEIBx/placeholder/key/for/testing/only\n-----END EC PRIVATE KEY-----',
        )
        assert live.is_configured() is True
        # Should not raise
        live.validate_or_raise()

    def test_load_config_from_env_paper_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / '.env'
            env_file.write_text('AURUM_MODE=paper\nAURUM_STARTING_CASH=50000\n')
            os.environ['AURUM_MODE'] = 'paper'
            os.environ['AURUM_STARTING_CASH'] = '50000'
            try:
                config = load_config_from_env()
                assert config.mode == 'paper'
                assert config.paper.starting_cash == Decimal('50000')
            finally:
                del os.environ['AURUM_MODE']
                del os.environ['AURUM_STARTING_CASH']

    def test_load_config_from_env_live_mode_fail_closed(self):
        os.environ['AURUM_MODE'] = 'live'
        os.environ['AURUM_LIVE_ENABLED'] = 'true'
        try:
            config = load_config_from_env()
            assert config.mode == 'live'
            assert config.live.enabled is True
            # But not configured without credentials
            assert config.live.is_configured() is False
        finally:
            del os.environ['AURUM_MODE']
            del os.environ['AURUM_LIVE_ENABLED']

    def test_load_config_merges_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_file = Path(tmp) / 'config.yaml'
            config_file.write_text("""
mode: paper
paper:
  starting_cash: "75000"
  taker_fee_bps: 50
risk:
  max_position_pct: "0.15"
""")
            # Environment should override file
            os.environ['AURUM_STARTING_CASH'] = '80000'
            try:
                config = load_config(config_file)
                assert config.mode == 'paper'
                # Env overrides file
                assert config.paper.starting_cash == Decimal('80000')
                # File values not overridden
                assert config.paper.taker_fee_bps == 50
                assert config.risk.max_position_pct == Decimal('0.15')
            finally:
                del os.environ['AURUM_STARTING_CASH']


class TestConfigDecimalPrecision:
    def test_decimal_arithmetic_no_float(self):
        config = Config()
        cash = config.paper.starting_cash
        position_size = cash * config.risk.max_position_pct
        assert position_size == Decimal('10000.0')
        assert isinstance(position_size, Decimal)

    def test_fee_calculation_bps(self):
        config = Config()
        notional = Decimal('10000')
        fee = notional * Decimal(config.paper.taker_fee_bps) / Decimal('10000')
        assert fee == Decimal('60.00')  # 60 bps = 0.60%


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
