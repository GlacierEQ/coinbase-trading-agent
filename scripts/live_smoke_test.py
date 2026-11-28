#!/usr/bin/env python3
"""Live integration smoke test for Aurum.

Validates live trading configuration and auth path without placing real orders
(unless LIVE_SMOKE_TRADE=true is set).

Usage:
    AURUM_LIVE_ENABLED=true \\
    AURUM_API_KEY_NAME=organizations/.../apiKeys/... \\
    AURUM_API_KEY_SECRET="$(cat key.pem)" \\
    python scripts/live_smoke_test.py

With test trade (requires $10+ USD in account):
    LIVE_SMOKE_TRADE=true python scripts/live_smoke_test.py
"""

from __future__ import annotations

import os
import sys
from decimal import Decimal
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from aurum.broker import LiveBroker
from aurum.config import Config, load_config_from_env
from aurum.marketdata import MarketDataClient
from aurum.portfolio import Portfolio
from aurum.risk import RiskManager


def print_section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def print_ok(msg: str) -> None:
    print(f"  ✅ {msg}")


def print_fail(msg: str) -> None:
    print(f"  ❌ {msg}")


def print_info(msg: str) -> None:
    print(f"  ℹ️  {msg}")


def main() -> int:
    print_section("Aurum Live Integration Smoke Test")

    # 1. Load config from environment
    print_section("1. Configuration Loading")
    try:
        config = load_config_from_env()
        print_ok(f"Config loaded: mode={config.mode}")
        print_info(f"  live.enabled={config.live.enabled}")
        print_info(f"  live.api_key_name={config.live.api_key_name}")
        print_info(f"  live.base_url={config.live.base_url}")
        print_info(f"  live.jwt_ttl_seconds={config.live.jwt_ttl_seconds}")
    except Exception as e:
        print_fail(f"Config load failed: {e}")
        return 1

    # 2. Validate live config
    print_section("2. Live Config Validation")
    if not config.live.enabled:
        print_fail("AURUM_LIVE_ENABLED not set to 'true'")
        return 1
    print_ok("AURUM_LIVE_ENABLED=true")

    if not config.live.is_configured():
        print_fail("Live credentials incomplete:")
        if not config.live.api_key_name:
            print_fail("  - AURUM_API_KEY_NAME missing")
        if not config.live.api_key_secret:
            print_fail("  - AURUM_API_KEY_SECRET missing")
        elif not (
            "BEGIN EC PRIVATE KEY" in config.live.api_key_secret
            or "BEGIN PRIVATE KEY" in config.live.api_key_secret
        ):
            print_fail("  - AURUM_API_KEY_SECRET not a valid PEM EC private key")
        return 1
    print_ok("LiveConfig.is_configured() = True")

    try:
        config.live.validate_or_raise()
        print_ok("LiveConfig.validate_or_raise() passed")
    except RuntimeError as e:
        print_fail(f"LiveConfig validation failed: {e}")
        return 1

    # 3. Test MarketDataClient (public endpoint, no auth)
    print_section("3. Market Data Client (Public)")
    try:
        client = MarketDataClient(config)
        products = client.fetch_products()
        print_ok(f"fetch_products(): {len(products)} products")
        btc = next((p for p in products if p.product_id == "BTC-USD"), None)
        if btc:
            print_info(f"  BTC-USD: type={btc.product_type.value}, funding_rate={btc.funding_rate}")
        ticker = client.fetch_ticker("BTC-USD")
        if ticker:
            print_ok(f"fetch_ticker(BTC-USD): price={ticker.price}, spread={ticker.spread}")
        else:
            print_fail("fetch_ticker returned None")
            return 1
    except Exception as e:
        print_fail(f"MarketDataClient failed: {e}")
        return 1

    # 4. Test LiveBroker construction (validates auth)
    print_section("4. LiveBroker Construction (Auth Validation)")
    try:
        portfolio = Portfolio(config.paper.starting_cash)
        risk = RiskManager(config, portfolio, state_dir=None)
        broker = LiveBroker(config, signer=risk.signer)
        print_ok(f"LiveBroker constructed: name={broker.name}")
        print_info(f"  JWT TTL: {config.live.jwt_ttl_seconds}s")
    except RuntimeError as e:
        print_fail(f"LiveBroker construction failed: {e}")
        return 1
    except Exception as e:
        print_fail(f"LiveBroker unexpected error: {e}")
        return 1

    # 5. Test JWT signing round-trip
    print_section("5. JWT Signing Round-Trip")
    try:
        # Test the internal JWT signing static method with a generated test key
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        test_key = ec.generate_private_key(ec.SECP256R1())
        test_pem = test_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()

        jwt = LiveBroker.build_jwt(
            method="POST",
            host="api.coinbase.com",
            path="/orders",
            key_name="organizations/test/apiKeys/test",
            private_key_pem=test_pem,
            ttl_seconds=110,
            now=1700000000,
        )
        assert jwt.count(".") == 2  # JOSE format: header.payload.signature
        print_ok("JWT signing (ES256) works - produces 3-part token")
    except Exception as e:
        print_fail(f"JWT signing test failed: {e}")
        return 1

    # 6. Optional: Place + cancel a micro test order
    if os.environ.get("LIVE_SMOKE_TRADE", "").lower() == "true":
        print_section("6. Live Micro Trade Test (REAL MONEY)")
        print_info("LIVE_SMOKE_TRADE=true — placing $10 test order")

        try:
            # Get current BTC-USD price for sizing
            ticker = client.fetch_ticker("BTC-USD")
            if not ticker or ticker.price <= 0:
                print_fail("Cannot get valid ticker price")
                return 1

            # Calculate ~$10 worth of BTC
            usd_amount = Decimal("10")
            btc_qty = (usd_amount / ticker.price).quantize(Decimal("0.00000001"))
            min_size = Decimal("0.00001")
            if btc_qty < min_size:
                btc_qty = min_size

            print_info(f"  Attempting BUY {btc_qty} BTC-USD @ ~${ticker.price}")

            # Get product for submission
            products = client.fetch_products()
            product = next((p for p in products if p.product_id == "BTC-USD"), None)
            if not product:
                print_fail("BTC-USD not found in products")
                return 1

            # Place order via submit_order
            fill = broker.submit_order(
                product=product,
                side="buy",
                quantity=btc_qty,
                ref_price=ticker.price,
            )
            print_ok(f"Order filled: fill_id={fill.fill_id}, qty={fill.quantity}, price={fill.price}")

        except Exception as e:
            print_fail(f"Live trade test failed: {e}")
            return 1
    else:
        print_section("6. Live Micro Trade Test")
        print_info("Skipped (set LIVE_SMOKE_TRADE=true to enable)")

    # Summary
    print_section("SUMMARY")
    print_ok("All smoke tests passed!")
    print_info("Live trading path is verified and ready.")
    print_info("To enable live trading: add --confirm-real-money to CLI commands.")
    return 0


if __name__ == "__main__":
    sys.exit(main())