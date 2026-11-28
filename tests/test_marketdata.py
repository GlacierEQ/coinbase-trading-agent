"""Tests for market data module."""

from decimal import Decimal
from unittest.mock import Mock, patch

import pytest
import requests

from aurum.config import Config
from aurum.marketdata import (
    Candle,
    MarketDataClient,
    Product,
    ProductType,
    Ticker,
    fetch_candles,
    fetch_products,
    fetch_ticker,
)


class TestProduct:
    def test_product_from_json(self):
        data = {
            "product_id": "BTC-USD",
            "base_currency": "BTC",
            "quote_currency": "USD",
            "quote_increment": "0.01",
            "base_increment": "0.00000001",
            "display_name": "BTC/USD",
            "status": "online",
            "status_message": None,
            "min_market_funds": "10",
            "max_market_funds": "1000000",
            "max_base_size": "100",
            "max_order_size": "100",
            "base_min_size": "0.00001",
            "quote_min_size": "0.01",
        }
        product = Product.from_json(data)
        assert product.product_id == "BTC-USD"
        assert product.base_currency == "BTC"
        assert product.quote_currency == "USD"
        assert product.quote_increment == Decimal("0.01")
        assert product.base_increment == Decimal("0.00000001")
        assert product.status == "online"

    def test_product_is_tradable(self):
        product = Product(
            product_id="BTC-USD",
            base_currency="BTC",
            quote_currency="USD",
            quote_increment=Decimal("0.01"),
            base_increment=Decimal("0.00000001"),
            display_name="BTC/USD",
            status="online",
            status_message=None,
            min_market_funds=Decimal("10"),
            max_market_funds=Decimal("1000000"),
            max_base_size=Decimal("100"),
            max_order_size=Decimal("100"),
            base_min_size=Decimal("0.00001"),
            quote_min_size=Decimal("0.01"),
        )
        assert product.is_tradable() is True

    def test_product_not_tradable_offline(self):
        product = Product(
            product_id="BTC-USD",
            base_currency="BTC",
            quote_currency="USD",
            quote_increment=Decimal("0.01"),
            base_increment=Decimal("0.00000001"),
            display_name="BTC/USD",
            status="offline",
            status_message="Delisted",
            min_market_funds=Decimal("10"),
            max_market_funds=Decimal("1000000"),
            max_base_size=Decimal("100"),
            max_order_size=Decimal("100"),
            base_min_size=Decimal("0.00001"),
            quote_min_size=Decimal("0.01"),
        )
        assert product.is_tradable() is False

    def test_product_from_json_with_product_type_and_funding(self):
        data = {
            "product_id": "BTC-PERP",
            "base_currency": "BTC",
            "quote_currency": "USD",
            "quote_increment": "0.01",
            "base_increment": "0.00000001",
            "display_name": "BTC-PERP",
            "status": "online",
            "status_message": None,
            "min_market_funds": "10",
            "max_market_funds": "1000000",
            "max_base_size": "100",
            "max_order_size": "100",
            "base_min_size": "0.00001",
            "quote_min_size": "0.01",
            "product_type": "PERP",
            "funding_rate": "0.0001",
            "next_funding_time": "1700000000",
        }
        product = Product.from_json(data)
        assert product.product_type == ProductType.PERP
        assert product.funding_rate == Decimal("0.0001")
        assert product.next_funding_time == 1700000000
        assert product.is_perp_or_future() is True

    def test_product_from_json_defaults_to_spot(self):
        data = {
            "product_id": "BTC-USD",
            "base_currency": "BTC",
            "quote_currency": "USD",
            "quote_increment": "0.01",
            "base_increment": "0.00000001",
            "display_name": "BTC/USD",
            "status": "online",
            "status_message": None,
            "min_market_funds": "10",
            "max_market_funds": "1000000",
            "max_base_size": "100",
            "max_order_size": "100",
            "base_min_size": "0.00001",
            "quote_min_size": "0.01",
        }
        product = Product.from_json(data)
        assert product.product_type == ProductType.SPOT
        assert product.funding_rate == Decimal("0")
        assert product.next_funding_time is None
        assert product.is_perp_or_future() is False

    def test_product_from_json_unknown_type_defaults_to_spot(self):
        data = {
            "product_id": "BTC-WEIRD",
            "base_currency": "BTC",
            "quote_currency": "USD",
            "quote_increment": "0.01",
            "base_increment": "0.00000001",
            "display_name": "BTC-WEIRD",
            "status": "online",
            "status_message": None,
            "min_market_funds": "10",
            "max_market_funds": "1000000",
            "max_base_size": "100",
            "max_order_size": "100",
            "base_min_size": "0.00001",
            "quote_min_size": "0.01",
            "product_type": "UNKNOWN",
        }
        product = Product.from_json(data)
        assert product.product_type == ProductType.SPOT


class TestCandle:
    def test_candle_from_json(self):
        # Current API format: object with start, low, high, open, close, volume
        data = {
            "start": "1700000000",
            "low": "42000.00",
            "high": "43000.00",
            "open": "42500.00",
            "close": "42800.00",
            "volume": "100.5",
        }
        candle = Candle.from_json(data)
        assert candle.timestamp == 1700000000
        assert candle.low == Decimal("42000.00")
        assert candle.high == Decimal("43000.00")
        assert candle.open == Decimal("42500.00")
        assert candle.close == Decimal("42800.00")
        assert candle.volume == Decimal("100.5")
        assert candle.funding_rate == Decimal("0")

    def test_candle_from_json_with_funding_rate(self):
        data = {
            "start": "1700000000",
            "low": "42000.00",
            "high": "43000.00",
            "open": "42500.00",
            "close": "42800.00",
            "volume": "100.5",
            "funding_rate": "0.0001",
        }
        candle = Candle.from_json(data)
        assert candle.funding_rate == Decimal("0.0001")

    def test_candle_from_json_legacy_array(self):
        # Legacy array format for backward compatibility
        data = ["1700000000", "42000.00", "43000.00", "42500.00", "42800.00", "100.5"]
        candle = Candle.from_json(data)
        assert candle.timestamp == 1700000000
        assert candle.low == Decimal("42000.00")
        assert candle.high == Decimal("43000.00")
        assert candle.open == Decimal("42500.00")
        assert candle.close == Decimal("42800.00")
        assert candle.volume == Decimal("100.5")
        assert candle.funding_rate == Decimal("0")

    def test_candle_properties(self):
        candle = Candle(
            timestamp=1700000000,
            low=Decimal("42000"),
            high=Decimal("43000"),
            open=Decimal("42500"),
            close=Decimal("42800"),
            volume=Decimal("100.5"),
        )
        assert candle.is_bullish is True
        assert candle.is_bearish is False
        assert candle.range == Decimal("1000")
        assert candle.body == Decimal("300")
        assert candle.upper_wick == Decimal("200")
        assert candle.lower_wick == Decimal("500")

    def test_candle_bearish(self):
        candle = Candle(
            timestamp=1700000000,
            low=Decimal("42000"),
            high=Decimal("43000"),
            open=Decimal("42800"),
            close=Decimal("42500"),
            volume=Decimal("100.5"),
        )
        assert candle.is_bullish is False
        assert candle.is_bearish is True


class TestTicker:
    def test_ticker_from_json(self):
        # Current API format: trades + best_bid/best_ask
        data = {
            "trades": [
                {
                    "trade_id": "12345",
                    "product_id": "BTC-USD",
                    "price": "42800.50",
                    "size": "0.1",
                    "time": "2024-01-01T00:00:00Z",
                    "side": "BUY",
                }
            ],
            "best_bid": "42800.00",
            "best_ask": "42801.00",
        }
        ticker = Ticker.from_json(data)
        assert ticker.product_id == "BTC-USD"
        assert ticker.price == Decimal("42800.50")
        assert ticker.volume_24h == Decimal("0")  # Not in this endpoint
        assert ticker.best_bid == Decimal("42800.00")
        assert ticker.best_ask == Decimal("42801.00")
        assert ticker.spread == Decimal("1.00")
        assert ticker.mid_price == Decimal("42800.50")
        assert ticker.time == "2024-01-01T00:00:00Z"


class TestMarketDataClient:
    def setup_method(self):
        self.config = Config()
        self.client = MarketDataClient(self.config)

    def test_client_initialization(self):
        assert self.client.config == self.config
        assert self.client.base_url == "https://api.coinbase.com/api/v3/brokerage/market"

    @patch("aurum.marketdata.requests.Session.get")
    def test_fetch_products_success(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 200
        # Public API returns array directly
        mock_response.json.return_value = [
            {
                "product_id": "BTC-USD",
                "base_currency": "BTC",
                "quote_currency": "USD",
                "quote_increment": "0.01",
                "base_increment": "0.00000001",
                "display_name": "BTC/USD",
                "status": "online",
                "status_message": None,
                "min_market_funds": "10",
                "max_market_funds": "1000000",
                "max_base_size": "100",
                "max_order_size": "100",
                "base_min_size": "0.00001",
                "quote_min_size": "0.01",
            }
        ]
        mock_get.return_value = mock_response

        products = self.client.fetch_products()
        assert len(products) == 1
        assert products[0].product_id == "BTC-USD"
        mock_get.assert_called_once()

    @patch("aurum.marketdata.requests.Session.get")
    def test_fetch_products_rate_limit_retry(self, mock_get):
        # First call: 429, second call: 200
        mock_response_429 = Mock()
        mock_response_429.status_code = 429
        mock_response_429.headers = {"Retry-After": "0"}  # Immediate retry for test

        mock_response_200 = Mock()
        mock_response_200.status_code = 200
        # Public API returns array directly
        mock_response_200.json.return_value = []

        mock_get.side_effect = [mock_response_429, mock_response_200]

        products = self.client.fetch_products()
        assert products == []
        assert mock_get.call_count == 2

    @patch("aurum.marketdata.requests.Session.get")
    def test_fetch_products_error_raises(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_get.return_value = mock_response

        with pytest.raises(RuntimeError, match="Max retries exceeded"):
            self.client.fetch_products()

    @patch("aurum.marketdata.requests.Session.get")
    def test_fetch_candles_success(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 200
        # Coinbase returns NEWEST first (reverse chronological)
        mock_response.json.return_value = [
            ["1700003600", "42800", "43200", "42800", "43000", "150"],  # newer
            ["1700000000", "42000", "43000", "42500", "42800", "100"],  # older
        ]
        mock_get.return_value = mock_response

        candles = self.client.fetch_candles(
            "BTC-USD", "ONE_HOUR", start=1700000000, end=1700010000
        )
        assert len(candles) == 2
        # After reversing, should be chronological (oldest first)
        assert candles[0].timestamp == 1700000000
        assert candles[0].close == Decimal("42800")
        assert candles[1].timestamp == 1700003600
        assert candles[1].close == Decimal("43000")
        # Verify params passed
        call_args = mock_get.call_args
        assert call_args[1]["params"]["granularity"] == "ONE_HOUR"
        assert call_args[1]["params"]["start"] == "1700000000"
        assert call_args[1]["params"]["end"] == "1700010000"

    @patch("aurum.marketdata.requests.Session.get")
    def test_fetch_candles_empty_response(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 200
        # Public API returns empty array directly
        mock_response.json.return_value = []
        mock_get.return_value = mock_response

        candles = self.client.fetch_candles("BTC-USD", "ONE_HOUR")
        assert candles == []

    @patch("aurum.marketdata.requests.Session.get")
    def test_fetch_ticker_success(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 200
        # Public API returns object directly
        mock_response.json.return_value = {
            "product_id": "BTC-USD",
            "price": "42800.50",
            "volume_24h": "12345.67",
            "best_bid": "42800.00",
            "best_ask": "42801.00",
            "time": "2024-01-01T00:00:00Z",
        }
        mock_get.return_value = mock_response

        ticker = self.client.fetch_ticker("BTC-USD")
        assert ticker.product_id == "BTC-USD"
        assert ticker.price == Decimal("42800.50")
        assert ticker.spread == Decimal("1.00")

    @patch("aurum.marketdata.requests.Session.get")
    def test_fetch_ticker_not_found(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 404
        # Mock the raise_for_status to raise HTTPError
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            "404 Client Error", response=mock_response
        )
        mock_get.return_value = mock_response

        ticker = self.client.fetch_ticker("INVALID-PAIR")
        assert ticker is None

    def test_rate_limiting_respected(self):
        # Test that client respects rate limit
        client = MarketDataClient(self.config)
        assert client.min_request_interval == 1.0 / self.config.market_data.rate_limit_rps


class TestConvenienceFunctions:
    @patch("aurum.marketdata.MarketDataClient.fetch_products")
    def test_fetch_products_convenience(self, mock_fetch):
        mock_fetch.return_value = []
        result = fetch_products(Config())
        assert result == []
        mock_fetch.assert_called_once()

    @patch("aurum.marketdata.MarketDataClient.fetch_candles")
    def test_fetch_candles_convenience(self, mock_fetch):
        mock_fetch.return_value = []
        result = fetch_candles(Config(), "BTC-USD", "ONE_HOUR")
        assert result == []
        mock_fetch.assert_called_once()

    @patch("aurum.marketdata.MarketDataClient.fetch_ticker")
    def test_fetch_ticker_convenience(self, mock_fetch):
        mock_fetch.return_value = None
        result = fetch_ticker(Config(), "BTC-USD")
        assert result is None
        mock_fetch.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])