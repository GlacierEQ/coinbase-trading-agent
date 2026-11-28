"""Market data client for Coinbase Advanced Trade public endpoints.

All endpoints use the public market data API (no authentication required).
Rate limited, with automatic retry on 429.
"""

import time
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

import requests

from aurum.config import Config, MarketDataConfig


class ProductType(Enum):
    """Product type classification."""

    SPOT = "SPOT"
    PERP = "PERP"
    FUTURE = "FUTURE"


@dataclass(frozen=True)
class Product:
    """Coinbase product (trading pair)."""

    product_id: str
    base_currency: str
    quote_currency: str
    quote_increment: Decimal
    base_increment: Decimal
    display_name: str
    status: str
    status_message: str | None
    min_market_funds: Decimal
    max_market_funds: Decimal
    max_base_size: Decimal
    max_order_size: Decimal
    base_min_size: Decimal
    quote_min_size: Decimal
    product_type: ProductType = ProductType.SPOT
    funding_rate: Decimal = Decimal("0")
    next_funding_time: int | None = None

    @classmethod
    def from_json(cls, data: dict) -> "Product":
        # Handle both legacy format (base_currency, quote_currency) and current API format
        # (base_currency_id, quote_currency_id / base_name, quote_name)
        base_currency = (
            data.get("base_currency")
            or data.get("base_currency_id")
            or data.get("base_name", "")
        )
        quote_currency = (
            data.get("quote_currency")
            or data.get("quote_currency_id")
            or data.get("quote_name", "")
        )

        # Status: current API uses online/offline; legacy also carried a message.
        status = data.get("status", "unknown")
        status_message = data.get("status_message")

        # Size limits: quote_min/max_size and base_min/max_size on the current API.
        min_market_funds = Decimal(
            data.get("min_market_funds") or data.get("quote_min_size") or "10"
        )
        max_market_funds = Decimal(
            data.get("max_market_funds") or data.get("quote_max_size") or "1000000"
        )
        max_base_size = Decimal(data.get("max_base_size") or data.get("base_max_size") or "100")
        max_order_size = Decimal(data.get("max_order_size") or data.get("base_max_size") or "100")
        base_min_size = Decimal(data.get("base_min_size") or "0.00001")
        quote_min_size = Decimal(data.get("quote_min_size") or "0.01")

        # Product type: Coinbase Advanced Trade uses 'product_type' field
        # (e.g., "SPOT", "PERP", "FUTURE"). Default to SPOT.
        product_type_str = data.get("product_type", "SPOT").upper()
        try:
            product_type = ProductType(product_type_str)
        except ValueError:
            product_type = ProductType.SPOT

        # Funding rate: 8-hour rate as decimal (e.g., 0.0001 = 0.01% per 8h)
        funding_rate = Decimal(str(data.get("funding_rate", "0") or "0"))
        next_funding_time = data.get("next_funding_time")
        if next_funding_time is not None:
            next_funding_time = int(next_funding_time)

        return cls(
            product_id=data["product_id"],
            base_currency=base_currency,
            quote_currency=quote_currency,
            quote_increment=Decimal(data["quote_increment"]),
            base_increment=Decimal(data["base_increment"]),
            display_name=data.get("display_name", data["product_id"]),
            status=status,
            status_message=status_message,
            min_market_funds=min_market_funds,
            max_market_funds=max_market_funds,
            max_base_size=max_base_size,
            max_order_size=max_order_size,
            base_min_size=base_min_size,
            quote_min_size=quote_min_size,
            product_type=product_type,
            funding_rate=funding_rate,
            next_funding_time=next_funding_time,
        )

    def is_tradable(self) -> bool:
        return self.status == "online"

    def is_perp_or_future(self) -> bool:
        return self.product_type in (ProductType.PERP, ProductType.FUTURE)


@dataclass(frozen=True)
class Candle:
    """OHLCV candle."""

    timestamp: int
    low: Decimal
    high: Decimal
    open: Decimal
    close: Decimal
    volume: Decimal
    funding_rate: Decimal = Decimal("0")

    @classmethod
    def from_json(cls, data: dict) -> "Candle":
        # Current API: {start, low, high, open, close, volume}; legacy was an array.
        if isinstance(data, list):
            # Legacy array format
            return cls(
                timestamp=int(data[0]),
                low=Decimal(data[1]),
                high=Decimal(data[2]),
                open=Decimal(data[3]),
                close=Decimal(data[4]),
                volume=Decimal(data[5]),
            )
        # Current object format
        funding_rate = Decimal(str(data.get("funding_rate", "0") or "0"))
        return cls(
            timestamp=int(data["start"]),
            low=Decimal(data["low"]),
            high=Decimal(data["high"]),
            open=Decimal(data["open"]),
            close=Decimal(data["close"]),
            volume=Decimal(data["volume"]),
            funding_rate=funding_rate,
        )

    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    @property
    def range(self) -> Decimal:
        return self.high - self.low

    @property
    def body(self) -> Decimal:
        return abs(self.close - self.open)

    @property
    def upper_wick(self) -> Decimal:
        if self.is_bullish:
            return self.high - self.close
        return self.high - self.open

    @property
    def lower_wick(self) -> Decimal:
        if self.is_bullish:
            return self.open - self.low
        return self.close - self.low


@dataclass(frozen=True)
class Ticker:
    """Current ticker snapshot."""

    product_id: str
    price: Decimal
    volume_24h: Decimal
    best_bid: Decimal
    best_ask: Decimal
    time: str

    @classmethod
    def from_json(cls, data: dict) -> "Ticker":
        # Current API returns: {trades: [...], best_bid: "...", best_ask: "..."}
        # Use mid price as current price, latest trade time
        best_bid = Decimal(data.get("best_bid", "0"))
        best_ask = Decimal(data.get("best_ask", "0"))
        price = (best_bid + best_ask) / Decimal("2") if best_bid and best_ask else Decimal("0")

        # Get latest trade for time and volume estimation
        trades = data.get("trades", [])
        latest_trade = trades[0] if trades else {}
        time = latest_trade.get("time", "")

        # Volume 24h not in this endpoint; use 0 as placeholder
        volume_24h = Decimal("0")

        return cls(
            product_id=data.get("product_id", latest_trade.get("product_id", "")),
            price=price,
            volume_24h=volume_24h,
            best_bid=best_bid,
            best_ask=best_ask,
            time=time,
        )

    @property
    def spread(self) -> Decimal:
        return self.best_ask - self.best_bid

    @property
    def mid_price(self) -> Decimal:
        return (self.best_bid + self.best_ask) / Decimal("2")


class MarketDataClient:
    """Client for Coinbase Advanced Trade public market data endpoints.

    Base URL: https://api.coinbase.com/api/v3/brokerage/market
    All endpoints are public (no auth required).
    """

    BASE_URL = "https://api.coinbase.com/api/v3/brokerage/market"

    def __init__(self, config: Config):
        self.config = config
        self.market_config: MarketDataConfig = config.market_data
        self.base_url = self.BASE_URL
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Aurum/0.1.0"})
        self._last_request_time = 0.0
        self.min_request_interval = 1.0 / self.market_config.rate_limit_rps

    def _rate_limit(self) -> None:
        """Enforce rate limiting between requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)

    def _request(
        self, method: str, path: str, params: dict | None = None, max_retries: int = 3
    ) -> requests.Response:
        """Make HTTP request with rate limiting and retry on 429."""
        url = f"{self.base_url}{path}"
        self._rate_limit()

        for _attempt in range(max_retries):
            self._last_request_time = time.time()
            if method == "GET":
                response = self.session.get(url, params=params, timeout=10)
            else:
                response = self.session.request(method, url, params=params, timeout=10)

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "1")
                try:
                    wait = float(retry_after)
                except ValueError:
                    wait = 1.0
                # Cap wait time
                wait = min(wait, 60.0)
                time.sleep(wait)
                continue

            if 200 <= response.status_code < 300:
                return response

            # Non-retryable error
            response.raise_for_status()

        raise RuntimeError(f"Max retries exceeded for {method} {path}")

    def fetch_products(self) -> list[Product]:
        """Fetch all tradeable products."""
        response = self._request("GET", "/products")
        data = response.json()
        # Public endpoint returns array directly
        if isinstance(data, list):
            return [Product.from_json(p) for p in data]
        # Fallback for wrapped format
        return [Product.from_json(p) for p in data.get("products", [])]

    def fetch_candles(
        self,
        product_id: str,
        granularity: str,
        start: int | None = None,
        end: int | None = None,
        limit: int = 300,
    ) -> list[Candle]:
        """Fetch candles for a product.

        Args:
            product_id: e.g., "BTC-USD"
            granularity: ONE_MINUTE, FIVE_MINUTE, FIFTEEN_MINUTE, THIRTY_MINUTE,
                         ONE_HOUR, TWO_HOUR, SIX_HOUR, ONE_DAY
            start: Unix timestamp (seconds)
            end: Unix timestamp (seconds)
            limit: Max candles to return (max 350 per Coinbase)

        Returns:
            List of Candle objects, oldest first.
        """
        params = {"granularity": granularity, "limit": str(min(limit, 350))}
        if start is not None:
            params["start"] = str(start)
        if end is not None:
            params["end"] = str(end)

        response = self._request("GET", f"/products/{product_id}/candles", params=params)
        data = response.json()
        # Current API returns: {candles: [{start, low, high, open, close, volume}, ...]}
        candles_data = data.get("candles", []) if isinstance(data, dict) else data
        candles = [Candle.from_json(c) for c in candles_data]
        # Coinbase returns newest first; reverse for chronological order
        return list(reversed(candles))

    def fetch_ticker(self, product_id: str) -> Ticker | None:
        """Fetch current ticker for a product."""
        try:
            response = self._request("GET", f"/products/{product_id}/ticker")
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                return None
            raise
        data = response.json()
        return Ticker.from_json(data)

    def fetch_product_book(self, product_id: str, limit: int = 100) -> dict:
        """Fetch order book (level 2) for a product."""
        response = self._request(
            "GET", "/product_book", params={"product_id": product_id, "limit": str(limit)}
        )
        return response.json()

    def fetch_funding_rate(self, product_id: str) -> dict | None:
        """Fetch current funding rate for a perpetual/future product.

        Returns dict with 'funding_rate', 'next_funding_time' or None if not a perp/future.
        """
        try:
            response = self._request("GET", f"/products/{product_id}/funding_rate")
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                return None
            raise
        return response.json()


def fetch_products(config: Config) -> list[Product]:
    """Convenience function to fetch products."""
    return MarketDataClient(config).fetch_products()


def fetch_candles(
    config: Config,
    product_id: str,
    granularity: str,
    start: int | None = None,
    end: int | None = None,
    limit: int = 300,
) -> list[Candle]:
    """Convenience function to fetch candles."""
    return MarketDataClient(config).fetch_candles(product_id, granularity, start, end, limit)


def fetch_ticker(config: Config, product_id: str) -> Ticker | None:
    """Convenience function to fetch ticker."""
    return MarketDataClient(config).fetch_ticker(product_id)