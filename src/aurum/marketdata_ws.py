"""WebSocket market data client for Coinbase Advanced Trade.

Real-time orderbook (level2), trades, and ticker streams.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Callable

import websockets

from aurum.config import Config, MarketDataConfig
from aurum.marketdata import Product, ProductType

logger = logging.getLogger(__name__)


@dataclass
class OrderBookLevel:
    """Single price level in the orderbook."""
    price: Decimal
    size: Decimal


@dataclass
class OrderBook:
    """Level 2 orderbook snapshot."""
    product_id: str
    bids: list[OrderBookLevel]  # Sorted descending (best bid first)
    asks: list[OrderBookLevel]  # Sorted ascending (best ask first)
    timestamp: int
    sequence: int

    @property
    def best_bid(self) -> Decimal | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return self.asks[0].price if self.asks else None

    @property
    def spread(self) -> Decimal | None:
        if self.best_bid and self.best_ask:
            return self.best_ask - self.best_bid
        return None

    @property
    def mid_price(self) -> Decimal | None:
        if self.best_bid and self.best_ask:
            return (self.best_bid + self.best_ask) / Decimal("2")
        return None


@dataclass
class Trade:
    """Individual trade from the trades channel."""
    product_id: str
    trade_id: str
    price: Decimal
    size: Decimal
    side: str  # BUY or SELL
    time: int


class MarketDataClientWS:
    """WebSocket client for Coinbase Advanced Trade real-time market data.

    Endpoint: wss://advanced-trade-ws.coinbase.com
    Channels: level2, trades, ticker, ticker_batch, candles, user

    Maintains local orderbook state with automatic reconnection.
    """

    WS_URL = "wss://advanced-trade-ws.coinbase.com"
    RECONNECT_BASE_DELAY = 1.0
    RECONNECT_MAX_DELAY = 60.0
    HEARTBEAT_INTERVAL = 30.0

    def __init__(
        self,
        config: Config,
        on_orderbook: Callable[[OrderBook], None] | None = None,
        on_trade: Callable[[Trade], None] | None = None,
        on_ticker: Callable[[dict], None] | None = None,
    ):
        self.config = config
        self.market_config: MarketDataConfig = config.market_data
        self.on_orderbook = on_orderbook
        self.on_trade = on_trade
        self.on_ticker = on_ticker

        self._orderbooks: dict[str, OrderBook] = {}
        self._running = False
        self._ws: websockets.WebSocketClientProtocol | None = None
        self._tasks: list[asyncio.Task] = []
        self._subscribed_products: set[str] = set()
        self._reconnect_delay = self.RECONNECT_BASE_DELAY

    # -- lifecycle --------------------------------------------------------

    async def start(self, products: list[str] | None = None) -> None:
        """Connect and subscribe to products."""
        if self._running:
            return
        self._running = True
        self._reconnect_delay = self.RECONNECT_BASE_DELAY

        # Default to BTC-USD if no products specified
        if products is None:
            products = ["BTC-USD"]

        self._subscribed_products = set(products)

        # Start connection task
        self._tasks.append(asyncio.create_task(self._run_loop()))

        # Wait for initial connection
        await asyncio.sleep(0.5)

    async def stop(self) -> None:
        """Disconnect and cleanup."""
        self._running = False

        if self._ws:
            await self._ws.close()
            self._ws = None

        for task in self._tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()

        self._orderbooks.clear()
        self._subscribed_products.clear()

    # -- subscription -----------------------------------------------------

    async def subscribe(self, products: list[str], channels: list[str] | None = None) -> None:
        """Subscribe to additional products/channels."""
        if channels is None:
            channels = ["level2", "trades"]

        new_products = set(products) - self._subscribed_products
        if not new_products:
            return

        self._subscribed_products.update(new_products)

        if self._ws and self._ws.open:
            await self._send_subscribe(list(new_products), channels)

    async def unsubscribe(self, products: list[str]) -> None:
        """Unsubscribe from products."""
        to_remove = set(products) & self._subscribed_products
        if not to_remove:
            return

        self._subscribed_products -= to_remove

        if self._ws and self._ws.open:
            await self._send_unsubscribe(list(to_remove))

        for pid in to_remove:
            self._orderbooks.pop(pid, None)

    # -- public accessors -------------------------------------------------

    def get_orderbook(self, product_id: str) -> OrderBook | None:
        """Get current orderbook snapshot for a product."""
        return self._orderbooks.get(product_id)

    def get_all_orderbooks(self) -> dict[str, OrderBook]:
        """Get all current orderbook snapshots."""
        return self._orderbooks.copy()

    def is_connected(self) -> bool:
        return self._ws is not None and self._ws.open

    # -- internal ---------------------------------------------------------

    async def _run_loop(self) -> None:
        """Main connection loop with reconnection logic."""
        while self._running:
            try:
                await self._connect()
                await self._receive_loop()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"WS connection error: {e}, reconnecting in {self._reconnect_delay:.1f}s")
                await asyncio.sleep(self._reconnect_delay)
                self._reconnect_delay = min(self._reconnect_delay * 2, self.RECONNECT_MAX_DELAY)
            finally:
                if self._ws:
                    await self._ws.close()
                    self._ws = None

    async def _connect(self) -> None:
        """Establish WebSocket connection."""
        self._ws = await websockets.connect(
            self.WS_URL,
            ping_interval=self.HEARTBEAT_INTERVAL,
            ping_timeout=10,
            close_timeout=5,
        )
        logger.info("WS connected to %s", self.WS_URL)
        self._reconnect_delay = self.RECONNECT_BASE_DELAY

        # Subscribe to products
        if self._subscribed_products:
            await self._send_subscribe(list(self._subscribed_products))

    async def _send_subscribe(self, products: list[str], channels: list[str] | None = None) -> None:
        """Send subscribe message."""
        if channels is None:
            channels = ["level2", "trades"]

        msg = {
            "type": "subscribe",
            "product_ids": products,
            "channels": channels,
        }
        await self._ws.send(json.dumps(msg))
        logger.info("Subscribed to %s: %s", products, channels)

    async def _send_unsubscribe(self, products: list[str]) -> None:
        """Send unsubscribe message."""
        msg = {
            "type": "unsubscribe",
            "product_ids": products,
        }
        await self._ws.send(json.dumps(msg))
        logger.info("Unsubscribed from %s", products)

    async def _receive_loop(self) -> None:
        """Process incoming messages."""
        async for message in self._ws:
            try:
                data = json.loads(message)
                await self._handle_message(data)
            except json.JSONDecodeError:
                logger.warning("Invalid JSON from WS: %s", message[:200])
            except Exception as e:
                logger.error("Error handling WS message: %s", e)

    async def _handle_message(self, data: dict) -> None:
        """Route message to appropriate handler."""
        channel = data.get("channel")
        events = data.get("events", [])

        if channel == "level2":
            for event in events:
                await self._handle_level2(event)
        elif channel == "trades":
            for event in events:
                await self._handle_trade(event)
        elif channel in ("ticker", "ticker_batch"):
            for event in events:
                if self.on_ticker:
                    self.on_ticker(event)
        elif channel == "subscriptions":
            logger.info("Subscription confirmed: %s", data)
        elif channel == "error":
            logger.error("WS error: %s", data)
        else:
            logger.debug("Unhandled channel: %s", channel)

    async def _handle_level2(self, event: dict) -> None:
        """Process level2 orderbook update."""
        product_id = event.get("product_id")
        if not product_id:
            return

        updates = event.get("updates", [])
        snapshot = event.get("snapshot")

        if snapshot:
            # Full snapshot - replace orderbook
            bids = [
                OrderBookLevel(Decimal(b["price_level"]), Decimal(b["new_quantity"]))
                for b in snapshot.get("bids", [])
            ]
            asks = [
                OrderBookLevel(Decimal(a["price_level"]), Decimal(a["new_quantity"]))
                for a in snapshot.get("asks", [])
            ]
            bids.sort(key=lambda x: x.price, reverse=True)
            asks.sort(key=lambda x: x.price)

            self._orderbooks[product_id] = OrderBook(
                product_id=product_id,
                bids=bids,
                asks=asks,
                timestamp=int(snapshot.get("timestamp", time.time())),
                sequence=snapshot.get("sequence", 0),
            )
        else:
            # Incremental updates
            ob = self._orderbooks.get(product_id)
            if ob is None:
                return

            new_bids = list(ob.bids)
            new_asks = list(ob.asks)

            for update in updates:
                price = Decimal(update["price_level"])
                size = Decimal(update["new_quantity"])
                side = update["side"]  # "bid" or "ask"

                if side == "bid":
                    self._apply_update(new_bids, price, size)
                else:
                    self._apply_update(new_asks, price, size)

            new_bids.sort(key=lambda x: x.price, reverse=True)
            new_asks.sort(key=lambda x: x.price)

            self._orderbooks[product_id] = OrderBook(
                product_id=product_id,
                bids=new_bids,
                asks=new_asks,
                timestamp=int(event.get("timestamp", time.time())),
                sequence=event.get("sequence", ob.sequence + 1),
            )

        # Callback
        if self.on_orderbook:
            self.on_orderbook(self._orderbooks[product_id])

    def _apply_update(self, levels: list[OrderBookLevel], price: Decimal, size: Decimal) -> None:
        """Apply a single level update (size=0 means remove)."""
        for i, level in enumerate(levels):
            if level.price == price:
                if size == 0:
                    levels.pop(i)
                else:
                    levels[i] = OrderBookLevel(price, size)
                return
        if size > 0:
            levels.append(OrderBookLevel(price, size))

    async def _handle_trade(self, event: dict) -> None:
        """Process trade event."""
        trade = Trade(
            product_id=event.get("product_id", ""),
            trade_id=event.get("trade_id", ""),
            price=Decimal(event.get("price", "0")),
            size=Decimal(event.get("size", "0")),
            side=event.get("side", "UNKNOWN"),
            time=int(event.get("time", time.time())),
        )
        if self.on_trade:
            self.on_trade(trade)


# Synchronous wrapper for non-async code
class SyncMarketDataClientWS:
    """Synchronous wrapper around MarketDataClientWS for use in sync code."""

    def __init__(self, config: Config):
        self.config = config
        self._client: MarketDataClientWS | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread = None
        self._orderbooks: dict[str, OrderBook] = {}

    def start(self, products: list[str] | None = None) -> None:
        """Start the WebSocket client in a background thread."""
        import threading

        def run_loop():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._client = MarketDataClientWS(
                self.config,
                on_orderbook=self._on_orderbook,
            )
            self._loop.run_until_complete(self._client.start(products))
            self._loop.run_forever()

        self._thread = threading.Thread(target=run_loop, daemon=True)
        self._thread.start()

        # Wait for connection
        import time
        for _ in range(50):
            if self._client and self._client.is_connected():
                break
            time.sleep(0.1)

    def stop(self) -> None:
        """Stop the WebSocket client."""
        if self._loop and self._client:
            asyncio.run_coroutine_threadsafe(self._client.stop(), self._loop)
        if self._thread:
            self._thread.join(timeout=5)

    def _on_orderbook(self, ob: OrderBook) -> None:
        self._orderbooks[ob.product_id] = ob

    def get_orderbook(self, product_id: str) -> OrderBook | None:
        return self._orderbooks.get(product_id)

    def is_connected(self) -> bool:
        return self._client is not None and self._client.is_connected()