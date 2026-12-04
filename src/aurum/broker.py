"""Order execution: simulated paper broker and fail-closed Coinbase live broker.

The live path refuses to construct unless every credential is present and the operator has
explicitly enabled live trading. Real orders are only ever emitted from :class:`LiveBroker`,
which signs each request with a short-lived ES256 JWT.
"""

from __future__ import annotations

import base64
import json
import time
import uuid
from abc import ABC, abstractmethod
from decimal import Decimal

from aurum.approval import (
    Approval,
    ApprovalError,
    ApprovalSigner,
    intent_from_order,
)
from aurum.config import Config
from aurum.marketdata import Product
from aurum.portfolio import Fill, Portfolio

ZERO = Decimal('0')
ONE = Decimal('1')
BPS = Decimal('10000')


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b'=').decode('ascii')


def _quantize_down(value: Decimal, increment: Decimal) -> Decimal:
    if increment <= 0:
        return value
    return (value // increment) * increment


class Broker(ABC):
    """Order-entry boundary."""

    name = 'base'

    def check_approval(
        self,
        product: Product,
        side: str,
        quantity: Decimal,
        approval: Approval | None,
    ) -> None:
        """Refuse any order whose risk approval is missing, mismatched, or expired."""
        if not getattr(self, 'require_approval', False):
            return
        signer = getattr(self, '_signer', None)
        if signer is None:
            raise ApprovalError('approval required but no signer is configured for this broker')
        intent = intent_from_order(product.product_id, side, quantity)
        signer.verify_or_raise(intent, approval)

    @abstractmethod
    def submit_order(
        self,
        product: Product,
        side: str,
        quantity: Decimal,
        ref_price: Decimal | None = None,
        timestamp: str | None = None,
        order_id: str | None = None,
        approval: Approval | None = None,
    ) -> Fill:
        """Submit an order and return the resulting fill."""


class PaperBroker(Broker):
    """Simulated execution with configurable taker fees and slippage."""

    name = 'paper'

    def __init__(
        self,
        config: Config,
        portfolio: Portfolio,
        signer: ApprovalSigner | None = None,
        require_approval: bool = True,
    ):
        self.config = config
        self.portfolio = portfolio
        self._signer = signer
        self.require_approval = require_approval

    def max_affordable_quantity(self, product: Product, ref_price: Decimal) -> Decimal:
        """Largest base quantity cash can buy at ``ref_price`` including fee + slippage."""
        fee_bps = Decimal(str(self.config.paper.taker_fee_bps))
        slip_bps = Decimal(str(self.config.paper.slippage_bps))
        # Fee applies on top of the slipped notional, so the factors multiply.
        per_unit_cost = ref_price * (ONE + slip_bps / BPS) * (ONE + fee_bps / BPS)
        if per_unit_cost <= 0:
            return ZERO
        return _quantize_down(self.portfolio.cash / per_unit_cost, product.base_increment)

    def submit_order(
        self,
        product: Product,
        side: str,
        quantity: Decimal,
        ref_price: Decimal | None = None,
        timestamp: str | None = None,
        order_id: str | None = None,
        approval: Approval | None = None,
    ) -> Fill:
        if side not in ('buy', 'sell'):
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        self.check_approval(product, side, quantity, approval)
        if ref_price is None or ref_price <= 0:
            raise ValueError('paper execution requires a positive reference price')
        if quantity <= 0:
            raise ValueError('quantity must be positive')

        quantity = _quantize_down(quantity, product.base_increment)
        if quantity < product.base_min_size:
            raise ValueError(
                f'quantity {quantity} below {product.product_id} minimum {product.base_min_size}'
            )
        if product.max_base_size > 0 and quantity > product.max_base_size:
            raise ValueError(
                f'quantity {quantity} above {product.product_id} maximum {product.max_base_size}'
            )

        slippage_bps = Decimal(str(self.config.paper.slippage_bps))
        if side == 'buy':
            price = ref_price * (Decimal('1') + slippage_bps / BPS)
        else:
            price = ref_price * (Decimal('1') - slippage_bps / BPS)

        notional = quantity * price
        fee = notional * Decimal(str(self.config.paper.taker_fee_bps)) / BPS
        fill = Fill(
            fill_id=uuid.uuid4().hex,
            product_id=product.product_id,
            side=side,
            quantity=quantity,
            price=price,
            fee=fee,
            slippage=slippage_bps,
            notional=notional,
            timestamp=timestamp,
            order_id=order_id or uuid.uuid4().hex,
            status='filled',
        )
        self.portfolio.apply_fill(fill)
        return fill


class LiveBroker(Broker):
    """Coinbase Advanced Trade brokerage client.

    Fail-closed: construction raises ``RuntimeError`` unless live mode is explicitly enabled
    and all CDP credentials are present.
    """

    name = 'live'
    BASE_URL = 'https://api.coinbase.com/api/v3/brokerage'

    def __init__(
        self,
        config: Config,
        signer: ApprovalSigner | None = None,
        require_approval: bool = True,
    ):
        if not require_approval:
            raise ValueError('LiveBroker requires risk-gate approval and cannot disable it')
        config.live.validate_or_raise()
        self.config = config
        self.live = config.live
        raw_base = self.live.base_url.rstrip('/')
        self.base_url = self.BASE_URL if raw_base == 'https://api.coinbase.com' else raw_base
        self._signer = signer
        self.require_approval = True

    # -- auth ------------------------------------------------------------
    @staticmethod
    def build_jwt(
        method: str,
        host: str,
        path: str,
        key_name: str,
        private_key_pem: str,
        ttl_seconds: int = 110,
        now: int | None = None,
    ) -> str:
        """Build a CDP ES256 JWT (JOSE raw-signature form)."""
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.asymmetric import utils as asym_utils

        now = int(time.time()) if now is None else now
        header = {'alg': 'ES256', 'kid': key_name}
        payload = {
            'sub': key_name,
            'iss': 'cdp',
            'nbf': now,
            'exp': now + ttl_seconds,
            'uri': f'{method} {host}{path}',
        }
        signing_input = (
            _b64url(json.dumps(header, separators=(',', ':')).encode())
            + '.'
            + _b64url(json.dumps(payload, separators=(',', ':')).encode())
        )
        key = serialization.load_pem_private_key(private_key_pem.encode('utf-8'), password=None)
        if not isinstance(key, ec.EllipticCurvePrivateKey):
            raise TypeError('CDP API key must be an EC private key')
        der_signature = key.sign(signing_input.encode('ascii'), ec.ECDSA(hashes.SHA256()))
        r, s = asym_utils.decode_dss_signature(der_signature)
        order = key.curve.key_size // 8 if hasattr(key.curve, 'key_size') else 32
        raw_signature = r.to_bytes(order, 'big') + s.to_bytes(order, 'big')
        return signing_input + '.' + _b64url(raw_signature)

    def _headers(self, method: str, path: str) -> dict:
        assert self.live.api_key_name and self.live.api_key_secret
        token = self.build_jwt(
            method,
            'api.coinbase.com',
            path,
            self.live.api_key_name,
            self.live.api_key_secret,
            ttl_seconds=self.live.jwt_ttl_seconds,
        )
        return {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'}

    # -- orders ---------------------------------------------------------
    def submit_order(
        self,
        product: Product,
        side: str,
        quantity: Decimal,
        ref_price: Decimal | None = None,
        timestamp: str | None = None,
        order_id: str | None = None,
        approval: Approval | None = None,
    ) -> Fill:
        if side not in ('buy', 'sell'):
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        self.check_approval(product, side, quantity, approval)
        quantity = _quantize_down(quantity, product.base_increment)
        if quantity < product.base_min_size:
            raise ValueError(
                f'quantity {quantity} below {product.product_id} minimum {product.base_min_size}'
            )

        client_order_id = order_id or uuid.uuid4().hex
        body = {
            'client_order_id': client_order_id,
            'product_id': product.product_id,
            'side': side.upper(),
            'order_configuration': {'market_market_ioc': {'base_size': str(quantity)}},
        }
        response = self._post('/orders', body)
        return self._parse_fill(
            response, product, side, quantity, client_order_id, ref_price=ref_price
        )

    def _post(self, path: str, body: dict) -> dict:
        from urllib.parse import urlparse

        import requests

        full_url = f'{self.base_url}{path}'
        parsed = urlparse(full_url)
        response = requests.post(
            full_url,
            headers=self._headers('POST', parsed.path),
            data=json.dumps(body),
            timeout=15,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f'Coinbase order failed ({response.status_code}): {response.text[:400]}'
            )
        return response.json()

    def _parse_fill(
        self,
        response: dict,
        product: Product,
        side: str,
        quantity: Decimal,
        order_id: str,
        ref_price: Decimal | None = None,
    ) -> Fill:
        result = response.get('result', response)
        success = result.get('success', response.get('success', False))
        if not success:
            error = result.get('failure_reason') or response.get('error', 'unknown')
            raise RuntimeError(f'Coinbase rejected order: {error}')
        fill = result.get('fill', {}) if isinstance(result, dict) else {}
        price = Decimal(str(fill.get('price') or 0)) or (ref_price or ZERO)
        filled_qty = Decimal(str(result.get('size', quantity)))
        fee = Decimal(str(fill.get('commission', 0)))
        return Fill(
            fill_id=str(fill.get('fill_id') or uuid.uuid4().hex),
            product_id=product.product_id,
            side=side,
            quantity=filled_qty,
            price=price,
            fee=fee,
            notional=price * filled_qty,
            timestamp=fill.get('time'),
            order_id=order_id,
            status='filled',
        )
