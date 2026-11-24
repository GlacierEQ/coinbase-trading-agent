"""Tests for broker layer: paper execution, live fail-closed guard, JWT signing."""

from decimal import Decimal

import pytest

from aurum.broker import LiveBroker, PaperBroker
from aurum.config import Config, LiveConfig
from aurum.marketdata import Product
from aurum.portfolio import Portfolio

D = Decimal


def btc(**overrides):
    fields = {
        'product_id': 'BTC-USD',
        'base_currency': 'BTC',
        'quote_currency': 'USD',
        'quote_increment': D('0.01'),
        'base_increment': D('0.00000001'),
        'display_name': 'BTC/USD',
        'status': 'online',
        'status_message': None,
        'min_market_funds': D('10'),
        'max_market_funds': D('1000000'),
        'max_base_size': D('100'),
        'max_order_size': D('100'),
        'base_min_size': D('0.00001'),
        'quote_min_size': D('0.01'),
    }
    fields.update(overrides)
    return Product(**fields)


def live_config():
    # A syntactically valid but fake EC key; never used for a real request.
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    return LiveConfig(
        enabled=True,
        api_key_name='organizations/1/apiKeys/abc',
        api_key_secret=pem,
    )


class TestPaperBroker:
    def test_buy_fill_applies_slippage_and_fee(self):
        config = Config()
        portfolio = Portfolio(D('100000'))
        broker = PaperBroker(config, portfolio, require_approval=False)
        fill = broker.submit_order(btc(), 'buy', D('0.1'), ref_price=D('50000'))
        # slippage 5 bps -> 50000 * 1.0005 = 50025; fee 60 bps on 5002.5 -> 30.015
        assert fill.price == D('50025')
        assert fill.fee == D('30.015')
        assert portfolio.cash < D('100000')

    def test_sell_fill_uses_lower_slippage(self):
        config = Config()
        portfolio = Portfolio(D('100000'))
        broker = PaperBroker(config, portfolio, require_approval=False)
        broker.submit_order(btc(), 'buy', D('1'), ref_price=D('50000'))
        fill = broker.submit_order(btc(), 'sell', D('1'), ref_price=D('50000'))
        assert fill.price == D('49975')

    def test_missing_ref_price_rejected(self):
        broker = PaperBroker(Config(), Portfolio(D('1000')), require_approval=False)
        with pytest.raises(ValueError, match='reference price'):
            broker.submit_order(btc(), 'buy', D('1'))

    def test_below_minimum_rejected(self):
        broker = PaperBroker(Config(), Portfolio(D('100000')), require_approval=False)
        with pytest.raises(ValueError, match='minimum'):
            broker.submit_order(btc(), 'buy', D('0.000001'), ref_price=D('50000'))

    def test_invalid_side_rejected(self):
        broker = PaperBroker(Config(), Portfolio(D('1000')), require_approval=False)
        with pytest.raises(ValueError, match='side'):
            broker.submit_order(btc(), 'hold', D('1'), ref_price=D('100'))

    def test_order_id_is_used(self):
        broker = PaperBroker(Config(), Portfolio(D('100000')), require_approval=False)
        fill = broker.submit_order(btc(), 'buy', D('0.1'), ref_price=D('50000'), order_id='abc')
        assert fill.order_id == 'abc'


class TestLiveFailClosed:
    def test_default_config_refuses(self):
        with pytest.raises(RuntimeError, match='not enabled'):
            LiveBroker(Config())

    def test_partial_credentials_refuse(self):
        config = Config(live=LiveConfig(enabled=True, api_key_name='org/key', api_key_secret=''))
        with pytest.raises(RuntimeError, match='not configured'):
            LiveBroker(config)

    def test_enabled_without_secret_refuses(self):
        config = Config(live=LiveConfig(enabled=True))
        with pytest.raises(RuntimeError):
            LiveBroker(config)

    def test_fully_configured_constructs(self):
        config = Config(live=live_config())
        broker = LiveBroker(config)
        assert broker.name == 'live'

    def test_no_real_order_from_defaults(self):
        # A default Config must never be able to reach the live boundary.
        with pytest.raises(RuntimeError):
            LiveBroker(Config())


class TestJWT:
    def test_jwt_structure_and_signature(self):
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.asymmetric import utils as asym_utils

        key = ec.generate_private_key(ec.SECP256R1())
        pem = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()
        token = LiveBroker.build_jwt(
            'POST',
            'api.coinbase.com',
            '/api/v3/brokerage/orders',
            'organizations/1/apiKeys/abc',
            pem,
            ttl_seconds=110,
            now=1_700_000_000,
        )
        header_b64, payload_b64, sig_b64 = token.split('.')
        import base64
        import json

        def decode(segment: str) -> bytes:
            return base64.urlsafe_b64decode(segment + '=' * (-len(segment) % 4))

        header = json.loads(decode(header_b64))
        payload = json.loads(decode(payload_b64))
        assert header['alg'] == 'ES256'
        assert header['kid'] == 'organizations/1/apiKeys/abc'
        assert payload['iss'] == 'cdp'
        assert payload['sub'] == 'organizations/1/apiKeys/abc'
        assert payload['uri'] == 'POST api.coinbase.com/api/v3/brokerage/orders'
        assert payload['exp'] - payload['nbf'] == 110
        assert payload['nbf'] == 1_700_000_000

        # JOSE ES256 signatures are raw R||S (64 bytes for P-256), not DER.
        raw = decode(sig_b64)
        assert len(raw) == 64
        r = int.from_bytes(raw[:32], 'big')
        s = int.from_bytes(raw[32:], 'big')
        public = key.public_key()
        public.verify(
            asym_utils.encode_dss_signature(r, s),
            f'{header_b64}.{payload_b64}'.encode('ascii'),
            ec.ECDSA(hashes.SHA256()),
        )

    def test_wrong_key_fails_verification(self):
        from cryptography.hazmat.primitives.asymmetric import ec

        key1 = ec.generate_private_key(ec.SECP256R1())
        key2 = ec.generate_private_key(ec.SECP256R1())
        pem1 = key1.private_bytes(
            encoding=__import__(
                'cryptography.hazmat.primitives.serialization', fromlist=['Encoding']
            ).Encoding.PEM,
            format=__import__(
                'cryptography.hazmat.primitives.serialization', fromlist=['PrivateFormat']
            ).PrivateFormat.PKCS8,
            encryption_algorithm=__import__(
                'cryptography.hazmat.primitives.serialization', fromlist=['NoEncryption']
            ).NoEncryption(),
        ).decode()
        token = LiveBroker.build_jwt(
            'GET',
            'api.coinbase.com',
            '/accounts',
            'organizations/1/apiKeys/x',
            pem1,
            now=1_700_000_000,
        )
        import base64

        header_b64, payload_b64, sig_b64 = token.split('.')
        raw = base64.urlsafe_b64decode(sig_b64 + '=' * (-len(sig_b64) % 4))
        r = int.from_bytes(raw[:32], 'big')
        s = int.from_bytes(raw[32:], 'big')
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import utils as asym_utils

        with pytest.raises(InvalidSignature):
            key2.public_key().verify(
                asym_utils.encode_dss_signature(r, s),
                f'{header_b64}.{payload_b64}'.encode('ascii'),
                ec.ECDSA(hashes.SHA256()),
            )


class TestApprovalEnforcement:
    """The execution boundary refuses unsigned, mismatched, or stale orders."""

    @staticmethod
    def _decision(product, price=None):
        from aurum.risk import RiskManager
        from aurum.strategy import Side, Signal

        if price is None:
            price = D('50000')

        config = Config()
        portfolio = Portfolio(D('100000'))
        manager = RiskManager(config, portfolio)
        signal = Signal(Side.BUY, D('0.8'), 'test', 'test')
        decision = manager.evaluate(signal, product, price)
        return config, portfolio, manager, decision

    def test_approved_order_executes(self):
        config, portfolio, manager, decision = self._decision(btc())
        assert decision.allowed is True
        assert decision.approval is not None
        broker = PaperBroker(config, portfolio, signer=manager.signer)
        fill = broker.submit_order(
            btc(),
            'buy',
            decision.quantity,
            ref_price=D('50000'),
            approval=decision.approval,
        )
        assert fill.quantity > 0

    def test_missing_approval_refused(self):
        from aurum.approval import ApprovalError

        config, portfolio, manager, decision = self._decision(btc())
        broker = PaperBroker(config, portfolio, signer=manager.signer)
        with pytest.raises(ApprovalError):
            broker.submit_order(btc(), 'buy', decision.quantity, ref_price=D('50000'))

    def test_mismatched_quantity_refused(self):
        from aurum.approval import ApprovalError

        config, portfolio, manager, decision = self._decision(btc())
        broker = PaperBroker(config, portfolio, signer=manager.signer)
        with pytest.raises(ApprovalError):
            broker.submit_order(
                btc(),
                'buy',
                decision.quantity * 2,
                ref_price=D('50000'),
                approval=decision.approval,
            )

    def test_expired_approval_refused(self):
        from aurum.approval import ApprovalError, ApprovalSigner
        from aurum.risk import RiskManager
        from aurum.strategy import Side, Signal

        clock = {'t': 1000.0}
        config = Config()
        portfolio = Portfolio(D('100000'))
        manager = RiskManager(
            config,
            portfolio,
            clock=lambda: __import__('datetime').datetime.fromtimestamp(
                clock['t'], tz=__import__('datetime').timezone.utc
            ),
        )
        manager.signer = ApprovalSigner(valid_for_s=1.0, clock=lambda: clock['t'])
        decision = manager.evaluate(Signal(Side.BUY, D('0.8'), 't', 't'), btc(), D('50000'))
        clock['t'] = 5000.0
        broker = PaperBroker(config, portfolio, signer=manager.signer)
        with pytest.raises(ApprovalError, match='expired'):
            broker.submit_order(
                btc(),
                'buy',
                decision.quantity,
                ref_price=D('50000'),
                approval=decision.approval,
            )

    def test_no_signer_configured_refused(self):
        from aurum.approval import ApprovalError

        portfolio = Portfolio(D('100000'))
        broker = PaperBroker(Config(), portfolio)
        with pytest.raises(ApprovalError):
            broker.submit_order(btc(), 'buy', D('0.1'), ref_price=D('50000'))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
