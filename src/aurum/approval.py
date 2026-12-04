"""Signed, expiring order approvals.

Adapted in spirit from the risk-gate pattern in open-source agents (e.g. BijectiveLabs/bitra):
the risk gate signs the intent it approved, and the execution path refuses any order whose
approval is missing, mismatched, or expired. This stops stale, replayed, or mis-wired orders.

The signature is an HMAC-SHA256 over the binding fields with a per-process secret, so an
approval cannot be hand-written, carried across runs, or forged by anything outside the
process. It guards against wiring faults, not against code running inside this process with
intent to forge.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

BOUND_FIELDS = (
    'product_id',
    'side',
    'quantity',
)

KEY = 'risk_gate_approval'


class ApprovalError(RuntimeError):
    """Raised when an order intent carries no valid risk approval."""


@dataclass(frozen=True)
class Approval:
    """A signed, single-use approval for one specific order intent."""

    approved: bool
    checks: tuple[str, ...]
    approved_at: float
    expires_at: float
    signature: str
    nonce: str = ''

    def to_dict(self) -> dict:
        return {
            'approved': self.approved,
            'checks': list(self.checks),
            'approved_at': self.approved_at,
            'expires_at': self.expires_at,
            'signature': self.signature,
            'nonce': self.nonce,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Approval:
        return cls(
            approved=bool(data['approved']),
            checks=tuple(data.get('checks', ())),
            approved_at=float(data['approved_at']),
            expires_at=float(data['expires_at']),
            signature=str(data['signature']),
            nonce=str(data.get('nonce', '')),
        )


def _canonical(intent: Mapping[str, Any]) -> str:
    bound = {name: None if intent.get(name) is None else str(intent[name]) for name in BOUND_FIELDS}
    return json.dumps(bound, sort_keys=True, separators=(',', ':'))


class ApprovalSigner:
    """Signs intents and verifies them against a process-local secret."""

    def __init__(
        self,
        *,
        valid_for_s: float = 60.0,
        secret: bytes | None = None,
        clock=None,
    ):
        self.valid_for_s = float(valid_for_s)
        self._secret = secret or secrets.token_bytes(32)
        self._clock = clock or time.time
        self._consumed_nonces: set[str] = set()

    def _signature(
        self,
        intent: Mapping[str, Any],
        approved_at: float,
        expires_at: float,
        nonce: str,
    ) -> str:
        message = json.dumps(
            {
                'intent': json.loads(_canonical(intent)),
                'approved_at': approved_at,
                'expires_at': expires_at,
                'nonce': nonce,
            },
            sort_keys=True,
            separators=(',', ':'),
        ).encode('utf-8')
        return hmac.new(self._secret, message, hashlib.sha256).hexdigest()

    def sign(
        self,
        intent: Mapping[str, Any],
        checks: Sequence[str] = (),
        now: float | None = None,
    ) -> Approval:
        """Create a signed single-use approval for ``intent``."""
        now = self._clock() if now is None else float(now)
        expires_at = now + self.valid_for_s
        nonce = secrets.token_hex(16)
        return Approval(
            approved=True,
            checks=tuple(checks),
            approved_at=now,
            expires_at=expires_at,
            signature=self._signature(intent, now, expires_at, nonce),
            nonce=nonce,
        )

    def problem(
        self,
        intent: Mapping[str, Any],
        approval: Approval | None,
        now: float | None = None,
    ) -> str:
        """Return '' when the approval is valid for this intent, else why it is not."""
        if approval is None:
            return 'no approval from the risk gate'
        if not approval.approved:
            return 'the risk gate did not approve this intent'
        if not approval.nonce:
            return 'approval missing nonce'
        if approval.nonce in self._consumed_nonces:
            return 'approval nonce already consumed (replay detected)'
        now = self._clock() if now is None else float(now)
        expected = self._signature(
            intent, approval.approved_at, approval.expires_at, approval.nonce
        )
        if not hmac.compare_digest(expected, approval.signature):
            return 'the approval does not match this intent or was made by another process'
        if now > approval.expires_at:
            return f'the approval expired {now - approval.expires_at:.0f}s ago'
        return ''

    def verify_or_raise(
        self,
        intent: Mapping[str, Any],
        approval: Approval | None,
        now: float | None = None,
        *,
        consume: bool = True,
    ) -> None:
        problem = self.problem(intent, approval, now=now)
        if problem:
            raise ApprovalError(problem)
        if consume and approval is not None and approval.nonce:
            self._consumed_nonces.add(approval.nonce)


def intent_from_order(
    product_id: str,
    side: str,
    quantity,
) -> dict:
    """Build the canonical intent mapping that gets signed."""
    return {
        'product_id': product_id,
        'side': side,
        'quantity': str(quantity),
    }
