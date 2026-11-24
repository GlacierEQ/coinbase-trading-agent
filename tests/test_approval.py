"""Tests for signed, expiring order approvals."""

from decimal import Decimal

import pytest

from aurum.approval import (
    ApprovalError,
    ApprovalSigner,
    intent_from_order,
)

D = Decimal


def intent():
    return intent_from_order('BTC-USD', 'buy', D('0.1'))


class TestSigning:
    def test_sign_and_verify(self):
        signer = ApprovalSigner(valid_for_s=60)
        approval = signer.sign(intent(), checks=['cash', 'cap'], now=1_700_000_000)
        assert approval.approved is True
        assert approval.checks == ('cash', 'cap')
        assert signer.problem(intent(), approval, now=1_700_000_030) == ''

    def test_missing_approval(self):
        signer = ApprovalSigner()
        assert signer.problem(intent(), None) == 'no approval from the risk gate'

    def test_expired_approval(self):
        signer = ApprovalSigner(valid_for_s=60)
        approval = signer.sign(intent(), now=1_700_000_000)
        problem = signer.problem(intent(), approval, now=1_700_000_120)
        assert 'expired' in problem

    def test_tampered_intent_rejected(self):
        signer = ApprovalSigner(valid_for_s=60)
        approval = signer.sign(intent(), now=1_700_000_000)
        changed = intent_from_order('BTC-USD', 'buy', D('0.5'))
        assert 'does not match' in signer.problem(changed, approval, now=1_700_000_010)

    def test_other_process_secret_rejected(self):
        s1 = ApprovalSigner(valid_for_s=60)
        s2 = ApprovalSigner(valid_for_s=60)
        approval = s1.sign(intent(), now=1_700_000_000)
        assert 'another process' in s2.problem(intent(), approval, now=1_700_000_010)

    def test_verify_or_raise(self):
        signer = ApprovalSigner()
        with pytest.raises(ApprovalError):
            signer.verify_or_raise(intent(), None)

    def test_serialization_round_trip(self):
        from aurum.approval import Approval

        signer = ApprovalSigner()
        approval = signer.sign(intent(), checks=['x'], now=1_700_000_000)
        restored = Approval.from_dict(approval.to_dict())
        assert signer.problem(intent(), restored, now=1_700_000_010) == ''


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
