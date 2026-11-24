"""Append-only decision journal with a SHA-256 hash chain.

Every observation, signal, risk decision, order, and result is written here. The chain makes
silent tampering evident: each record commits to the previous record's hash.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

GENESIS = '0' * 64


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), default=str)


class Journal:
    """Tamper-evident JSONL decision log."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = GENESIS
        self._seq = 0
        if self.path.exists():
            records = self.read_all()
            if records:
                self._seq = records[-1]['seq']
                self._last_hash = records[-1]['hash']

    def record(self, kind: str, payload: dict | None = None) -> dict:
        """Append one record and return it."""
        self._seq += 1
        body = {
            'seq': self._seq,
            'kind': kind,
            'payload': payload or {},
            'ts': datetime.now(UTC).isoformat(),
            'prev_hash': self._last_hash,
        }
        digest = hashlib.sha256(_canonical(body).encode('utf-8')).hexdigest()
        record = {**body, 'hash': digest}
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, default=str) + '\n')
        self._last_hash = digest
        return record

    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        records = []
        with self.path.open('r', encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def verify(self) -> bool:
        """Recompute the chain; False means the log was altered or truncated mid-chain."""
        expected_prev = GENESIS
        for record in self.read_all():
            if record.get('prev_hash') != expected_prev:
                return False
            body = {k: v for k, v in record.items() if k != 'hash'}
            digest = hashlib.sha256(_canonical(body).encode('utf-8')).hexdigest()
            if digest != record.get('hash'):
                return False
            expected_prev = digest
        return True

    def tail(self, n: int = 10) -> list[dict]:
        return self.read_all()[-n:]
