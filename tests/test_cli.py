"""Tests for Aurum CLI entrypoint."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from aurum.cli import main


class TestAurumCLI(unittest.TestCase):
    def test_status_json_defaults_fail_closed_paper_mode(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        buf = StringIO()
        with redirect_stdout(buf):
            rc = main(['status', '--json'])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload['mode'], 'paper')
        self.assertFalse(payload['live_enabled'])
        self.assertFalse(payload['live_configured'])

    def test_analyze_candles_classifies_regime(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        candles = [
            {
                'start': str(1700000000 + i * 3600),
                'low': f'{100 + i * 2}.00',
                'high': f'{103 + i * 2}.00',
                'open': f'{100 + i * 2}.50',
                'close': f'{102 + i * 2}.00',
                'volume': '50.0',
            }
            for i in range(40)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'candles.json'
            p.write_text(json.dumps(candles), encoding='utf-8')
            buf = StringIO()
            with redirect_stdout(buf):
                rc = main(['analyze', '--candles-json', str(p), '--json'])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload['candle_count'], 40)
        self.assertEqual(payload['trend_regime'], 'trending_up')
        self.assertIsNotNone(payload['rsi_14'])

    @staticmethod
    def _write_candles(path: Path, n: int = 220) -> None:
        candles = [
            {
                'start': str(1700000000 + i * 3600),
                'low': f'{100 + i * 1.2 - 0.5:.2f}',
                'high': f'{100 + i * 1.2 + 0.5:.2f}',
                'open': f'{100 + i * 1.2:.2f}',
                'close': f'{101 + i * 1.2:.2f}',
                'volume': '50.0',
            }
            for i in range(n)
        ]
        path.write_text(json.dumps(candles), encoding='utf-8')

    def test_backtest_runs_offline(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'candles.json'
            self._write_candles(p)
            buf = StringIO()
            with redirect_stdout(buf):
                rc = main(['backtest', '--candles-json', str(p), '--json'])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload['product_id'], 'BTC-USD')
        self.assertIn('total_return_pct', payload)
        self.assertGreaterEqual(payload['fills'], 0)
        self.assertEqual(len(payload['dataset_sha256']), 64)

    def test_paper_session_writes_verified_journal(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'candles.json'
            journal = Path(tmp) / 'journal.jsonl'
            state = Path(tmp) / 'state'
            self._write_candles(p)
            buf = StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        'paper',
                        '--candles-json',
                        str(p),
                        '--ticks',
                        '6',
                        '--journal',
                        str(journal),
                        '--state-dir',
                        str(state),
                        '--json',
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload['journal_verified'])
            self.assertTrue(journal.exists())

    def test_live_requires_confirmation(self) -> None:
        from contextlib import redirect_stderr
        from io import StringIO

        buf = StringIO()
        with redirect_stderr(buf):
            rc = main(['live', '--product', 'BTC-USD'])
        self.assertEqual(rc, 2)
        self.assertIn('confirm-real-money', buf.getvalue())

    def test_live_fail_closed_without_credentials(self) -> None:
        from contextlib import redirect_stderr
        from io import StringIO

        buf = StringIO()
        with redirect_stderr(buf):
            rc = main(['live', '--product', 'BTC-USD', '--confirm-real-money'])
        self.assertEqual(rc, 3)
        self.assertIn('refused', buf.getvalue())
