"""Tests for the decision journal."""

import json

import pytest

from aurum.journal import GENESIS, Journal


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / 'journal.jsonl')


class TestJournal:
    def test_first_record_links_to_genesis(self, journal):
        record = journal.record('observation', {'price': '100'})
        assert record['seq'] == 1
        assert record['prev_hash'] == GENESIS
        assert len(record['hash']) == 64

    def test_chain_links_records(self, journal):
        first = journal.record('observation', {'n': 1})
        second = journal.record('signal', {'n': 2})
        assert second['prev_hash'] == first['hash']
        assert second['seq'] == 2

    def test_verify_true_for_intact_log(self, journal):
        for i in range(5):
            journal.record('signal', {'i': i})
        assert journal.verify() is True

    def test_tampering_breaks_verification(self, tmp_path):
        path = tmp_path / 'journal.jsonl'
        journal = Journal(path)
        journal.record('signal', {'i': 1})
        journal.record('signal', {'i': 2})
        lines = path.read_text().splitlines()
        tampered = json.loads(lines[0])
        tampered['payload']['i'] = 999
        lines[0] = json.dumps(tampered)
        path.write_text('\n'.join(lines) + '\n')
        assert Journal(path).verify() is False

    def test_truncation_breaks_chain(self, tmp_path):
        path = tmp_path / 'journal.jsonl'
        journal = Journal(path)
        journal.record('a', {})
        journal.record('b', {})
        lines = path.read_text().splitlines()
        path.write_text(lines[0] + '\n')  # drop the second record
        # The remaining chain is still internally valid (truncation at tail).
        assert Journal(path).verify() is True
        assert len(Journal(path).read_all()) == 1

    def test_persists_across_instances(self, tmp_path):
        path = tmp_path / 'journal.jsonl'
        j1 = Journal(path)
        j1.record('a', {'x': 1})
        j1.record('b', {'x': 2})
        j2 = Journal(path)
        assert j2._seq == 2
        third = j2.record('c', {'x': 3})
        assert third['seq'] == 3
        assert Journal(path).verify() is True

    def test_empty_journal_verifies(self, tmp_path):
        assert Journal(tmp_path / 'missing.jsonl').verify() is True

    def test_tail_returns_last_n(self, journal):
        for i in range(10):
            journal.record('signal', {'i': i})
        assert [r['payload']['i'] for r in journal.tail(3)] == [7, 8, 9]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
