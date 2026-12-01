"""Tests for kernel/cache/ist_product_table.py.

Target: src/spintropy/kernel/cache/ist_product_table.py

The record is written under a name of its own and renamed, so a reader sees a whole table or none.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

from _paths import ROOT
from spintropy import _paths, ist_product_table
from spintropy.kernel.cache import ist_product_table as ist_product_table_module

#: The smallest multiplicity that is computed and cached; two is hard-coded
_MULT = 3

#: The record's name for that multiplicity
_RECORD = f'ist_product_table_{_MULT}.npz'


@pytest.fixture
def isolated_cache(monkeypatch):
    """Repoint both halves of the cache into the repository's own scratch: the shipped read and the runtime write."""
    scratch_root = ROOT / 'tmp'
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(scratch_root)) as scratch:
        monkeypatch.setattr(ist_product_table_module, '__file__', os.path.join(scratch, 'ist_product_table.py'))
        monkeypatch.setenv(_paths.ENV_VAR, scratch)
        yield _paths.table_cache_dir(create=True)


class TestRecordIsWrittenAtomically:
    """A reader must never see a half-written record, and a failed write leaves nothing."""

    def test_the_record_holds_the_returned_tables_under_the_same_keys(self, isolated_cache):
        left, right = ist_product_table(_MULT)
        assert left.shape == right.shape == (9, 9, 9)
        with np.load(os.path.join(isolated_cache, _RECORD)) as record:
            assert sorted(record.files) == ['product_table_left', 'product_table_right']
            assert np.array_equal(record['product_table_left'], left)
            assert np.array_equal(record['product_table_right'], right)

    def test_the_save_never_targets_the_final_name(self, isolated_cache, monkeypatch):
        final_name = os.path.join(isolated_cache, _RECORD)
        real_savez = np.savez
        targets = []

        def recording_savez(target, **arrays):
            targets.append(target)
            real_savez(target, **arrays)

        monkeypatch.setattr(np, 'savez', recording_savez)
        ist_product_table(_MULT)
        assert len(targets) == 1
        assert targets[0] != final_name
        assert os.path.dirname(targets[0]) == isolated_cache
        assert os.listdir(isolated_cache) == [_RECORD]

    def test_a_save_that_fails_partway_leaves_no_file_behind(self, isolated_cache, monkeypatch):
        def failing_savez(target, **arrays):
            with open(target, 'wb') as partial:
                partial.write(b'PK-half-a-table')
            raise OSError('disk full')

        monkeypatch.setattr(np, 'savez', failing_savez)
        with pytest.warns(UserWarning, match='write-protected'):
            left, right = ist_product_table(_MULT)
        assert left.shape == right.shape == (9, 9, 9)
        assert os.listdir(isolated_cache) == []

    def test_a_reader_during_the_write_finds_no_record_and_after_it_the_same_file(self, isolated_cache, monkeypatch):
        final_name = os.path.join(isolated_cache, _RECORD)
        real_savez = np.savez
        seen_by_reader = []
        written_inode = []

        def watched_savez(target, **arrays):
            with open(target, 'wb') as partial:
                partial.write(b'PK-half-a-table')
            seen_by_reader.append(os.path.isfile(final_name))
            real_savez(target, **arrays)
            seen_by_reader.append(os.path.isfile(final_name))
            written_inode.append(os.stat(target).st_ino)

        monkeypatch.setattr(np, 'savez', watched_savez)
        left, _ = ist_product_table(_MULT)
        assert seen_by_reader == [False, False]

        # A rename keeps the inode, where a copy onto the final name would be the half-written window again
        assert os.stat(final_name).st_ino == written_inode[0]
        with np.load(final_name) as record:
            assert np.array_equal(record['product_table_left'], left)

    def test_a_failed_write_leaves_the_record_another_process_finished(self, isolated_cache, monkeypatch):
        final_name = os.path.join(isolated_cache, _RECORD)
        other_process_bytes = b'the record the other process finished'

        def failing_savez(target, **arrays):
            with open(final_name, 'wb') as finished:
                finished.write(other_process_bytes)
            with open(target, 'wb') as partial:
                partial.write(b'PK-half-a-table')
            raise OSError('disk full')

        monkeypatch.setattr(np, 'savez', failing_savez)
        with pytest.warns(UserWarning, match='write-protected'):
            ist_product_table(_MULT)
        assert os.listdir(isolated_cache) == [_RECORD]
        with open(final_name, 'rb') as record:
            assert record.read() == other_process_bytes

    def test_the_second_call_reads_what_the_first_wrote(self, isolated_cache):
        first_left, first_right = ist_product_table(_MULT)
        second_left, second_right = ist_product_table(_MULT)
        assert np.array_equal(first_left, second_left)
        assert np.array_equal(first_right, second_right)
