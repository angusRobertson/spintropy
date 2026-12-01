"""Tests for kernel/cache/st_product_table.py: how its cache record is written.

The record is written under a name of its own and renamed onto the final
name, so a concurrent reader never sees a half-written table, and a failed
write leaves no file behind. The cache is exercised in an isolated directory
under the repo's own `tmp/`.

Coverage: SCOPE31-PARTIAL -- pins the cache record's keys, arrays and atomic
write only.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

from _paths import ROOT
from spintropy import _paths
from spintropy import st_product_table
from spintropy.kernel.cache import st_product_table as st_product_table_module


@pytest.fixture
def isolated_cache(monkeypatch):
    """Repoint both halves of the cache into the repo's own tmp/.

    The yielded directory is the one records are WRITTEN to.
    """
    scratch_root = ROOT / 'tmp'
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(scratch_root)) as scratch:
        monkeypatch.setattr(st_product_table_module, '__file__', os.path.join(scratch, 'st_product_table.py'))
        monkeypatch.setenv(_paths.ENV_VAR, scratch)
        yield _paths.table_cache_dir(create=True)


def test_the_record_holds_the_returned_tables_under_the_same_keys(isolated_cache):
    pt_left, pt_right = st_product_table(2)
    with np.load(os.path.join(isolated_cache, 'st_product_table_2.npz')) as record:
        assert sorted(record.files) == ['pt_left', 'pt_right']
        assert np.array_equal(record['pt_left'], pt_left)
        assert np.array_equal(record['pt_right'], pt_right)


def test_the_save_never_targets_the_final_name(isolated_cache, monkeypatch):
    final_name = os.path.join(isolated_cache, 'st_product_table_2.npz')
    real_savez = np.savez
    targets = []

    def recording_savez(target, **arrays):
        targets.append(target)
        real_savez(target, **arrays)

    monkeypatch.setattr(np, 'savez', recording_savez)
    st_product_table(2)
    assert len(targets) == 1
    assert targets[0] != final_name
    assert os.path.dirname(targets[0]) == isolated_cache
    assert os.path.isfile(final_name)


def test_a_save_that_fails_partway_leaves_no_file_behind(isolated_cache, monkeypatch):
    def failing_savez(target, **arrays):
        with open(target, 'wb') as partial:
            partial.write(b'PK-half-a-table')
        raise OSError('disk full')

    monkeypatch.setattr(np, 'savez', failing_savez)
    with pytest.warns(UserWarning, match='write-protected'):
        pt_left, pt_right = st_product_table(2)
    assert pt_left.shape == (4, 4, 4)
    assert pt_right.shape == (4, 4, 4)
    assert os.listdir(isolated_cache) == []
