"""
Tests cache management in a temporary scratch directory. Syntax:

    test_cache_temp_scratch()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks cacheman() and wipe_cache() against a temporary scratch
directory, loads shipped small cache tables, exercises the on-demand
SLE operator cache, and smoke-tests the read-only sniff() integrity pass.

Translated from test_cache_temp_scratch.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import inspect
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spintropy import bos_product_table, cacheman, ist_product_table, sle_operators, sniff, st_product_table, wipe_cache
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_cache_temp_scratch(tmp_path_factory: pytest.TempPathFactory, capsys: pytest.CaptureFixture[str]) -> None:
    """cacheman() and wipe_cache() must only affect Spinach cache records in the configured scratch directory."""

    # Locate a scratch root - this project keeps every throwaway file under
    # tmp/ at the repository root, and pytest's own temporary directory is
    # the fallback for an installed copy that has no repository around it
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('cache_temp_scratch')

    # Create an isolated scratch directory and arrange cleanup
    scratch = tempfile.mkdtemp(dir=scratch_root)
    try:
        # Build a minimal Spinach object pointing at the temporary scratch directory
        spin_system: dict = {'sys': {}, 'tols': {}}
        spin_system['sys']['output'] = 'hush'
        spin_system['sys']['scratch'] = scratch
        spin_system['sys']['enable'] = []
        spin_system['sys']['disable'] = []
        spin_system['tols']['cache_mem'] = 365

        # Create Spinach and non-Spinach scratch files
        payload = 1
        spinach_file = os.path.join(scratch, 'spinach_fresh.npz')
        ordinary_file = os.path.join(scratch, 'ordinary_file.npz')
        np.savez(spinach_file, payload=payload)
        np.savez(ordinary_file, payload=payload)

        # Check that a fresh Spinach cache file is kept by a long retention horizon
        cacheman(spin_system)
        test_true(
            'cacheman keeps fresh cache file',
            os.path.isfile(spinach_file),
            'fresh Spinach cache files must survive a long cache_mem horizon',
        )
        test_true(
            'cacheman ignores ordinary file',
            os.path.isfile(ordinary_file),
            'files not matching the spinach_* cache pattern must be ignored',
        )

        # Check that wipe_cache() deletes Spinach cache files but not unrelated files
        wipe_cache(spin_system)
        test_true(
            'wipe_cache removes Spinach file',
            not os.path.isfile(spinach_file),
            'wipe_cache() must remove matching Spinach cache files in scratch',
        )
        test_true(
            'wipe_cache keeps ordinary file',
            os.path.isfile(ordinary_file),
            'wipe_cache() must not remove unrelated scratch files',
        )

        # Check that cacheman() removes matching cache directories under a zero horizon
        spinach_dir = os.path.join(scratch, 'spinach_old_dir')
        os.mkdir(spinach_dir)
        np.savez(os.path.join(spinach_dir, 'payload.npz'), payload=payload)
        spin_system['tols']['cache_mem'] = 0
        cacheman(spin_system)
        test_true(
            'cacheman removes Spinach directory',
            not os.path.isdir(spinach_dir),
            'cacheman() must remove matching out-of-date Spinach cache directories',
        )

        # Locate the shipped kernel cache directory
        cache_root = os.path.dirname(inspect.getfile(cacheman))

        # Verify that small shipped cache records exist before loading them
        test_true(
            'st_product_table shipped cache',
            os.path.isfile(os.path.join(cache_root, 'st_product_table_2.npz')),
            'the shipped two-level ST product table cache should be available',
        )
        test_true(
            'bos_product_table shipped cache',
            os.path.isfile(os.path.join(cache_root, 'bos_product_table_2.npz')),
            'the shipped two-level bosonic product table cache should be available',
        )

        # Load small cache-table records and check their dimensions
        st_left, st_right = st_product_table(2)
        test_true(
            'st_product_table shape',
            st_left.shape == (4, 4, 4) and st_right.shape == (4, 4, 4),
            'two-level single-transition product tables must have 4x4x4 dimensions',
        )
        ist_left, ist_right = ist_product_table(2)
        test_true(
            'ist_product_table shape',
            ist_left.shape == (4, 4, 4) and ist_right.shape == (4, 4, 4),
            'spin-half IST product tables must have 4x4x4 dimensions',
        )
        bos_left, bos_right = bos_product_table(2)
        test_true(
            'bos_product_table shape',
            bos_left.shape == (4, 4, 4) and bos_right.shape == (4, 4, 4),
            'two-level bosonic product tables must have 4x4x4 dimensions',
        )

        # Generate SLE operators on demand
        # DIV: 3f0a71c6d94b2e8517ad60
        # DIV: 9c41ab7e0d6f238b5aec14
        Lx, Ly, Lz, D, space_basis = sle_operators(1, [2])
        test_true(
            'sle_operators dimensions',
            Lx.shape == (10, 10)
            and Ly.shape == (10, 10)
            and Lz.shape == (10, 10)
            and len(D) == 2
            and D[0] is None
            and len(D[1]) == 5
            and all(len(row) == 5 for row in D[1])
            and space_basis.shape == (10, 3),
            'rank-one SLE operators must match the ten-function Wigner basis',
        )

        # Smoke-test the read-only integrity sniffer without requiring a pristine tree
        capsys.readouterr()
        sniff('none')
        sniff_text = capsys.readouterr().out
        test_true(
            'sniff read-only smoke',
            len(sniff_text) > 0,
            "sniff('none') should complete and print either an all-clear or fishy-file report",
        )

    finally:
        # Remove the temporary directory if it still exists
        if os.path.isdir(scratch):
            shutil.rmtree(scratch)
