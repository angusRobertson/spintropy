"""
Tests propagator cache separation by numerical policy. Syntax:

    test_prop_cache()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The checks cover clean-up, storage and backend partitioning of the cache
key, repeated hits, and client and worker agreement on a cache record.

Translated from test_prop_cache.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import concurrent.futures
import copy
import glob
import importlib
import multiprocessing
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import create, propagator
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_prop_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """cache hits must match fresh computation under the requested numerical policy."""

    # Locate a scratch root for the cache store and create an isolated directory
    # DIV: 2fd7873078293ac40645b6
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('prop_cache')
    scratch = tempfile.mkdtemp(dir=scratch_root)
    try:
        # Create a real shared store through Spinach
        sys: dict[str, Any] = {}
        sys['magnet'] = 1
        sys['isotopes'] = ['1H']
        sys['output'] = 'hush'
        sys['enable'] = ['prop_cache']
        sys['disable'] = ['hygiene']
        sys['parallel'] = ['processes', 1]
        sys['parprops'] = []
        sys['scratch'] = scratch
        inter: dict[str, Any] = {}
        inter['zeeman'] = {'scalar': [0]}
        spin_system = create(sys, inter)
        spin_system['tols']['small_matrix'] = 2
        spin_system['tols']['prop_chop'] = 1e-3
        spin_system['tols']['dense_matrix'] = 0.5
        dt = 0.13
        L = sps.spdiags(np.arange(1, 21) / 20, 1, 20, 20, format='csc')

        # Make every miss write its record, however fast this machine computes it
        # DIV: 0591577f318fefe12e1156
        monkeypatch.setattr(importlib.import_module('spintropy.kernel.propagator'), 'time', _TickingClock())

        # Warm cleanup policies in both orders on finite nonnormal dynamics
        for ordering in (1, 2):
            _store_remove(scratch)
            for stage in (1, 2):
                if ordering == stage:
                    spin_system['sys']['disable'] = ['hygiene']
                else:
                    spin_system['sys']['disable'] = ['hygiene', 'clean-up']
                ref_system = copy.deepcopy(spin_system)
                ref_system['sys']['enable'] = []
                P = propagator(spin_system, L, dt)
                R = propagator(ref_system, L, dt)
                test_close(
                    'cleanup policy hit',
                    P,
                    R,
                    0,
                    0,
                    'changing cleanup must not retrieve the other policy result',
                )
                Q = propagator(spin_system, L, dt)
                test_close(
                    'repeat policy hit',
                    Q,
                    P,
                    0,
                    0,
                    'a repeated request must retain its own result',
                )
            test_true(
                'separate cleanup records',
                len(_store_keys(scratch)) == 2,
                'both cleanup policies require their own store record',
            )

        # Exercise storage policy changes in both orders with the same generator
        spin_system['sys']['disable'] = ['hygiene']
        spin_system['tols']['prop_chop'] = 1e-10
        for policy in (1, 2):
            for ordering in (1, 2):
                _store_remove(scratch)
                for stage in (1, 2):
                    spin_system['tols']['small_matrix'] = 2
                    spin_system['tols']['dense_matrix'] = 0.5
                    if policy == 1:
                        generator = L
                        spin_system['tols']['dense_matrix'] = float(ordering == stage)
                    else:
                        generator = L.toarray()
                        if ordering == stage:
                            spin_system['tols']['small_matrix'] = 20
                    ref_system = copy.deepcopy(spin_system)
                    ref_system['sys']['enable'] = []
                    P = propagator(spin_system, generator, dt)
                    R = propagator(ref_system, generator, dt)
                    test_close(
                        'storage policy values',
                        P,
                        R,
                        0,
                        0,
                        'storage settings must preserve the requested fresh result',
                    )
                    test_true(
                        'storage policy representation',
                        sps.issparse(P) == sps.issparse(R),
                        'cache hits must honour sparse/full storage policy',
                    )
                test_true(
                    'separate storage records',
                    len(_store_keys(scratch)) == 2,
                    'each effective storage policy must have a separate record',
                )

        # Partition backend policy using a case that requires no GPU operations
        _store_remove(scratch)
        spin_system['tols']['small_matrix'] = 2
        spin_system['sys']['enable'] = ['prop_cache']
        P = propagator(spin_system, L, dt)
        spin_system['sys']['enable'] = ['prop_cache', 'gpu']
        Q = propagator(spin_system, L, dt)
        test_close(
            'small backend-policy parity',
            Q,
            P,
            0,
            0,
            'small unscaled generators use the CPU Taylor path under both flags',
        )
        test_true(
            'separate backend records',
            len(_store_keys(scratch)) == 2,
            'CPU and GPU policy must not share a cache identity',
        )

        # Retrieve the same policy through a pool worker
        # DIV: 98caf4ca13dadbe16d28f6
        with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
            future = pool.submit(propagator, spin_system, L, dt)
            R = future.result()
        test_close(
            'worker policy hit',
            R,
            Q,
            0,
            0,
            'workers must retrieve the same policy record as the client',
        )

    finally:
        # Remove the scratch directory and every cache record in it
        if os.path.isdir(scratch):
            shutil.rmtree(scratch)


def _store_keys(scratch: str) -> list[str]:
    """Lists the cache records in the store directory."""

    # Check consistency
    _grumble(scratch)

    # A propagator record is one file of the store directory
    return glob.glob(os.path.join(scratch, 'spinach_prop_*.pkl'))


def _store_remove(scratch: str) -> None:
    """Removes every cache record from the store directory."""

    # Check consistency
    _grumble(scratch)

    # Delete the records and nothing else that create() put there
    for record in _store_keys(scratch):
        os.remove(record)


class _TickingClock:
    """Stands in for the time module: each reading is a second after the last."""

    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        self.now += 1.0
        return self.now


def _grumble(scratch: Any) -> None:
    """Consistency enforcement."""

    if not isinstance(scratch, str):
        raise ValueError('scratch must be a character string.')
    if not os.path.isdir(scratch):
        raise ValueError('scratch must be an existing directory.')
