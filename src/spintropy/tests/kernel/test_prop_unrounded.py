"""
Tests numerical termination of unrounded Taylor propagation. Syntax:

    test_prop_unrounded()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The checks cover sparse and dense generators, disabled clean-up, zero
chopping tolerance, nonnormal and nilpotent generators, and cached
propagation.

Translated from test_prop_unrounded.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import importlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import create, propagator
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_prop_unrounded(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """explicitly stored sparse zeros must not keep an exhausted Taylor series running."""

    # Locate a scratch root for the cache store and create an isolated directory
    # DIV: 9dcd4a300af33e6491450b
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('prop_unrounded')
    scratch = tempfile.mkdtemp(dir=scratch_root)
    try:
        # Create a quiet system with the default Taylor-branch boundary
        sys: dict[str, Any] = {}
        sys['magnet'] = 1
        sys['isotopes'] = ['1H']
        sys['output'] = 'hush'
        sys['enable'] = []
        sys['disable'] = ['hygiene']
        sys['parallel'] = ['processes', 1]
        sys['parprops'] = []
        sys['scratch'] = scratch
        inter: dict[str, Any] = {}
        inter['zeeman'] = {'scalar': [0]}
        spin_system = create(sys, inter)
        spin_system['tols']['small_matrix'] = 200
        dt = 0.13
        bands = np.vstack([-0.31 * np.ones(200), np.arange(1, 201) / 200, 0.73 * np.ones(200)])
        L = sps.spdiags(bands, [-1, 0, 1], 200, 200, format='csc')
        L = L - 0.2j * sps.eye(200, format='csc')
        reference = sla.expm((-1j * L * dt).toarray())

        # Test both ways of disabling term chopping with sparse and dense input
        for policy in (1, 2):
            spin_system['sys']['disable'] = ['hygiene']
            spin_system['tols']['prop_chop'] = 1e-10
            if policy == 1:
                spin_system['sys']['disable'] = ['hygiene', 'clean-up']
            else:
                spin_system['tols']['prop_chop'] = 0
            for representation in (1, 2):
                generator = L
                if representation == 2:
                    generator = generator.toarray()
                P = propagator(spin_system, generator, dt)
                test_close(
                    'unrounded exponential',
                    P,
                    reference,
                    1e-12,
                    1e-12,
                    'nonnormal dissipative propagation must terminate and agree with expm',
                )

        # Check zero, negative, and imaginary timesteps without chopping
        spin_system['tols']['prop_chop'] = 0
        for step in (0, -0.13, 0.13j, 3.1):
            P = propagator(spin_system, L, step)
            test_close(
                'complex or signed timestep',
                P,
                sla.expm((-1j * L * step).toarray()),
                1e-12,
                1e-12,
                'termination must preserve the documented finite complex timestep contract',
            )

        # Retain the chopped normal path and a finitely terminating nilpotent control
        spin_system['tols']['prop_chop'] = 1e-10
        P = propagator(spin_system, L, dt)
        test_close(
            'chopped nonnormal exponential',
            P,
            reference,
            1e-8,
            1e-8,
            'the normal chopped series must retain its configured accuracy',
        )
        spin_system['sys']['disable'] = ['hygiene', 'clean-up']
        L = sps.spdiags(np.arange(1, 201) / 200, 1, 200, 200, format='csc')
        P = propagator(spin_system, L, dt)
        test_close(
            'nilpotent exponential',
            P,
            sla.expm((-1j * L * dt).toarray()),
            1e-12,
            1e-12,
            'a finite nonnormal Taylor series must retain its exact stopping behaviour',
        )

        # Make the miss write its record, however fast this machine computes it
        # DIV: e1096c82e24d85f17a2458
        monkeypatch.setattr(importlib.import_module('spintropy.kernel.propagator'), 'time', _TickingClock())

        # Exercise a fresh shared-cache miss followed by a repeated hit
        spin_system['sys']['enable'] = ['prop_cache']
        bands = np.vstack([-0.31 * np.ones(200), np.arange(1, 201) / 200, 0.73 * np.ones(200)])
        L = sps.spdiags(bands, [-1, 0, 1], 200, 200, format='csc')
        L = L - 0.2j * sps.eye(200, format='csc')
        P = propagator(spin_system, L, dt)
        Q = propagator(spin_system, L, dt)
        test_close(
            'unrounded cached miss',
            P,
            reference,
            1e-12,
            1e-12,
            'a cached unrounded miss must terminate before its result can be inserted',
        )
        test_close(
            'unrounded cached hit',
            Q,
            P,
            0,
            0,
            'a repeated cache hit must reproduce the terminating miss',
        )

    finally:
        # Remove the scratch directory and every cache record in it
        if os.path.isdir(scratch):
            shutil.rmtree(scratch)


class _TickingClock:
    """Stands in for the time module: each reading is a second after the last."""

    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        self.now += 1.0
        return self.now
