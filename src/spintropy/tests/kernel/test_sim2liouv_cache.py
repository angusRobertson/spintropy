"""
Tests cache identity across Hilbert-to-Liouville conversion. Syntax:

    test_sim2liouv_cache()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks both cache insertion orders, complex operators,
soft-pulse acquisition, and no-op paths.

Translated from test_sim2liouv_cache.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, liquid, md5_hash, operator, sim2liouv, sp_acquire, state
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_sim2liouv_cache(tmp_path_factory: pytest.TempPathFactory) -> None:
    """converted operators and Hamiltonians must use the converted basis cache identity."""

    # Locate a scratch root for the cache store and create an isolated directory
    # DIV: 408d0639dcb2c75e6b1150
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('sim2liouv_cache')
    scratch = tempfile.mkdtemp(dir=scratch_root)
    try:
        # Build small systems with a real one-worker cache store
        sys: dict[str, Any] = {}
        sys['magnet'] = 1
        sys['isotopes'] = ['1H']
        sys['output'] = 'hush'
        sys['disable'] = ['hygiene']
        sys['parallel'] = ['processes', 1]
        sys['parprops'] = []
        sys['scratch'] = scratch
        inter: dict[str, Any] = {}
        inter['zeeman'] = {'scalar': [1]}
        bas: dict[str, Any] = {}
        bas['formalism'] = 'zeeman-hilb'
        bas['approximation'] = 'none'
        flags = [['op_cache'], ['ham_cache'], ['op_cache', 'ham_cache']]
        nuclei = ['1H', '13C']
        for flag_idx in range(1, len(flags) + 1):
            sys['enable'] = flags[flag_idx - 1]
            for ordering in (1, 2):
                # Separate the fixtures without altering physical cache keys
                sys['isotopes'] = [nuclei[ordering - 1]]
                inter['zeeman']['scalar'] = [flag_idx]
                spin_h = assume(basis(create(sys, inter), bas), 'nmr')
                ref_h = copy.deepcopy(spin_h)
                ref_h['sys']['enable'] = []
                H = hamiltonian(ref_h)[0]
                spin_l, _, K, _, _ = sim2liouv(spin_h, {}, H, np.array([]), np.array([]))
                ref_l = copy.deepcopy(spin_l)
                ref_l['sys']['enable'] = []
                test_close(
                    'canonical converted hash',
                    spin_l['bas']['basis_hash'] == md5_hash(spin_l['bas']['basis']),
                    True,
                    0,
                    0,
                    'the converted basis must have its canonical identity',
                )

                # Warm both representations in the requested order
                # DIV: b43e24d74c9e9944f27fee
                if ordering == 1:
                    operator(spin_h, 'L+', 0)
                    hamiltonian(spin_h)
                    op_obs = operator(spin_l, 'L+', 0)
                    h_obs = hamiltonian(spin_l)[0]
                    op_ref = operator(ref_l, 'L+', 0)
                    h_ref = K
                else:
                    operator(spin_l, 'L+', 0)
                    hamiltonian(spin_l)
                    op_obs = operator(spin_h, 'L+', 0)
                    h_obs = hamiltonian(spin_h)[0]
                    op_ref = operator(ref_h, 'L+', 0)
                    h_ref = H
                test_close(
                    'cached raising operator',
                    op_obs,
                    op_ref,
                    1e-12,
                    1e-12,
                    'a non-Hermitian operator must not collide across representations',
                )
                test_close(
                    'cached drift',
                    h_obs,
                    h_ref,
                    1e-12,
                    1e-12,
                    'Hamiltonians must retain their requested representation',
                )

        # Keep existing cache metadata correct while caching is temporarily disabled
        spin_h = copy.deepcopy(spin_h)
        spin_h['sys']['enable'] = []
        spin_l, _, _, _, _ = sim2liouv(spin_h, {}, np.array([]), np.array([]), np.array([]))
        test_close(
            'disabled cache hash',
            spin_l['bas']['basis_hash'] == md5_hash(spin_l['bas']['basis']),
            True,
            0,
            0,
            'existing metadata must remain valid if caching is enabled again',
        )

        # Preserve objects that never requested a cache
        sys['enable'] = []
        spin_h = basis(create(sys, inter), bas)
        spin_l, _, _, _, _ = sim2liouv(spin_h, {}, np.array([]), np.array([]), np.array([]))
        test_close(
            'absent cache metadata',
            'basis_hash' in spin_l['bas'],
            False,
            0,
            0,
            'conversion without caching must not introduce cache metadata',
        )

        # Return every input unchanged for the three no-op formalisms
        forms = ['zeeman-liouv', 'sphten-liouv', 'zeeman-wavef']
        parameters: dict[str, Any] = {}
        for form_idx in range(1, len(forms) + 1):
            bas['formalism'] = forms[form_idx - 1]
            sys['enable'] = ['op_cache', 'ham_cache']
            spin_system = basis(create(sys, inter), bas)
            parameters['tag'] = 'unchanged'
            H = operator(spin_system, 'Lx', 0) + 0.37 * operator(spin_system, 'Ly', 0)
            R = sps.csc_matrix(H.shape)
            K = R
            observed, params_out, h_out, r_out, k_out = sim2liouv(spin_system, parameters, H, R, K)
            # DIV: 27421b8f57b1833d3c8565
            test_close(
                'no-op inputs',
                observed is spin_system and params_out is parameters and h_out is H and r_out is R and k_out is K,
                True,
                0,
                0,
                'non-Hilbert formalisms must be returned unchanged',
            )

        # Acquire a complex FID after a noncommuting phase-shifted soft pulse
        sys['magnet'] = 1
        sys['isotopes'] = ['1H']
        sys['enable'] = ['op_cache', 'ham_cache']
        inter['zeeman']['scalar'] = [0]
        bas['formalism'] = 'zeeman-hilb'
        spin_system = basis(create(sys, inter), bas)
        parameters = {}
        parameters['spins'] = ['1H']
        parameters['rho0'] = state(spin_system, 'Lz', '1H')
        parameters['coil'] = state(spin_system, 'L+', '1H')
        parameters['pulse_frq'] = 17
        parameters['pulse_phi'] = 0.37
        parameters['pulse_pwr'] = 2 * np.pi * 100
        parameters['pulse_dur'] = 0.0025
        parameters['pulse_rnk'] = 2
        parameters['offset'] = 31
        parameters['sweep'] = 1000
        parameters['npoints'] = 8
        parameters['method'] = 'expm'
        # DIV: c19ba80016c6a88aec31ef
        fid_cached = liquid(spin_system, sp_acquire, parameters, 'nmr')
        spin_system = copy.deepcopy(spin_system)
        spin_system['sys']['enable'] = []
        fid_ref = liquid(spin_system, sp_acquire, parameters, 'nmr')
        test_close(
            'cached soft-pulse FID',
            fid_cached,
            fid_ref,
            1e-11,
            1e-11,
            'cache use must not change the acquired signal',
        )
        test_close(
            'nonzero complex signal',
            np.linalg.norm(fid_ref) > 0.1 and np.linalg.norm(np.imag(fid_ref)) > 0.1,
            True,
            0,
            0,
            'the acquisition must exercise populated complex dynamics',
        )

    finally:
        # Remove the scratch directory and every cache record in it
        if os.path.isdir(scratch):
            shutil.rmtree(scratch)
