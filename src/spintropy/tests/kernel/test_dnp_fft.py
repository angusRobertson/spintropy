"""
Tests implicit Fourier steady-state DNP scans. Syntax:

    test_dnp_fft()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks steady-state observables and the explicit route.

Translated from test_dnp_fft.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, dnp_freq_scan, hamiltonian, kinetics, num2str, operator, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_dnp_fft() -> None:
    """Implicit GMRES scans must reproduce explicit backslash observables."""

    # Build an electron-proton pair with a finite unthermalised decay generator
    sys: dict[str, Any] = {}
    sys['magnet'] = 0.0001
    sys['isotopes'] = ['E', '1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [2.0023, 0]}
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 1e4
    bas: dict[str, Any] = {}
    bas['approximation'] = 'none'

    # Exercise both Liouville bases, signed offsets, phase counts, and coils
    parameters: dict[str, Any] = {}
    for formalism in ['sphten-liouv', 'zeeman-liouv']:
        bas['formalism'] = formalism
        spin_system = test_spin_system(sys, inter, bas)
        spin_system = assume(spin_system, 'labframe')
        H, _ = hamiltonian(spin_system)
        R = -1000 * sps.eye(*H.shape, format='csc')
        K = kinetics(spin_system)
        parameters['mw_pwr'] = 2 * np.pi * 2e4
        parameters['mw_frq'] = 2 * np.pi * np.array([-1e4, 0, 1e4])
        parameters['g_ref'] = 2.0023
        parameters['rho0'] = state(spin_system, 'Lz', 'E')
        parameters['coil'] = sps.hstack([state(spin_system, 'Lz', 'E'), state(spin_system, 'Lz', '1H')], format='csc')
        parameters['mw_oper'] = operator(spin_system, 'Lx', 'E')
        for nphases in [1, 4, 5, 8]:
            parameters['nphases'] = nphases
            spin_system['sys']['enable'] = []
            parameters['method'] = 'fp-backs'
            reference = dnp_freq_scan(spin_system, parameters, H, R, K)
            parameters['method'] = 'fp-gmres'
            spin_system['sys']['enable'] = ['polyadic']
            observed = dnp_freq_scan(spin_system, parameters, H, R, K)
            label = formalism + '/' + num2str(nphases)
            test_close(
                'implicit ' + label,
                observed,
                reference,
                1e-8,
                1e-8,
                'complete multi-coil frequency scans match direct solves',
            )
            parameters['method'] = 'fp-backs'
            unchanged = dnp_freq_scan(spin_system, parameters, H, R, K)
            test_close(
                'backslash ' + label,
                unchanged,
                reference,
                0,
                0,
                'direct FP solves remain explicit even when polyadics are enabled',
            )

        # Check the original matrix GMRES against an exact zero-drive limit
        # DIV: b31c378def6dae62e9cb5e
        zero_params = copy.deepcopy(parameters)
        zero_params['nphases'] = 1
        zero_params['mw_pwr'] = 0
        zero_params['method'] = 'fp-gmres'
        spin_system['sys']['enable'] = []
        observed = dnp_freq_scan(spin_system, zero_params, 0 * H, R, 0 * K)
        # DIV: a26a680ee001aa1c5f29b5
        reference = np.tile(
            local_full(parameters['coil'].conj().T @ parameters['rho0']).T, (np.size(parameters['mw_frq']), 1)
        )
        test_close(
            'explicit GMRES retained',
            observed,
            reference,
            1e-10,
            1e-10,
            'zero microwave drive retains the supplied equilibrium polarisation',
        )

        # Compare the new iterative route at a larger physical carrier frequency
        # DIV: b31c378def6dae62e9cb5e
        sys_high = copy.deepcopy(sys)
        sys_high['magnet'] = 0.005
        high_system = test_spin_system(sys_high, inter, bas)
        high_system = assume(high_system, 'labframe')
        H_high, _ = hamiltonian(high_system)
        R_high = -1000 * sps.eye(*H_high.shape, format='csc')
        K_high = kinetics(high_system)
        # DIV: b31c378def6dae62e9cb5e
        high_params = copy.deepcopy(parameters)
        high_params['mw_frq'] = 2 * np.pi * np.array([-1e6, 0, 1e6])
        high_params['method'] = 'fp-backs'
        high_system['sys']['enable'] = []
        reference = dnp_freq_scan(high_system, high_params, H_high, R_high, K_high)
        high_params['method'] = 'fp-gmres'
        high_system['sys']['enable'] = ['polyadic']
        observed = dnp_freq_scan(high_system, high_params, H_high, R_high, K_high)
        test_close(
            'larger carrier frequency',
            observed,
            reference,
            1e-8,
            1e-8,
            'Fourier-block preconditioning retains physical high-frequency steady states',
        )

        # Check that the LvN direct solver is not changed by the enable switch
        spin_system = assume(spin_system, 'esr')
        H, _ = hamiltonian(spin_system)
        parameters['ez_oper'] = operator(spin_system, 'Lz', 'E')
        parameters['method'] = 'lvn-backs'
        spin_system['sys']['enable'] = []
        reference = dnp_freq_scan(spin_system, parameters, H, R, K)
        spin_system['sys']['enable'] = ['polyadic']
        observed = dnp_freq_scan(spin_system, parameters, H, R, K)
        test_close(
            'LvN unchanged',
            observed,
            reference,
            0,
            0,
            'the rotating-frame direct solver is unaffected',
        )


# MATLAB's full() of a dense or sparse matrix
def local_full(value: Any) -> np.ndarray:
    """A dense or sparse matrix as a dense array."""

    # A sparse matrix opens, a dense one is taken as it is
    if sps.issparse(value):
        return value.toarray()
    return np.asarray(value)
