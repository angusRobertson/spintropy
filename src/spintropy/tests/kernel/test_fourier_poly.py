"""
Tests spectral polyadics and shaped RF pulse integration. Syntax:

    test_fourier_poly()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks differentiation and pulse propagation.

Translated from test_fourier_poly.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic, fourdif, num2str, operator, shaped_pulse_af, state
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose as poly_ctranspose
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_fourier_poly() -> None:
    """Fourier actions and RF pulse observables must retain explicit-path results."""

    # Compare arbitrary complex blocks on odd and even periodic grids
    spin_system: dict[str, Any] = {'sys': {}}
    spin_system['sys']['enable'] = ['polyadic']
    explicit_system: dict[str, Any] = {'sys': {}}
    explicit_system['sys']['enable'] = []
    for npoints in [1, 2, 3, 8, 9, 32]:
        for order in range(1, 5):
            _, D = fourdif(explicit_system, npoints, order)
            D = (2 * np.pi / 3) ** order * D
            _, implicit = fourdif(spin_system, npoints, order)
            implicit = (2 * np.pi / 3) ** order * implicit
            rhs = np.reshape(
                np.sin(np.arange(1, 3 * npoints + 1)) + 1j * np.cos(np.arange(1, 3 * npoints + 1)),
                (npoints, 3),
                order='F',
            )
            label = num2str(npoints) + '/' + num2str(order)
            test_close(
                'action ' + label,
                implicit @ rhs,
                D @ rhs,
                1e-9,
                1e-11,
                'complex block action matches fourdif',
            )
            # DIV: 4e719bec9754de7ff820df
            test_close(
                'adjoint ' + label,
                local_ctranspose(implicit) @ rhs,
                D.conj().T @ rhs,
                1e-9,
                1e-11,
                'transform adjoints have the correct normalisation',
            )
            test_close(
                'transpose ' + label,
                implicit.T @ rhs,
                D.T @ rhs,
                1e-9,
                1e-11,
                'non-conjugating transpose preserves complex states',
            )

    # Build a physical one-spin Liouville system for RF pulse comparisons
    sys: dict[str, Any] = {}
    sys['magnet'] = 1
    sys['isotopes'] = ['1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0]}
    bas: dict[str, Any] = {}
    bas['formalism'] = 'zeeman-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    Lx = operator(spin_system, 'Lx', 0)
    Ly = operator(spin_system, 'Ly', 0)
    L0 = 2 * np.pi * 37 * operator(spin_system, 'Lz', 0)
    rho = sps.hstack([state(spin_system, 'Lz', 0), state(spin_system, 'L+', 0)], format='csc')
    methods = ['expv', 'evolution', 'expm']

    # Exercise signed frequency slices, phase, rank, and stacked states
    # DIV: 21cdb40563c48e3bfbbd0b
    for rank in [1, 3]:
        for n in range(len(methods)):
            spin_system['sys']['enable'] = []
            reference, ref_traj, _ = shaped_pulse_af(
                spin_system,
                L0,
                Lx,
                Ly,
                rho,
                np.array([130, -70, 0]),
                np.array([500, 230, 420]),
                np.array([2e-4, 3e-4, 1e-4]),
                np.pi / 7,
                rank,
                methods[n],
                return_traj=True,
            )
            spin_system['sys']['enable'] = ['polyadic']
            observed, obs_traj, _ = shaped_pulse_af(
                spin_system,
                L0,
                Lx,
                Ly,
                rho,
                np.array([130, -70, 0]),
                np.array([500, 230, 420]),
                np.array([2e-4, 3e-4, 1e-4]),
                np.pi / 7,
                rank,
                methods[n],
                return_traj=True,
            )
            label = methods[n] + '/' + num2str(rank)
            test_close(
                'pulse ' + label,
                observed,
                reference,
                1e-9,
                1e-9,
                'the complete RF pulse retains its final states',
            )
            # DIV: 97057585614f2415bac524
            test_close(
                'trajectory ' + label,
                np.hstack(obs_traj),
                np.hstack(ref_traj),
                1e-9,
                1e-9,
                'every folded trajectory point agrees',
            )

    # Verify that effective propagators remain explicitly available
    # DIV: 21cdb40563c48e3bfbbd0b
    spin_system['sys']['enable'] = []
    _, _, reference = shaped_pulse_af(
        spin_system,
        L0,
        Lx,
        Ly,
        rho,
        np.array([130, -70]),
        np.array([500, 230]),
        np.array([2e-4, 3e-4]),
        np.pi / 7,
        2,
        'expm',
        return_traj=True,
        return_prop=True,
    )
    spin_system['sys']['enable'] = ['polyadic']
    observed, _, P = shaped_pulse_af(
        spin_system,
        L0,
        Lx,
        Ly,
        rho,
        np.array([130, -70]),
        np.array([500, 230]),
        np.array([2e-4, 3e-4]),
        np.pi / 7,
        2,
        'expm',
        return_traj=True,
        return_prop=True,
    )
    test_close(
        'effective propagator',
        P,
        reference,
        1e-12,
        1e-12,
        'expm retains its explicit propagator even when polyadics are enabled',
    )
    test_close(
        'effective action',
        observed,
        P @ rho,
        1e-9,
        1e-9,
        'the effective propagator reproduces the returned state stack',
    )


# MATLAB's ' of a polyadic or of a matrix
def local_ctranspose(value: Any) -> Any:
    """The conjugate transpose of a polyadic or a matrix, as MATLAB's ' dispatches on class."""

    # A polyadic answers through its own method, a matrix through numpy's
    if isinstance(value, Polyadic):
        return poly_ctranspose(value)
    return value.conj().T
