"""
Tests dynamic state projection helper paths. Syntax:

    test_dynamic_state_projection_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks deuteron-pair coherences, dephased population stationarity,
captured stateinfo() output, and isotropic zero-field triplet projection.

Translated from test_dynamic_state_projection_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import deut_pair, DeutPairOutputs, operator, state, stateinfo, zftrip, num2str
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_state_projection_suite(capsys: pytest.CaptureFixture[str]) -> None:
    """state projection helpers must preserve Hermitian adjoint pairs, stationarity, and normalisation."""

    # Build a two-deuteron Hilbert-space system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['2H', '2H']
    inter = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    inter['temperature'] = 300
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_d = test_spin_system(sys, inter, bas)

    # Request all deuteron-pair coherences
    _, _, _, Tc, Qc = deut_pair(spin_d, 0, 1, n_outputs=DeutPairOutputs.QUINTET_COHERENCES)

    # Check adjoint pairing of triplet coherences
    test_close(
        'triplet coherence adjoint 1',
        Tc[0],
        Tc[2].conj().T,
        1e-12,
        1e-12,
        'T0->T- and T-->T0 coherences must be Hermitian adjoints',
    )
    test_close(
        'triplet coherence adjoint 2',
        Tc[1],
        Tc[3].conj().T,
        1e-12,
        1e-12,
        'T+->T0 and T0->T+ coherences must be Hermitian adjoints',
    )

    # Check adjoint pairing of quintet coherences
    test_close(
        'quintet coherence adjoint 1',
        Qc[0],
        Qc[4].conj().T,
        1e-12,
        1e-12,
        'Q-->Q-- and Q--->Q- coherences must be Hermitian adjoints',
    )
    test_close(
        'quintet coherence adjoint 2',
        Qc[1],
        Qc[5].conj().T,
        1e-12,
        1e-12,
        'Q0->Q- and Q-->Q0 coherences must be Hermitian adjoints',
    )
    test_close(
        'quintet coherence adjoint 3',
        Qc[2],
        Qc[6].conj().T,
        1e-12,
        1e-12,
        'Q+->Q0 and Q0->Q+ coherences must be Hermitian adjoints',
    )
    test_close(
        'quintet coherence adjoint 4',
        Qc[3],
        Qc[7].conj().T,
        1e-12,
        1e-12,
        'Q++->Q+ and Q+->Q++ coherences must be Hermitian adjoints',
    )

    # Request dephased deuteron-pair populations
    options = {}
    options['dephasing'] = 1
    Sd, Td, Qd, _, _ = deut_pair(spin_d, 0, 1, options)

    # Build the longitudinal two-spin Hamiltonian used by the dephasing claim
    Hz = operator(spin_d, 'Lz', 0) + operator(spin_d, 'Lz', 1)

    # Check that dephased population states are stationary under Az+Bz
    test_close(
        'dephased singlet stationarity',
        Hz @ Sd - Sd @ Hz,
        0 * Sd,
        1e-12,
        1e-12,
        'dephased deuteron-pair singlet population must commute with Az+Bz',
    )
    for n in range(len(Td)):
        test_close(
            'dephased triplet stationarity ' + num2str(n + 1),
            Hz @ Td[n] - Td[n] @ Hz,
            0 * Td[n],
            1e-12,
            1e-12,
            'dephased deuteron-pair triplet populations must commute with Az+Bz',
        )
    for n in range(len(Qd)):
        test_close(
            'dephased quintet stationarity ' + num2str(n + 1),
            Hz @ Qd[n] - Qd[n] @ Hz,
            0 * Qd[n],
            1e-12,
            1e-12,
            'dephased deuteron-pair quintet populations must commute with Az+Bz',
        )

    # Build a spherical-tensor system for captured stateinfo() output
    sys_s = {}
    sys_s['magnet'] = 0
    sys_s['isotopes'] = ['1H']
    inter_s = {}
    inter_s['zeeman'] = {'scalar': [0]}
    inter_s['temperature'] = 300
    bas_s = {}
    bas_s['formalism'] = 'sphten-liouv'
    bas_s['approximation'] = 'none'
    spin_s = test_spin_system(sys_s, inter_s, bas_s)
    spin_s['sys']['output'] = 1

    # Capture and inspect the printed state composition report
    # DIV: b7b49a3fa0f6abb852d5d1
    printed = _evalc(capsys, lambda: stateinfo(spin_s, state(spin_s, 'Lz', '1H'), 1))
    test_true(
        'stateinfo norm output',
        'state vector 2-norm' in printed,
        'stateinfo() must print the state norm through report()',
    )
    test_true(
        'stateinfo population output',
        'most populated basis states' in printed,
        'stateinfo() must print the requested population table heading',
    )
    test_true(
        'stateinfo coefficient output',
        '+5.000e-01' in printed,
        'stateinfo() must print the dominant state coefficient',
    )

    # Build a triplet-electron Hilbert-space system
    sys_e = {}
    sys_e['magnet'] = 0
    sys_e['isotopes'] = ['E3']
    inter_e = {}
    inter_e['zeeman'] = {'scalar': [0]}
    inter_e['temperature'] = 300
    bas_e = {}
    bas_e['formalism'] = 'zeeman-hilb'
    bas_e['approximation'] = 'none'
    spin_e = test_spin_system(sys_e, inter_e, bas_e)

    # Project an isotropic zero-field population through arbitrary high-field axes
    # fmt: off
    ZFS = np.array([[ 2.0, 0.1,  0.2],
                    [ 0.1, 1.0,  0.3],
                    [ 0.2, 0.3, -3.0]]) * 1e6
    # fmt: on
    Z = np.diag([27.8, 28.1, 28.4]) * 1e9
    rho_zf = zftrip(spin_e, ZFS, np.array([1 / 3, 1 / 3, 1 / 3]), Z, 0.05, 0)

    # Check that an isotropic triplet population remains maximally mixed
    test_close(
        'isotropic zftrip projection',
        rho_zf,
        sps.eye(3, format='csc') / 3,
        1e-12,
        1e-12,
        'an isotropic zero-field triplet population is invariant under projection and dephasing',
    )


def _evalc(capsys: pytest.CaptureFixture[str], statement: Callable[[], object]) -> str:
    """Run a statement and return everything it wrote to the console."""

    # Discard anything an earlier statement left in the capture buffer
    capsys.readouterr()

    # Run the whole statement, nested calls included, inside the capture
    statement()

    # Hand back only that statement's console output
    return capsys.readouterr().out
