"""
Tests once-only thermalisation of additive SRSK relaxation. Syntax:

    test_srsk_thermal()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

A rapidly relaxing 14N source is coupled to 1H with positive, negative,
or zero scalar coupling. An oriented quadrupole supplies a complex,
noncommuting thermalisation Hamiltonian as a contrary control. A cavity
checks once-only addition of finite-temperature damping and dephasing.

Translated from test_srsk_thermal.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import copy

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import (
    assume,
    equilibrium,
    hamiltonian,
    num2str,
    orientation,
    relaxation,
    rlx_modes,
    thermalize,
    unit_state,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_srsk_thermal() -> None:
    """SRSK must add zero-destination rates before final thermalisation."""

    # Specify a fast quadrupolar source and its proton partner
    sys: dict[str, Any] = {}
    sys['magnet'] = 1e-3
    sys['isotopes'] = ['1H', '14N']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['matrix'] = [[None] * 2 for _ in range(2)]
    inter['coupling']['matrix'][1][1] = np.diag([-700.0, -300.0, 1000.0])
    inter['relaxation'] = ['t1_t2', 'SRSK']
    inter['srsk_sources'] = 1
    inter['r1_rates'] = [1, 1e5]
    inter['r2_rates'] = [1, 1e5]
    inter['equilibrium'] = 'zero'
    inter['temperature'] = 1
    inter['rlx_keep'] = 'labframe'
    inter['rlx_dfs'] = 'keep'
    bas: dict[str, Any] = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    keep_modes = ['labframe', 'diagonal', 'kite', 'secular']
    methods = ['IME', 'dibari']
    angles = np.array([0.3, 0.7, 0.2])

    # Include the uncoupled limit and a sign reversal of the scalar coupling
    for coupling in [100, -100, 0]:
        inter['coupling']['scalar'][0][1] = coupling
        spin_system = test_spin_system(sys, inter, bas)
        unit = unit_state(spin_system)
        # DIV: 7c561c88ee7aa384ed81ac
        H, Q = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)

        # Test the isotropic call without an orientation argument
        R = relaxation(spin_system)
        rho_eq = equilibrium(spin_system, H)
        for n in range(len(methods)):
            spin_system['rlx']['equilibrium'] = methods[n]
            if methods[n] == 'IME':
                ref_thermal = thermalize(spin_system, R, None, None, rho_eq, 'IME')
            else:
                ref_thermal = thermalize(spin_system, R, H, 1, None, 'dibari')
            observed = relaxation(spin_system)
            test_close(
                'isotropic ' + methods[n],
                observed,
                ref_thermal,
                1e-8,
                1e-12,
                'the isotropic call must also thermalise the total exactly once',
            )
        spin_system['rlx']['equilibrium'] = 'zero'

        # Add the oriented quadrupolar interaction to the thermalisation target
        H = H + orientation(Q, angles)
        rho_eq = equilibrium(spin_system, H)
        # DIV: 22d49885ef6cae28865cee
        if not (_norm_fro(H.imag) > 1):
            raise AssertionError('Assertion failed.')

        # Independently augment the rates using the scalar-coupling formula
        # DIV: 77c131a33fb63bbbf19272
        delta_omega = spin_system['inter']['basefrqs'][1] - spin_system['inter']['basefrqs'][0]
        rate_long = (4 / 3) * (2 * np.pi * coupling) ** 2 * 1e-5 / (1 + delta_omega**2 * 1e-10)
        rate_trans = (2 / 3) * (2 * np.pi * coupling) ** 2 * 1e-5 + rate_long / 2
        reference = copy.deepcopy(spin_system)
        reference['rlx']['theories'] = ['t1_t2']
        reference['rlx']['r1_rates'] = [1 + rate_long, 1e5]
        reference['rlx']['r2_rates'] = [1 + rate_trans, 1e5]

        # Preserve each supported spherical-tensor retention policy
        for k in range(len(keep_modes)):
            spin_system['rlx']['keep'] = keep_modes[k]
            reference['rlx']['keep'] = keep_modes[k]
            spin_system['rlx']['equilibrium'] = 'zero'
            R = relaxation(spin_system, angles)
            ref_rates = relaxation(reference, angles)
            label = keep_modes[k] + ', J=' + num2str(coupling)
            test_close(
                'rates ' + label,
                R,
                ref_rates,
                1e-8,
                1e-12,
                'zero-destination SRSK must preserve the physical source and added rates',
            )
            if not (_norm_fro(R @ H - H @ R) > 1):
                raise AssertionError('Assertion failed.')

            # Compare both thermalisation methods to the once-only reference
            for n in range(len(methods)):
                spin_system['rlx']['equilibrium'] = methods[n]
                if methods[n] == 'IME':
                    ref_thermal = thermalize(spin_system, R, None, None, rho_eq, 'IME')
                else:
                    ref_thermal = thermalize(spin_system, R, H, 1, None, 'dibari')
                observed = relaxation(spin_system, angles)
                reference['rlx']['equilibrium'] = methods[n]
                ref_rates = relaxation(reference, angles)
                reference['rlx']['equilibrium'] = 'zero'
                test_close(
                    'no SRSK ' + label,
                    observed,
                    ref_rates,
                    1e-8,
                    1e-12,
                    'explicit augmented rates without SRSK must give the same thermalisation',
                )
                test_close(
                    methods[n] + ' ' + label,
                    observed,
                    ref_thermal,
                    1e-8,
                    1e-12,
                    'the total generator must be thermalised exactly once',
                )
                test_close(
                    'equilibrium ' + label,
                    observed @ rho_eq,
                    0 * rho_eq,
                    1e-8,
                    0,
                    'the laboratory-frame thermal equilibrium must be stationary',
                )
                test_close(
                    'trace ' + label,
                    unit.conj().T @ observed,
                    0 * unit.conj().T,
                    1e-8,
                    0,
                    'thermalisation must preserve the trace functional',
                )

    # Add a spectator cavity with independently specified mode dissipation
    sys['isotopes'] = ['1H', '14N', 'C3']
    inter['zeeman']['scalar'] = [0, 0, None]
    inter['coupling']['matrix'] = [[None] * 3 for _ in range(3)]
    inter['coupling']['scalar'] = [[None] * 3 for _ in range(3)]
    inter['modes'] = {}
    inter['modes']['frqs'] = [None, None, 1e9]
    inter['modes']['lifetimes'] = [None, None, 0.5]
    inter['r1_rates'] = [1, 1e5, 0]
    inter['r2_rates'] = [1, 1e5, 0]
    mode_rates = np.array([[0, 3], [2, 0], [2, 3], [0, 0]], dtype=float)
    methods = ['zero', 'IME', 'dibari']

    # Include the zero-coupling limit where SRSK must add nothing
    for coupling in [100, 0]:
        inter['coupling']['scalar'][0][1] = coupling
        spin_system = test_spin_system(sys, inter, bas)
        unit = unit_state(spin_system)

        # Distinguish unital dephasing from non-unital amplitude damping
        for k in range(mode_rates.shape[0]):
            spin_system['inter']['modes']['damp'][2] = mode_rates[k, 0]
            spin_system['inter']['modes']['dephase'][2] = mode_rates[k, 1]
            mode_diss = rlx_modes(spin_system)
            # DIV: eb8e039c3a023b42a478c4
            label = 'mode ' + num2str(k + 1) + ', J=' + num2str(coupling)
            test_close(
                'mode trace ' + label,
                unit.conj().T @ mode_diss,
                0 * unit.conj().T,
                1e-10,
                0,
                'each original-temperature mode dissipator must preserve trace',
            )
            if mode_rates[k, 0] > 0:
                test_true(
                    'non-unital ' + label,
                    np.linalg.norm(_full(mode_diss @ unit)) > 1,
                    'amplitude damping must not annihilate the identity',
                )
                cold = copy.deepcopy(spin_system)
                cold['rlx']['temperature'] = 0
                test_true(
                    'temperature ' + label,
                    _norm_fro(mode_diss - rlx_modes(cold)) > 1,
                    'the finite-temperature mode bath must retain its thermal occupation',
                )
            else:
                test_close(
                    'unital ' + label,
                    mode_diss @ unit,
                    0 * unit,
                    1e-10,
                    0,
                    'pure dephasing and zero dissipation must annihilate the identity',
                )

            # Compare with spin thermalisation followed by one mode dissipator
            for n in range(len(methods)):
                spin_system['rlx']['equilibrium'] = methods[n]
                # DIV: e1e2898c3e3c5695de6503
                reference = copy.deepcopy(spin_system)
                reference['inter']['modes']['damp'][:] = 0
                reference['inter']['modes']['dephase'][:] = 0
                expected = relaxation(reference) + mode_diss
                observed = relaxation(spin_system)
                tag = methods[n] + ', ' + label
                test_close(
                    'once-only ' + tag,
                    observed,
                    expected,
                    1e-8,
                    1e-12,
                    'SRSK recursion must exclude mode dissipation before outer thermalisation',
                )
                test_close(
                    'combined trace ' + tag,
                    unit.conj().T @ observed,
                    0 * unit.conj().T,
                    1e-8,
                    0,
                    'the combined spin and mode generator must preserve trace',
                )

                # Check the no-SRSK production path against explicit augmented rates
                delta_omega = spin_system['inter']['basefrqs'][0] - spin_system['inter']['basefrqs'][1]
                rate_long = (4 / 3) * (2 * np.pi * coupling) ** 2 * 1e-5 / (1 + delta_omega**2 * 1e-10)
                rate_trans = (2 / 3) * (2 * np.pi * coupling) ** 2 * 1e-5 + rate_long / 2
                reference = copy.deepcopy(spin_system)
                reference['rlx']['theories'] = ['t1_t2']
                reference['rlx']['r1_rates'] = [1 + rate_long, 1e5, 0]
                reference['rlx']['r2_rates'] = [1 + rate_trans, 1e5, 0]
                test_close(
                    'no SRSK ' + tag,
                    observed,
                    relaxation(reference),
                    1e-8,
                    1e-12,
                    'analytically augmented spin rates must give the same spin-boson generator',
                )


def _full(value: np.ndarray | sps.spmatrix) -> np.ndarray:
    """A dense ndarray from a sparse or dense operand.

    Parameters
    ----------
    value : ndarray or sparse matrix
        The operand, as a kernel function returned it.

    Returns
    -------
    dense : ndarray
        The same values, densified, and never an np.matrix.
    """

    # A sparse operand carries its own densifier
    if sps.issparse(value):
        return value.toarray()

    # np.asarray also drops the np.matrix subclass that sparse-plus-dense returns
    return np.asarray(value)


def _norm_fro(value: np.ndarray | sps.spmatrix) -> float:
    """Frobenius norm, without densifying a sparse operand.

    Parameters
    ----------
    value : ndarray or sparse matrix
        The matrix whose Frobenius norm is wanted.

    Returns
    -------
    norm : float
        The Frobenius norm.
    """

    # A sparse operand stays sparse
    if sps.issparse(value):
        return float(spla.norm(value, 'fro'))

    return float(np.linalg.norm(np.asarray(value), 'fro'))
