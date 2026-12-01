"""
Tests diagonal relaxation retention formalism boundaries. Syntax:

    test_diagonal_guard()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Zeeman diagonal retention is not implemented; spherical-tensor diagonal
and Zeeman full retention must preserve trace and the specified rates.
A complex coherent state and noncommuting Hamiltonian exercise the full
generator rather than relying only on population or eigenstate decay.
A shipped GISSMO XML fixture checks pure damping in both Liouville bases
and the conversion from Lorentzian linewidth to transverse decay rate.

Translated from test_diagonal_guard.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import (
    basis,
    clean_up,
    gissmo2spinach,
    hilb2liouv,
    operator,
    relaxation,
    state,
    unit_oper,
    unit_state,
)
from spintropy.demodata import demodata_path
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_diagonal_guard() -> None:
    """unsupported Zeeman diagonal retention must fail without changing supported generators."""

    # Specify spin-half and spin-one Lindblad baths
    isotopes = ['1H', '14N']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    inter['relaxation'] = ['lindblad']
    # DIV: 429ea566181be2ef7943d9
    inter['lind_r1_rates'] = [4]
    inter['lind_r2_rates'] = [7]
    inter['equilibrium'] = 'zero'
    inter['temperature'] = 298
    inter['rlx_keep'] = 'labframe'
    inter['rlx_dfs'] = 'keep'
    sys = {}
    sys['magnet'] = 14.1
    bas = {}
    bas['approximation'] = 'none'
    for n in range(len(isotopes)):
        # Build the full Zeeman generator and its normalised identity
        sys['isotopes'] = [isotopes[n]]
        bas['formalism'] = 'zeeman-liouv'
        spin_system = test_spin_system(sys, inter, bas)
        R = relaxation(spin_system)
        unit = unit_state(spin_system)
        test_close(
            'Zeeman trace conservation',
            unit.conj().T @ R,
            0 * unit.conj().T,
            1e-12,
            1e-12,
            'full retention preserves the left-null trace functional',
        )
        test_close(
            'Zeeman identity stationarity',
            R @ unit,
            0 * unit,
            1e-12,
            1e-12,
            'the symmetric Lindblad bath leaves identity stationary',
        )

        # Preserve the existing labframe default when retention is omitted
        spin_default = copy.deepcopy(spin_system)
        del spin_default['rlx']['keep']
        test_close(
            'omitted retention',
            relaxation(spin_default),
            R,
            0,
            0,
            'omitting retention must still select the full generator',
        )

        # Propagate a complex pure state under noncommuting coherent dynamics
        bas_hilb = {}
        bas_hilb['formalism'] = 'zeeman-hilb'
        bas_hilb['approximation'] = 'none'
        # DIV: 0131470d56571fe0eaf624
        spin_hilb = basis(copy.deepcopy(spin_system), bas_hilb)
        H = 0.3 * operator(spin_hilb, 'Lx', 0) + 0.2 * operator(spin_hilb, 'Ly', 0)
        ket = np.zeros((H.shape[0], 1), dtype=complex)
        ket[0] = 1 / np.sqrt(2)
        ket[1] = 1j / np.sqrt(2)
        rho = ket @ ket.conj().T
        Q = hilb2liouv(H, 'comm')
        test_true(
            'noncommuting fixture',
            _norm_fro(Q @ R - R @ Q) > 1e-3,
            'coherent and dissipative dynamics must not commute in this control',
        )
        # KEEP: f2ac5bd47bfe2db2bf6d2f
        rho_final = np.reshape(sla.expm(_full(-1j * Q + R)) @ np.reshape(rho, (-1, 1), order='F'), H.shape, order='F')
        test_close(
            'coherent trace',
            np.trace(rho_final),
            1,
            1e-12,
            1e-12,
            'full retention preserves trace during complex coherent evolution',
        )
        test_close(
            'coherent Hermiticity',
            rho_final,
            rho_final.conj().T,
            1e-12,
            1e-12,
            'the supported full generator preserves Hermiticity',
        )

        # Require the explicit unsupported-combination error
        spin_system['rlx']['keep'] = 'diagonal'
        message = ''
        try:
            relaxation(spin_system)
        except Exception as err:
            message = str(err)
        test_true(
            'Zeeman diagonal refusal',
            'not implemented' in message and 'zeeman-liouv' in message,
            'both spin-half and spin-one diagonal Zeeman requests must be rejected explicitly',
        )

        # Retain spherical-tensor self-relaxation and its physical rates
        bas['formalism'] = 'sphten-liouv'
        spin_system = test_spin_system(sys, inter, bas)
        spin_system['rlx']['keep'] = 'diagonal'
        R = relaxation(spin_system)
        unit = unit_state(spin_system)
        rho_z = state(spin_system, 'Lz', 0)
        rho_p = state(spin_system, 'L+', 0)
        test_close(
            'spherical trace conservation',
            unit.conj().T @ R,
            0 * unit.conj().T,
            1e-12,
            1e-12,
            'spherical-tensor diagonal retention preserves trace',
        )
        test_close(
            'spherical identity stationarity',
            R @ unit,
            0 * unit,
            1e-12,
            1e-12,
            'spherical-tensor diagonal retention protects the unit state',
        )
        test_close(
            'spherical longitudinal rate',
            R @ rho_z,
            -4 * rho_z,
            1e-12,
            1e-12,
            'the supported diagonal path preserves the specified R1 rate',
        )
        test_close(
            'spherical transverse rate',
            R @ rho_p,
            -7 * rho_p,
            1e-12,
            1e-12,
            'the supported diagonal path preserves the specified R2 rate',
        )

        # Preserve non-selective damping in both supported Liouville formalisms
        inter_damp = {key: value for key, value in inter.items() if key not in ('lind_r1_rates', 'lind_r2_rates')}
        inter_damp['relaxation'] = ['damp']
        inter_damp['damp_rate'] = 5
        formalisms = ['sphten-liouv', 'zeeman-liouv']
        for k in range(len(formalisms)):
            bas['formalism'] = formalisms[k]
            spin_system = test_spin_system(sys, inter_damp, bas)
            R = relaxation(spin_system)
            unit = unit_state(spin_system)
            R_ref = -inter_damp['damp_rate'] * (unit_oper(spin_system) - unit @ unit.conj().T)
            R_ref = clean_up(spin_system, R_ref, spin_system['tols']['rlx_zero'])
            test_close(
                'full-retention damping',
                R,
                R_ref,
                1e-12,
                1e-12,
                'damp-only full retention preserves non-selective decay and the unit state',
            )

    # Import an actual GISSMO subsystem with a one-hertz Lorentzian linewidth
    # DIV: f95db4e3b85acd2b271e00
    sys, inter = gissmo2spinach(demodata_path('xml', 'molecule_b.xml'), 2)
    test_close(
        'GISSMO linewidth rate',
        inter['damp_rate'],
        np.pi,
        0,
        0,
        'the shipped one-hertz FWHM must give a pi-per-second damping rate',
    )
    test_true(
        'GISSMO full retention',
        inter['rlx_keep'] == 'labframe',
        'pure damping must not request unsupported Zeeman diagonal retention',
    )
    bas['approximation'] = 'none'
    formalisms = ['sphten-liouv', 'zeeman-liouv']
    for n in range(len(formalisms)):
        # Verify the entire imported generator in both full Liouville bases
        bas['formalism'] = formalisms[n]
        spin_system = test_spin_system(sys, inter, bas)
        R = relaxation(spin_system)
        unit = unit_state(spin_system)
        R_ref = -np.pi * (unit_oper(spin_system) - unit @ unit.conj().T)
        round_bound = spin_system['tols']['rlx_zero'] * np.sqrt(_nnz(R_ref)) / 2
        R_ref = clean_up(spin_system, R_ref, spin_system['tols']['rlx_zero'])
        test_close(
            'GISSMO damping generator',
            _norm_fro(R - R_ref),
            0,
            1e-12,
            1e-12,
            'the XML linewidth must damp every traceless state at the specified rate',
        )
        test_close(
            'GISSMO trace conservation',
            unit.conj().T @ R,
            0 * unit.conj().T,
            round_bound,
            1e-12,
            'the imported damping generator must conserve trace within entrywise rounding',
        )
        test_close(
            'GISSMO identity stationarity',
            R @ unit,
            0 * unit,
            round_bound,
            1e-12,
            'the imported identity must remain stationary within entrywise rounding',
        )

        # Recover the linewidth from the actual transverse decay eigenvalue
        rho_p = state(spin_system, 'L+', '1H')
        rate = -np.real(_full(rho_p.conj().T @ R @ rho_p).item()) / _full(rho_p.conj().T @ rho_p).item()
        test_close(
            'GISSMO transverse decay',
            R @ rho_p,
            -np.pi * rho_p,
            round_bound * np.linalg.norm(_full(rho_p)),
            1e-12,
            'the transverse signal decays as exp(-pi*FWHM*t)',
        )
        test_close(
            'GISSMO linewidth in hertz',
            rate / np.pi,
            1,
            round_bound / np.pi,
            1e-12,
            'Lorentzian FWHM is the transverse decay rate divided by pi',
        )

        # Preserve the formerly supported spherical diagonal-retention result
        if bas['formalism'] == 'sphten-liouv':
            spin_system['rlx']['keep'] = 'diagonal'
            R_diag = relaxation(spin_system)
            test_close(
                'GISSMO spherical preservation',
                _norm_fro(R - R_diag),
                0,
                0,
                0,
                'damping is added after retention, so the spherical result must not change',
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
    """The Frobenius norm, without densifying a sparse operand.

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


def _nnz(value: np.ndarray | sps.spmatrix) -> int:
    """The number of nonzero elements, never counting a stored zero.

    Parameters
    ----------
    value : ndarray or sparse matrix
        The matrix whose nonzeros are counted.

    Returns
    -------
    count : int
        The number of nonzero elements.
    """

    # scipy's .nnz counts stored entries, including explicit zeros
    if sps.issparse(value):
        return int(value.count_nonzero())

    return int(np.count_nonzero(value))
