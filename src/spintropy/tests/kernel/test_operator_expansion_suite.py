"""
Tests operator expansion and conversion helpers. Syntax:

    test_operator_expansion_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that irreducible spherical tensor and bosonic monomial
expansion helpers reconstruct explicit matrices, and that operator-sized
allocation helpers return the correct formalism dimensions.

Translated from test_operator_expansion_suite.m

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

from spintropy import (
    bos2ist,
    boson_mono,
    centrans,
    ct2ist,
    enlev2bm,
    enlev2ist,
    hilb2liouv,
    irr_sph_ten,
    lindbladian,
    mprealloc,
    oper2bm,
    oper2ist,
    operator,
    twospinist,
    unit_oper,
    weyl,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_operator_expansion_suite():
    """operator expansion coefficients must reconstruct the source matrices."""

    # Check Hilbert-to-Liouville vectorisation identities on a non-diagonal matrix
    H = np.array([[1, 2], [3, 4]])
    unit = sps.eye(2, format='csc')
    test_close(
        'hilb2liouv left explicit',
        hilb2liouv(H, 'left'),
        sps.kron(unit, H),
        1e-15,
        1e-15,
        'left multiplication vectorises as kron(I,H)',
    )
    test_close(
        'hilb2liouv right explicit',
        hilb2liouv(H, 'right'),
        sps.kron(H.T, unit),
        1e-15,
        1e-15,
        'right multiplication vectorises as kron(transpose(H),I)',
    )
    # DIV: 68761525b2c0c75c62b381
    test_close(
        'hilb2liouv state vector explicit',
        hilb2liouv(H, 'statevec'),
        H.ravel(order='F'),
        1e-15,
        1e-15,
        'state-vector conversion stacks matrix columns',
    )

    # Check IST expansion of a generic spin-one matrix
    A = np.array([[1, 2, 0], [0, -1, 3], [4, 0, 2]])
    states, coeffs = oper2ist(A)
    test_close(
        'oper2ist reconstruction',
        _ist_reconstruct(3, states, coeffs),
        A,
        1e-12,
        1e-12,
        'complete rank-0, rank-1, and rank-2 tensors span all 3x3 spin-one matrices',
    )

    # Check spin and boson energy-level counting conventions in IST expansions
    states, coeffs = enlev2ist(3, 1, 'S')
    P = np.zeros((3, 3))
    P[2, 2] = 1
    test_close(
        'enlev2ist spin bottom level',
        _ist_reconstruct(3, states, coeffs),
        P,
        1e-12,
        1e-12,
        'spin energy levels are counted from the bottom upward',
    )
    states, coeffs = enlev2ist(3, 1, 'B')
    P = np.zeros((3, 3))
    P[0, 0] = 1
    test_close(
        'enlev2ist boson top level',
        _ist_reconstruct(3, states, coeffs),
        P,
        1e-12,
        1e-12,
        'boson energy levels are counted from the top downward in IST conversion',
    )

    # Check central-transition and boson-product IST expansion wrappers
    states, coeffs = ct2ist(4, '+')
    test_close(
        'ct2ist reconstruction',
        _ist_reconstruct(4, states, coeffs),
        centrans(4, '+'),
        1e-12,
        1e-12,
        'ct2ist() must expand the same central-transition matrix as centran() builds',
    )
    W = weyl(3)
    states, coeffs = bos2ist('CAN', 3)
    test_close(
        'bos2ist reconstruction',
        _ist_reconstruct(3, states, coeffs),
        W['c'] @ W['a'] @ W['n'],
        1e-12,
        1e-12,
        'bos2ist() multiplies creation, annihilation, and number operators before IST expansion',
    )

    # Check bosonic monomial expansion of a generic finite oscillator matrix
    A = np.array([[1, 2, 0], [0, -1, 3], [4, 0, 2]])
    states, coeffs = oper2bm(A)
    test_close(
        'oper2bm reconstruction',
        _bm_reconstruct(3, states, coeffs),
        A,
        1e-11,
        1e-11,
        'finite oscillator monomials span all matrices in the truncated mode space',
    )
    states, coeffs = enlev2bm(3, 2)
    P = np.zeros((3, 3))
    P[1, 1] = 1
    test_close(
        'enlev2bm reconstruction',
        _bm_reconstruct(3, states, coeffs),
        P,
        1e-11,
        1e-11,
        'enlev2bm() expands the requested bosonic population projector',
    )

    # Build one-spin systems in the main formalisms
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['approximation'] = 'none'

    # Check Hilbert-space unit and sparse preallocation dimensions
    bas['formalism'] = 'zeeman-hilb'
    spin_system = test_spin_system(sys, inter, bas)
    test_close(
        'unit_oper zeeman-hilb',
        unit_oper(spin_system),
        sps.eye(2, format='csc'),
        1e-15,
        1e-15,
        'Hilbert-space unit dimension is the spin multiplicity',
    )
    A = mprealloc(spin_system, 2)
    # DIV: f5bc05bac7249e66436c0c
    test_true(
        'mprealloc zeeman-hilb size',
        (A.shape == (2, 2)) and (A.nnz == 0),
        'Hilbert-space preallocation creates an empty 2x2 sparse matrix',
    )

    # Check Zeeman-Liouville unit and sparse preallocation dimensions
    bas['formalism'] = 'zeeman-liouv'
    spin_system = test_spin_system(sys, inter, bas)
    test_close(
        'unit_oper zeeman-liouv',
        unit_oper(spin_system),
        sps.eye(4, format='csc'),
        1e-15,
        1e-15,
        'Zeeman-Liouville unit dimension is the square of the spin multiplicity',
    )
    A = mprealloc(spin_system, 2)
    test_true(
        'mprealloc zeeman-liouv size',
        (A.shape == (4, 4)) and (A.nnz == 0),
        'Zeeman-Liouville preallocation creates an empty 4x4 sparse matrix',
    )

    # Check spherical-tensor Liouville dimensions without assuming a fixed basis size literal
    bas['formalism'] = 'sphten-liouv'
    spin_system = test_spin_system(sys, inter, bas)
    basis_dim = spin_system['bas']['basis'].shape[0]
    test_close(
        'unit_oper sphten-liouv',
        unit_oper(spin_system),
        sps.eye(basis_dim, format='csc'),
        1e-15,
        1e-15,
        'spherical-tensor Liouville unit dimension is the number of retained basis states',
    )
    A = mprealloc(spin_system, 2)
    test_true(
        'mprealloc sphten-liouv size',
        (A.shape == (basis_dim, basis_dim)) and (A.nnz == 0),
        'spherical-tensor preallocation follows the current basis size',
    )

    # Check two-spin irreducible tensor formula in Hilbert space
    sys['isotopes'] = ['1H', '1H']
    inter['zeeman']['scalar'] = [0, 0]
    # DIV: 39e562df8e79fff6d370f8
    nspins = 2
    inter['coupling'] = {'scalar': [[None] * nspins for _ in range(nspins)]}
    inter['coupling']['scalar'][0][1] = 0
    inter['coupling']['scalar'][1][1] = 0
    bas['formalism'] = 'zeeman-hilb'
    spin_system = test_spin_system(sys, inter, bas)
    # DIV: b03628a2165cb19efb3236
    T20 = twospinist(spin_system, 0, 1, [2, 0], 'comm')
    T20_ref = np.sqrt(2 / 3) * (
        operator(spin_system, ['Lz', 'Lz'], [0, 1])
        - (1 / 4) * (operator(spin_system, ['L+', 'L-'], [0, 1]) + operator(spin_system, ['L-', 'L+'], [0, 1]))
    )
    test_close(
        'twospinist rank two zero projection',
        T20,
        T20_ref,
        1e-15,
        1e-15,
        'the two-spin rank-two zero-projection tensor follows the Clebsch-Gordan combination',
    )

    # Check Lindbladian rate calibration on a diagonal jump process
    # DIV: 8d6263fa4fac7ccef7a843
    rho = np.array([1, 1])
    rate = 2.75
    R = lindbladian(np.diag([1, 0]), np.diag([0, 1]), rho, rate)
    obs = np.real((rho.conj().T @ R @ rho) / (rho.conj().T @ rho))
    test_close(
        'lindbladian requested rate',
        obs,
        -rate,
        1e-12,
        1e-12,
        'lindbladian() rescales the generator to the requested decay rate of rho',
    )


def _ist_reconstruct(mult: int, states: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Reconstruct a matrix from irreducible spherical tensor coefficients.

    Parameters
    ----------
    mult : int
        Multiplicity of the spin whose tensor basis is used.

    states : numpy.ndarray
        Zero-based Spinach IST linear indices.

    coeffs : numpy.ndarray
        Coefficients with which the ISTs enter the linear combination.

    Returns
    -------
    numpy.ndarray
        The reconstructed mult x mult matrix.
    """

    # Build the complete IST basis for the requested multiplicity
    T = irr_sph_ten(mult)

    # Recombine Spinach IST indices into a matrix
    # DIV: 2bd9f8d805fdc32d826c3c
    A = np.zeros((mult, mult), dtype=complex)
    for n in range(states.size):
        A = A + coeffs[n] * _dense(T[states[n]])

    return A


def _bm_reconstruct(nlevels: int, states: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Reconstruct a matrix from bosonic monomial coefficients.

    Parameters
    ----------
    nlevels : int
        Number of levels of the truncated bosonic mode.

    states : numpy.ndarray
        Zero-based Spinach BM linear indices.

    coeffs : numpy.ndarray
        Coefficients with which the monomials enter the linear combination.

    Returns
    -------
    numpy.ndarray
        The reconstructed nlevels x nlevels matrix.
    """

    # Build the complete bosonic monomial basis for the requested truncation
    B = boson_mono(nlevels)

    # Recombine Spinach BM indices into a matrix
    # DIV: 2bd9f8d805fdc32d826c3c
    A = np.zeros((nlevels, nlevels), dtype=complex)
    for n in range(states.size):
        A = A + coeffs[n] * _dense(B[states[n]])

    return A


def _dense(matrix: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Bring a basis operator to a dense array.

    Parameters
    ----------
    matrix : numpy.ndarray or scipy sparse matrix
        A single basis operator.

    Returns
    -------
    numpy.ndarray
        The same operator as a dense array.
    """

    # Sparse operators densify before they join the dense accumulator
    if sps.issparse(matrix):
        return matrix.toarray()

    return np.asarray(matrix)
