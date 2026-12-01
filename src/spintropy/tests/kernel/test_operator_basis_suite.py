"""
Tests operator-basis construction and expansion helpers. Syntax:

    test_operator_basis_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks single-spin tensor bases, bosonic bases, central
transitions, Stevens operators, single-transition matrices, expansion
helpers, and sparse preallocation dimensions.

Translated from test_operator_basis_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import (
    bos2ist,
    boson_mono,
    boson_ortho,
    centrans,
    comm,
    ct2ist,
    enlev2bm,
    enlev2ist,
    hdot,
    irr_sph_ten,
    lin2kq,
    mprealloc,
    oper2bm,
    oper2ist,
    operator,
    pauli,
    sin_tran,
    stevens,
    twospinist,
    weyl,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_operator_basis_suite():
    """operator-basis helpers must satisfy their defining algebra and reconstruct expanded operators."""

    # Irreducible spherical tensors obey [Lz,T(k,m)]=m*T(k,m)
    mult = 3
    L = pauli(mult)
    T = irr_sph_ten(mult, 2)
    projections = list(range(2, -3, -1))
    for n in range(len(T)):
        test_close(
            f'irr_sph_ten commutation m={projections[n]}',
            comm(L['z'], T[n]),
            projections[n] * T[n],
            1e-13,
            1e-13,
            'irreducible spherical tensors are eigenoperators of commutation with Lz',
        )
    Tall = irr_sph_ten(mult)
    test_close(
        'irr_sph_ten all ranks count',
        len(Tall),
        mult**2,
        0,
        0,
        'a spin with multiplicity m has m^2 single-spin irreducible tensor operators',
    )

    # Stevens rank-one zero-projection operator is Lz
    test_close(
        'stevens rank-one z',
        stevens(3, 1, 0),
        L['z'],
        1e-14,
        1e-14,
        'the rank-one q=0 Stevens operator is the angular momentum z operator',
    )

    # Weyl boson operators obey their defining number-operator commutators
    W = weyl(4)
    test_close(
        'weyl c*a=n',
        W['c'] @ W['a'],
        W['n'],
        1e-14,
        1e-14,
        'creation followed by annihilation gives the population number operator in the truncated basis',
    )
    test_close(
        'weyl number creation commutator',
        comm(W['n'], W['c']),
        W['c'],
        1e-14,
        1e-14,
        'the creation operator raises the number eigenvalue by one',
    )
    test_close(
        'weyl number annihilation commutator',
        comm(W['n'], W['a']),
        -W['a'],
        1e-14,
        1e-14,
        'the annihilation operator lowers the number eigenvalue by one',
    )

    # Bosonic monomials and orthogonalised monomials must have documented structure
    B = boson_mono(3)
    test_close(
        'boson_mono identity',
        B[0],
        sps.eye(3, format='csc'),
        1e-14,
        1e-14,
        'the first bosonic monomial is C^0 A^0, the unit operator',
    )
    test_close(
        'boson_mono creation',
        B[1],
        weyl(3)['c'],
        1e-14,
        1e-14,
        'serpentine state 2 corresponds to C^1 A^0, the creation operator',
    )
    Bo = boson_ortho(3)
    max_overlap = 0.0

    # Largest Hilbert-Schmidt overlap over all distinct monomial pairs
    # DIV: 813e27aaaccbea6d9533cb
    for n in range(len(Bo)):
        for k in range(n):
            max_overlap = np.fmax(max_overlap, np.abs(hdot(Bo[n], Bo[k])))
    test_close(
        'boson_ortho off-diagonal overlaps',
        max_overlap,
        0,
        1e-12,
        1e-12,
        'Gram-Schmidt bosonic monomials have zero Hilbert-Schmidt mutual overlap',
    )

    # Single-transition operators follow serpentine indexing exactly
    ST = sin_tran(3)
    for n in range(1, 10):
        row, col = lin2kq(3, n, 1)

        # Reduce the size-one outputs to plain integers
        row = int(np.asarray(row).item())
        col = int(np.asarray(col).item())
        test_close(
            f'sin_tran element {n}',
            ST[n - 1],
            sps.csc_matrix(([1.0], ([row - 1], [col - 1])), shape=(3, 3)),
            1e-14,
            1e-14,
            'single-transition matrices contain exactly one non-zero element at the serpentine location',
        )

    # Central-transition operators act only on the central two Zeeman levels
    CTz = centrans(4, 'z')
    CTp = centrans(4, '+')
    test_close(
        'centrans z',
        CTz,
        sps.csc_matrix(([0.5, -0.5], ([1, 2], [1, 2])), shape=(4, 4)),
        1e-14,
        1e-14,
        'central-transition z operator has spin-half populations on the middle two levels',
    )
    test_close(
        'centrans plus',
        CTp,
        sps.csc_matrix(([1.0], ([1], [2])), shape=(4, 4)),
        1e-14,
        1e-14,
        'central-transition raising operator connects only the middle transition',
    )

    # IST and bosonic expansion helpers must reconstruct their source operators
    A = np.array([[1, 2j], [-3, 4]])
    states, coeffs = oper2ist(A)
    test_close(
        'oper2ist reconstruction',
        _ist_reconstruct(2, states, coeffs),
        A,
        1e-13,
        1e-13,
        'irreducible spherical tensor expansion must reconstruct the original matrix',
    )
    states, coeffs = ct2ist(4, 'z')
    test_close(
        'ct2ist reconstruction',
        _ist_reconstruct(4, states, coeffs),
        centrans(4, 'z'),
        1e-13,
        1e-13,
        'central-transition IST expansion must reconstruct the central-transition operator',
    )
    states, coeffs = enlev2ist(3, 2, 'S')
    P = np.zeros((3, 3))
    P[1, 1] = 1
    test_close(
        'enlev2ist spin projector',
        _ist_reconstruct(3, states, coeffs),
        P,
        1e-13,
        1e-13,
        'spin energy-level IST expansion must reconstruct the requested projector',
    )
    states, coeffs = bos2ist('CA', 3)
    test_close(
        'bos2ist creation-annihilation',
        _ist_reconstruct(3, states, coeffs),
        weyl(3)['c'] @ weyl(3)['a'],
        1e-13,
        1e-13,
        'bos2ist must expand the requested creation/annihilation product',
    )
    states, coeffs = oper2bm(P)
    test_close(
        'oper2bm reconstruction',
        _bm_reconstruct(3, states, coeffs),
        P,
        1e-13,
        1e-13,
        'bosonic monomial expansion must reconstruct the original matrix',
    )
    states, coeffs = enlev2bm(3, 2)
    test_close(
        'enlev2bm projector',
        _bm_reconstruct(3, states, coeffs),
        P,
        1e-13,
        1e-13,
        'bosonic energy-level expansion must reconstruct the requested projector',
    )

    # Two-spin IST and sparse preallocation dimensions must match the active basis
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    # DIV: 209d22b0becb1740003930
    T20 = twospinist(spin_system, 0, 1, [2, 0], 'comm')
    T20_ref = np.sqrt(2 / 3) * (
        operator(spin_system, ['Lz', 'Lz'], [0, 1])
        - (operator(spin_system, ['L+', 'L-'], [0, 1]) + operator(spin_system, ['L-', 'L+'], [0, 1])) / 4
    )
    test_close(
        'twospinist rank two zero',
        T20,
        T20_ref,
        1e-14,
        1e-14,
        'two-spin rank-2 zero-projection IST follows its documented Cartesian product expression',
    )
    Apre = mprealloc(spin_system, 2)
    # DIV: 6f1977adfcb0ee29354204
    test_close(
        'mprealloc zeeman-hilb size',
        np.array(Apre.shape),
        np.array([4, 4]),
        0,
        0,
        'Hilbert-space preallocation dimension is the product of spin multiplicities',
    )
    bas['formalism'] = 'zeeman-liouv'
    spin_system = test_spin_system(sys, inter, bas)
    Apre = mprealloc(spin_system, 2)
    test_close(
        'mprealloc zeeman-liouv size',
        np.array(Apre.shape),
        np.array([16, 16]),
        0,
        0,
        'Zeeman-Liouville preallocation dimension is the square of the Hilbert dimension',
    )


def _ist_reconstruct(mult: int, states: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Reconstruct a matrix from IST coefficients.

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

    # Spherical tensor basis of the requested multiplicity
    T = irr_sph_ten(mult)

    # Accumulate the linear combination, complex from the start
    # DIV: 35bbbdffe166c71cca247c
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

    # Bosonic monomial basis of the requested level count
    B = boson_mono(nlevels)

    # Accumulate the linear combination, complex from the start
    # DIV: 2c0cb56b12ab22c3ea12b9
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
