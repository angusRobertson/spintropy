"""
Tests elementary operator generators in kernel/operators. Syntax:

    test_operator_elementary_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks analytic commutation relations, indexing conventions,
and small explicit matrices for low-level operator constructors.

Translated from test_operator_elementary_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import boson_mono, boson_ortho, centrans, irr_sph_ten, pauli, sin_tran, stevens, weyl
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_operator_elementary_suite():
    """low-level operator constructors must satisfy their defining algebraic identities."""

    # Check spin-one angular momentum commutation and ladder definitions
    S = pauli(3)
    test_close(
        'pauli [Sx,Sy]',
        S['x'] @ S['y'] - S['y'] @ S['x'],
        1j * S['z'],
        1e-14,
        1e-14,
        'angular momentum components obey [Sx,Sy]=i Sz',
    )
    test_close(
        'pauli ladder definitions', S['p'], S['x'] + 1j * S['y'], 1e-15, 1e-15, 'the raising operator is Sx+i Sy'
    )
    test_close(
        'pauli unit',
        S['u'],
        sps.eye(3, format='csc'),
        1e-15,
        1e-15,
        'the unit operator is the identity matrix in the spin space',
    )

    # Check finite-truncation Weyl algebra away from the unavoidable edge state
    W = weyl(4)
    test_close(
        'weyl number identity',
        W['c'] @ W['a'],
        W['n'],
        1e-14,
        1e-14,
        'creation followed by annihilation gives the population number operator',
    )
    test_close(
        'weyl creation commutator',
        W['n'] @ W['c'] - W['c'] @ W['n'],
        W['c'],
        1e-14,
        1e-14,
        'creation raises boson population by one quantum',
    )
    test_close(
        'weyl annihilation commutator',
        W['n'] @ W['a'] - W['a'] @ W['n'],
        -W['a'],
        1e-14,
        1e-14,
        'annihilation lowers boson population by one quantum',
    )

    # Check bosonic monomial serpentine indexing
    # DIV: 489d839778ecee593a012e
    B = boson_mono(3)
    test_close('boson_mono identity', B[0], W['u'][0:3, 0:3], 1e-15, 1e-15, 'the first bosonic monomial is C^0 A^0')
    test_close(
        'boson_mono creation', B[1], weyl(3)['c'], 1e-15, 1e-15, 'serpentine index two is the creation operator C'
    )
    test_close(
        'boson_mono annihilation',
        B[2],
        weyl(3)['a'],
        1e-15,
        1e-15,
        'serpentine index three is the annihilation operator A',
    )

    # Check Gram-Schmidt orthogonality without imposing normalisation
    B = boson_ortho(3)
    # DIV: 3fd04c95fe8bb68dfd7b97
    gram = np.zeros((len(B), len(B)), dtype=complex)
    for n in range(len(B)):
        for k in range(len(B)):
            gram[n, k] = np.trace((B[n].conj().T @ B[k]).toarray())
    test_close(
        'boson_ortho off-diagonal Gram',
        gram - np.diag(np.diag(gram)),
        np.zeros(gram.shape),
        1e-12,
        1e-12,
        'orthogonalised bosonic monomials have zero Hilbert-Schmidt overlap',
    )

    # Check single-transition basis indexing from the documented 4x4 map
    A = sin_tran(4)
    ref = sps.csc_matrix(([1.0], ([0], [3])), shape=(4, 4))
    test_close(
        'sin_tran index ten', A[9], ref, 1e-15, 1e-15, 'serpentine index ten is the (1,4) single-transition matrix'
    )
    ref = sps.csc_matrix(([1.0], ([3], [0])), shape=(4, 4))
    test_close(
        'sin_tran index seven', A[6], ref, 1e-15, 1e-15, 'serpentine index seven is the (4,1) single-transition matrix'
    )

    # Check central-transition operators embedded in a spin-3/2 manifold
    # DIV: 2c4f227bd6735902fd08e3
    ct_z = sps.lil_matrix((4, 4))
    ct_z[1, 1] = 0.5
    ct_z[2, 2] = -0.5
    ct_p = sps.lil_matrix((4, 4))
    ct_p[1, 2] = 1
    ct_m = sps.lil_matrix((4, 4))
    ct_m[2, 1] = 1
    test_close(
        'centrans z',
        centrans(4, 'z'),
        ct_z.astype(complex),
        1e-15,
        1e-15,
        'central-transition Sz acts only on the middle Zeeman doublet',
    )
    test_close(
        'centrans plus',
        centrans(4, '+'),
        ct_p.astype(complex),
        1e-15,
        1e-15,
        'central-transition raising maps the lower central state to the upper one',
    )
    test_close(
        'centrans minus',
        centrans(4, '-'),
        ct_m.astype(complex),
        1e-15,
        1e-15,
        'central-transition lowering maps the upper central state to the lower one',
    )

    # Check irreducible spherical tensor projection quantum numbers
    T = irr_sph_ten(3, 2)
    proj = [2, 1, 0, -1, -2]
    L = pauli(3)
    for n in range(len(T)):
        test_close(
            f'IST projection m={proj[n]}',
            L['z'] @ T[n] - T[n] @ L['z'],
            proj[n] * T[n],
            1e-12,
            1e-12,
            'irreducible spherical tensors obey [Lz,T(k,m)]=m T(k,m)',
        )

    # Check the simplest Stevens operator and Hermiticity of observable components
    test_close(
        'stevens rank zero',
        stevens(3, 0, 0),
        sps.eye(3, format='csc'),
        1e-15,
        1e-15,
        'the rank-zero Stevens operator is the unit operator',
    )
    S_pos = stevens(3, 2, +1)
    S_neg = stevens(3, 2, -1)
    test_close(
        'stevens positive-q Hermiticity',
        S_pos,
        S_pos.conj().T,
        1e-14,
        1e-14,
        'positive-q Stevens components are Hermitian observables',
    )
    test_close(
        'stevens negative-q Hermiticity',
        S_neg,
        S_neg.conj().T,
        1e-14,
        1e-14,
        'negative-q Stevens components are Hermitian observables',
    )
