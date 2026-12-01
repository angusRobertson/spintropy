"""Tests for kernel/orientation.py. SCOPE31-PARTIAL.

orientation.m's grumble asks only numel(euler_angles)==3, and euler_angles(1),
(2), (3) index linearly, so a row, a column and a 1x1x3 array are one input.
Indexing the caller's object along its first axis instead would raise
IndexError for a row, and ValueError in wigner's own check for a column or a
nested list.

Ground truth, measured with orientation.m on R2025b, on the Q below:
[0.1 0.2 0.3], [0.1;0.2;0.3] and reshape([0.1 0.2 0.3],1,1,3) give the same H,
of Frobenius norm 27506.5979114278, and [0.1 0.2] is refused with
'euler_angles must be a three-element real vector.'

This file pins that shape of the input and a rank-1 identity. It does not cover
the function's whole contract, so it is PARTIAL.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, hamiltonian, orientation
from spintropy.tests.lib.test_spin_system import test_spin_system

_MESSAGE = 'euler_angles must be a three-element real vector.'


def _dense(x: Any) -> np.ndarray:
    """A dense copy of a Hamiltonian, which is sparse or not as the basis it came from is."""

    return x.toarray() if sps.issparse(x) else np.asarray(x)


@pytest.fixture(scope='module')
def rotational_basis() -> list:
    """The rotational basis of a 1H-13C pair with anisotropic Zeeman terms."""

    sys = {'magnet': 14.1, 'isotopes': ['1H', '13C']}
    inter: dict[str, Any] = {'zeeman': {'matrix': [np.diag([1.0, 2.0, 4.0]), np.diag([3.0, 5.0, -8.0])]}}
    inter['coupling'] = {'scalar': [[None, 10.0], [None, 0.0]]}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = assume(test_spin_system(sys, inter, bas), 'labframe')
    _, Q = hamiltonian(spin_system, compute_aniso=True)
    return Q


@pytest.mark.parametrize(
    'angles',
    [
        np.array([[0.1, 0.2, 0.3]]),
        np.array([[0.1], [0.2], [0.3]]),
        np.array([[[0.1, 0.2, 0.3]]]),
        [[0.1, 0.2, 0.3]],
        [[0.1], [0.2], [0.3]],
    ],
    ids=['row', 'column', '1x1x3', 'nested-row', 'nested-column'],
)
def test_every_orientation_of_the_vector_gives_the_flat_answer(rotational_basis, angles):
    """MATLAB's linear indexing reads each of them as the same three angles."""

    reference = _dense(orientation(rotational_basis, [0.1, 0.2, 0.3]))
    np.testing.assert_array_equal(_dense(orientation(rotational_basis, angles)), reference)


def test_the_answer_has_the_norm_matlab_measured(rotational_basis):
    """The Frobenius norm the .m printed for the row and the column alike."""

    H_row = orientation(rotational_basis, np.array([[0.1, 0.2, 0.3]]))
    assert np.linalg.norm(_dense(H_row), 'fro') == pytest.approx(27506.5979114278, rel=1e-10)


def test_a_rank_one_identity_for_a_column():
    """The centre element of the rank-1 Wigner matrix is cos(beta), so a Q holding only that term gives cos(beta)*A."""

    A = sps.csc_matrix(np.array([[1.0, 2.0], [2.0, -3.0]]))
    empty = sps.csc_matrix((2, 2))
    Q = [[[A if (k, m) == (1, 1) else empty for m in range(3)] for k in range(3)]]
    expected = np.cos(0.7) * A.toarray()
    for angles in (np.array([[0.4], [0.7], [-1.1]]), np.array([[0.4, 0.7, -1.1]]), [0.4, 0.7, -1.1]):
        np.testing.assert_allclose(orientation(Q, angles).toarray(), expected, rtol=0, atol=1e-14)


def test_what_worked_before_gives_what_it_gave(rotational_basis):
    """A list, a tuple and a flat array keep the one answer."""

    reference = _dense(orientation(rotational_basis, [0.1, 0.2, 0.3]))
    for angles in ((0.1, 0.2, 0.3), np.array([0.1, 0.2, 0.3])):
        np.testing.assert_array_equal(_dense(orientation(rotational_basis, angles)), reference)


def test_the_callers_angles_are_left_as_they_were(rotational_basis):
    """MATLAB passes arrays by value."""

    column = np.array([[0.1], [0.2], [0.3]])
    orientation(rotational_basis, column)
    assert column.shape == (3, 1)
    np.testing.assert_array_equal(column, np.array([[0.1], [0.2], [0.3]]))


@pytest.mark.parametrize(
    'angles',
    [[0.1, 0.2], np.ones((2, 2)), np.array([0.1, 0.2, 0.3], dtype=complex), 0.1],
    ids=['two', 'four', 'complex', 'one'],
)
def test_grumble_refuses_what_matlab_refuses(angles):
    """The .m refuses [0.1 0.2] with this message, as measured."""

    with pytest.raises(ValueError) as caught:
        orientation([], angles)
    assert str(caught.value) == _MESSAGE


def test_grumble_refuses_a_q_that_is_not_a_list():
    """The first clause of the .m's check."""

    not_a_list: Any = {}
    with pytest.raises(ValueError, match='Q parameter must be a list'):
        orientation(not_a_list, [0.1, 0.2, 0.3])
