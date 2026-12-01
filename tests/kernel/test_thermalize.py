"""Tests for kernel/thermalize.py: a 1-D rho_eq under the inhomogeneous master equation.

thermalize()'s _grumble takes a 1-D array as a column vector, and the body has to as
well: sps.kron makes a 1-D operand a row, and kron(U', R*rho_eq) then has the
wrong shape where the .m's N x N outer product stands.

Coverage: SCOPE31-PARTIAL. This pins the IME branch for 1-D and column states.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, thermalize

RATES = np.array([0.0, -1.0, -2.0, -3.0])
RHO_EQ = np.array([1.0, 0.1, 0.2, 0.3])

# What thermalize.m returned for R=diag(RATES) and the column RHO_EQ, MATLAB R2025b
# fmt: off
MATLAB_R = np.array([[0.0,  0.0,  0.0,  0.0],
                     [0.1, -1.0,  0.0,  0.0],
                     [0.4,  0.0, -2.0,  0.0],
                     [0.9,  0.0,  0.0, -3.0]])
# fmt: on


def one_proton(formalism='sphten-liouv'):
    """One proton: a four-dimensional Liouville space."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [1.0]}})
    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


def full(matrix) -> np.ndarray:
    """A dense array from a sparse or a dense one."""
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def test_a_1d_state_gives_the_matrix_of_the_dot_m():
    """Read as a row, the 1-D state would raise 'inconsistent shapes'."""

    relaxation_matrix = sps.diags(RATES, 0, format='csc')

    answer = thermalize(one_proton(), relaxation_matrix, None, None, RHO_EQ, 'IME')

    assert np.max(np.abs(full(answer) - MATLAB_R)) < 1e-14


def test_a_1d_state_with_a_dense_generator_gives_the_same_matrix():
    """With a dense R, a state read as a row would raise a numpy broadcast error at the same line."""

    answer = thermalize(one_proton(), np.diag(RATES), None, None, RHO_EQ, 'IME')

    assert np.max(np.abs(full(answer) - MATLAB_R)) < 1e-14


def test_a_column_state_still_gives_what_it_gave():
    """An input that has always worked: the column the .m takes."""

    relaxation_matrix = sps.diags(RATES, 0, format='csc')

    answer = thermalize(one_proton(), relaxation_matrix, None, None, RHO_EQ.reshape(-1, 1), 'IME')

    assert np.max(np.abs(full(answer) - MATLAB_R)) < 1e-14


def test_a_sparse_column_state_still_gives_what_it_gave():
    """An input that has always worked: a sparse column."""

    relaxation_matrix = sps.diags(RATES, 0, format='csc')
    rho_eq = sps.csc_matrix(RHO_EQ.reshape(-1, 1))

    answer = thermalize(one_proton(), relaxation_matrix, None, None, rho_eq, 'IME')

    assert np.max(np.abs(full(answer) - MATLAB_R)) < 1e-14


def test_the_callers_1d_state_is_not_reshaped_in_place():
    """MATLAB passes by value, so the caller's array keeps its shape."""

    relaxation_matrix = sps.diags(RATES, 0, format='csc')
    rho_eq = RHO_EQ.copy()

    thermalize(one_proton(), relaxation_matrix, None, None, rho_eq, 'IME')

    assert rho_eq.shape == (4,)


def test_a_stack_is_still_refused():
    """rho_eq must be a column vector: iscolumn in the .m. The grumble is not widened."""

    relaxation_matrix = sps.diags(RATES, 0, format='csc')
    stack = np.vstack([RHO_EQ, RHO_EQ]).T

    with pytest.raises(ValueError, match='column vector'):
        thermalize(one_proton(), relaxation_matrix, None, None, stack, 'IME')


def test_a_thermalized_generator_is_still_refused():
    """R that does not annihilate the unit state is refused, as in the .m."""

    with pytest.raises(ValueError, match='thermalized already'):
        thermalize(one_proton(), sps.eye(4, format='csc'), None, None, RHO_EQ, 'IME')


@pytest.mark.parametrize('rho_eq', [RHO_EQ, RHO_EQ.reshape(-1, 1), sps.csc_matrix(RHO_EQ.reshape(-1, 1))])
def test_a_dense_generator_comes_back_a_plain_array(rho_eq):
    """A dense array minus a csc_matrix is an np.matrix; thermalize.m's full minus sparse is a full matrix."""

    answer = thermalize(one_proton(), np.diag(RATES).astype(complex), None, None, rho_eq, 'IME')

    assert type(answer) is np.ndarray
    assert answer.dtype == np.complex128
    assert (answer * np.ones((4, 1))).shape == (4, 4)
    assert answer[0].shape == (4,)
    np.testing.assert_allclose(answer, MATLAB_R, rtol=0, atol=1e-14)


def test_the_dense_result_annihilates_the_state_it_was_thermalised_to_as_a_vector():
    """R_T rho_eq = R rho_eq - kron(U', R rho_eq) rho_eq = 0, because rho_eq[0] is one: no value of the .m is used."""

    answer = thermalize(one_proton(), np.diag(RATES), None, None, RHO_EQ, 'IME')

    product = answer @ RHO_EQ
    assert product.shape == (4,)
    np.testing.assert_allclose(product, np.zeros(4), rtol=0, atol=1e-14)


def test_a_generator_that_arrives_as_an_np_matrix_comes_back_a_plain_array():
    answer = thermalize(one_proton(), np.asmatrix(np.diag(RATES)), None, None, RHO_EQ.reshape(-1, 1), 'IME')

    assert type(answer) is np.ndarray
    np.testing.assert_allclose(answer, MATLAB_R, rtol=0, atol=1e-14)


def test_a_sparse_generator_stays_sparse():
    """An input that has always worked: sparse minus sparse."""

    answer = thermalize(one_proton(), sps.diags(RATES, 0, format='csc'), None, None, RHO_EQ, 'IME')

    assert sps.issparse(answer)
