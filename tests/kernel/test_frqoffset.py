"""Tests for kernel/frqoffset.py: the offset terms it adds, and the type of what it returns.

A dense array plus a scipy csc_matrix is an np.matrix, whose `*`, ravel and row
indexing differ from an array's. frqoffset.m's full plus sparse is an ordinary full
matrix, so a dense H comes back a plain array.

The dense values were measured with frqoffset.m, MATLAB R2025b.

Coverage: SCOPE31-PARTIAL. This pins the addition and the returned type on both branches.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, frqoffset, liquid

# What frqoffset.m returned for H=eye(4) and a 100 Hz offset on one proton, in sphten-liouv
MATLAB_DIAGONAL = np.array([1.0, 629.3185307179587, 1.0, -627.3185307179586])


def one_proton() -> dict:
    """One proton in sphten-liouv: a four-dimensional Liouville space."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [1.0]}})
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


@pytest.mark.parametrize(
    'parameters',
    [
        pytest.param({'spins': ['1H'], 'offset': [100.0]}, id='each spin once'),
        pytest.param({'spins': ['1H', '1H'], 'offset': [100.0, 100.0]}, id='two channels on one spin'),
    ],
)
def test_a_dense_hamiltonian_comes_back_a_plain_array_with_the_values_of_the_dot_m(parameters):
    answer = frqoffset(one_proton(), np.eye(4, dtype=complex), parameters)

    assert type(answer) is np.ndarray
    assert answer.dtype == np.complex128
    np.testing.assert_allclose(answer, np.diag(MATLAB_DIAGONAL), rtol=0, atol=1e-12)


def test_a_dense_result_multiplies_element_by_element_as_an_array_does():
    answer = frqoffset(one_proton(), np.eye(4, dtype=complex), {'spins': ['1H'], 'offset': [100.0]})

    assert (answer * np.ones(4)).shape == (4, 4)
    assert answer.ravel().shape == (16,)


def test_an_np_matrix_given_comes_back_a_plain_array():
    """The .m has no such type: its full matrix is an array here, with no offset applied too."""

    answer = frqoffset(one_proton(), np.asmatrix(np.eye(4, dtype=complex)), {'spins': ['1H'], 'offset': [0.0]})

    assert type(answer) is np.ndarray
    np.testing.assert_array_equal(answer, np.eye(4))


def test_a_sparse_hamiltonian_stays_sparse_with_the_values_of_the_dense_one():
    """An input that has always worked: sparse plus sparse."""

    hamiltonian = sps.eye(4, format='csc', dtype=complex)

    answer = frqoffset(one_proton(), hamiltonian, {'spins': ['1H'], 'offset': [100.0]})

    assert type(answer) is sps.csc_matrix
    np.testing.assert_allclose(answer.toarray(), np.diag(MATLAB_DIAGONAL), rtol=0, atol=1e-12)


def test_a_dense_hamiltonian_under_a_zero_offset_is_handed_back_as_it_came():
    """An input that has always worked: the .m's loop runs over the nonzero offsets, and here there are none."""

    hamiltonian = np.eye(4, dtype=complex)

    answer = frqoffset(one_proton(), hamiltonian, {'spins': ['1H'], 'offset': [0.0]})

    assert answer is hamiltonian


@pytest.mark.parametrize(
    'parameters',
    [
        pytest.param({'spins': ['1H'], 'offset': [100.0]}, id='each spin once'),
        pytest.param({'spins': ['1H', '1H'], 'offset': [100.0, 100.0]}, id='two channels on one spin'),
    ],
)
def test_the_term_added_to_a_dense_hamiltonian_has_the_spectrum_of_a_commutator_with_lz(parameters):
    """The commutation superoperator of a spin-1/2 Lz has eigenvalues -1, 0, 0, 1, whatever the basis calls them."""

    hamiltonian = np.diag([3.0, 1.0, -2.0, 5.0]).astype(complex)

    answer = frqoffset(one_proton(), hamiltonian, parameters)

    # A row or a matrix product would not take this vector and give this shape back
    assert (answer @ np.ones(4)).shape == (4,)
    assert (answer * np.ones(4)).shape == (4, 4)
    added_term = answer - hamiltonian
    assert type(added_term) is np.ndarray
    expected = 2 * np.pi * 100.0 * np.array([-1.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(np.linalg.eigvalsh(added_term), expected, rtol=0, atol=1e-10)


def test_the_pulse_sequence_of_liquid_receives_a_plain_array_when_the_hamiltonian_is_dense():
    """The path the corpus runs: hamiltonian keeps a small system dense, and liquid hands it to frqoffset."""

    received = {}

    def pulse_sequence(spin_system, parameters, H, R, K):
        received['H'] = H

    spin_system = one_proton()
    liquid(spin_system, pulse_sequence, {'spins': ['1H'], 'offset': [100.0]}, 'nmr')

    assert type(received['H']) is np.ndarray
    assert received['H'].shape == (4, 4)


def test_different_offsets_on_one_spin_are_refused():
    with pytest.raises(ValueError, match='must be the same'):
        frqoffset(one_proton(), np.eye(4), {'spins': ['1H', '1H'], 'offset': [100.0, 200.0]})
