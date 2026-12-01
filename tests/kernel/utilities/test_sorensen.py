"""Tests for kernel/utilities/sorensen.py.

`sorensen.m` requires both operands to be Hermitian, tested with MATLAB's
`ishermitian`: an exact test of the stored entries that takes a sparse
operand as it is. This file pins `sorensen` to that check:

  * an asymmetry of one part in 1e12 is refused in either operand, dense or
    sparse, which a tolerance-based comparison would accept;
  * the check does not densify a sparse operand;
  * the bound itself, against a closed form: for commuting diagonal
    operands it is the dot product of the sorted eigenvalues over the
    trace of the squared target.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.utilities.sorensen as sorensen_module
from spintropy import sorensen

MESSAGE = 'the inputs must be Hermitian matrices of the same size'


def test_the_bound_of_diagonal_operands_matches_the_closed_form():
    rho_init = np.diag([1.0, 0.0, -1.0])
    rho_targ = np.diag([0.5, 2.0, 0.0])
    expected = np.dot([-1.0, 0.0, 1.0], [0.0, 0.5, 2.0]) / (0.25 + 4.0)
    assert sorensen(rho_init, rho_targ) == pytest.approx(expected)
    assert sorensen(sps.csc_matrix(rho_init), sps.csc_matrix(rho_targ)) == pytest.approx(expected)


@pytest.mark.parametrize('constructor', [np.array, sps.csc_matrix])
@pytest.mark.parametrize('which', [0, 1])
def test_an_asymmetry_of_one_part_in_1e12_is_refused(constructor, which):
    operands = [np.array([[1.0, 0.5j], [-0.5j, 0.0]]), np.array([[0.0, 1.0], [1.0, 2.0]], dtype=complex)]
    operands[which][0, 1] *= 1 + 1e-12
    with pytest.raises(ValueError, match=MESSAGE):
        sorensen(constructor(operands[0]), constructor(operands[1]))


def test_the_check_does_not_densify_a_sparse_operand(monkeypatch):
    def forbidden(self, *args, **kwargs):
        raise AssertionError('the check densified a sparse operand')

    monkeypatch.setattr(sps.csc_matrix, 'toarray', forbidden)
    rho_init = sps.csc_matrix(np.diag([1.0, -1.0]))
    rho_targ = sps.csc_matrix(np.diag([2.0, 0.0]))
    sorensen_module._grumble(rho_init, rho_targ)


def test_shape_refusals_are_kept():
    with pytest.raises(ValueError, match=MESSAGE):
        sorensen(np.eye(2), np.eye(3))
    with pytest.raises(ValueError, match=MESSAGE):
        sorensen(np.ones((2, 3)), np.ones((2, 3)))
