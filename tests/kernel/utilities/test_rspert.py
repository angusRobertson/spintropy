"""Tests for kernel/utilities/rspert.py.

`rspert.m` requires H1 to be numeric and Hermitian, tested with MATLAB's
`ishermitian`: an exact test of the stored entries that takes a sparse H1
as it is. This file pins `rspert` to that check and to the algorithm:

  * a sparse Hermitian H1 is accepted and gives the answer of its dense
    form, to the last bit;
  * an asymmetry of one part in 1e12 is refused, dense or sparse, which a
    tolerance-based comparison would accept;
  * first-order energies are the diagonal of H1.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import rspert

ENERGIES = np.array([0.0, 1.0, 2.5])


def _perturbation():
    """A small Hermitian complex perturbation."""
    return 0.01 * np.array([[1.0, 2.0 - 1.0j, 0.5j], [2.0 + 1.0j, -1.0, 0.3], [-0.5j, 0.3, 0.7]])


@pytest.mark.parametrize('constructor', [sps.csr_matrix, sps.csc_matrix, sps.csr_array])
def test_a_sparse_hermitian_perturbation_is_accepted(constructor):
    H1 = _perturbation()
    Ep_dense, Vp_dense = rspert(ENERGIES, H1, 3)
    Ep_sparse, Vp_sparse = rspert(ENERGIES, constructor(H1), 3)
    assert np.array_equal(Ep_dense, Ep_sparse)
    assert np.array_equal(Vp_dense, Vp_sparse)


def test_first_order_energies_are_the_diagonal():
    H1 = _perturbation()
    Ep, _ = rspert(ENERGIES, H1, 1)
    assert np.allclose(Ep, ENERGIES + np.diag(H1).real)


@pytest.mark.parametrize('constructor', [np.array, sps.csr_matrix])
def test_an_asymmetry_of_one_part_in_1e12_is_refused(constructor):
    H1 = _perturbation()
    H1[0, 1] *= 1 + 1e-12
    with pytest.raises(ValueError, match='H1 must be a Hermitian matrix'):
        rspert(ENERGIES, constructor(H1), 2)


def test_a_non_square_perturbation_is_refused():
    with pytest.raises(ValueError, match='H1 must be a Hermitian matrix'):
        rspert(ENERGIES, np.ones((3, 2)), 2)
