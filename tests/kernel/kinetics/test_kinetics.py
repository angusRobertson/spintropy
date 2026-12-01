"""Tests for kernel/kinetics/kinetics.py.

Target: src/spintropy/kernel/kinetics/kinetics.py

`kinetics.m` finds its reactions and its fluxes with `find`, which returns only
what is nonzero. A MATLAB sparse matrix cannot hold a zero at all, and a scipy one
can, so the claims pinned here are:

- **A stored zero is no reaction and no flux.** It does not reach the basis
  topology guard or the formalism guards, and the answer is the zero superoperator
  MATLAB returns for `sparse(1,2,0,2,2)`. Measured in MATLAB R2025b: a three-proton
  sphten-liouv system with parts `{1,[2 3]}` gives a 64x64 K with no nonzeros, and a
  1H-13C zeeman-liouv system gives a 16x16 one.
- **A real rate between the same parts is still refused**, by the same guard and
  with the same message, as MATLAB refuses it.
- **A sparse matrix with stored zeros, a sparse matrix without them and the dense
  matrix give one K**, which is the identity that does not depend on how the
  code under test reads the `.m`.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, kinetics


def _spin_system(isotopes, formalism, parts):
    """A system built with no chemistry, with its parts then set by hand, as a direct kinetics() call may."""
    spin_system = create({'magnet': 14.1, 'isotopes': list(isotopes), 'output': 'hush'}, {})
    spin_system = basis(spin_system, {'formalism': formalism, 'approximation': 'none'})
    spin_system['chem']['parts'] = parts
    return spin_system


def _stored_zero(row, col, shape=(2, 2)):
    """A sparse matrix holding one explicit zero, which MATLAB's sparse cannot hold."""
    return sps.csr_matrix((np.array([0.0]), (np.array([row]), np.array([col]))), shape=shape)


def test_a_stored_zero_rate_does_not_reach_the_topology_guard():
    spin_system = _spin_system(['1H', '1H', '1H'], 'sphten-liouv', [[0], [1, 2]])
    spin_system['chem']['rates'] = _stored_zero(0, 1)

    K = kinetics(spin_system)

    assert K.shape == (64, 64)
    assert K.nnz == 0


def test_a_real_rate_between_those_parts_is_still_refused():
    spin_system = _spin_system(['1H', '1H', '1H'], 'sphten-liouv', [[0], [1, 2]])
    spin_system['chem']['rates'] = sps.csr_matrix((np.array([1.0]), (np.array([0]), np.array([1]))), shape=(2, 2))

    with pytest.raises(ValueError, match='different topologies or basis sets'):
        kinetics(spin_system)


def test_a_stored_zero_rate_does_not_reach_the_formalism_guard():
    spin_system = _spin_system(['1H', '13C'], 'zeeman-liouv', [[0], [1]])
    spin_system['chem']['rates'] = _stored_zero(0, 1)

    K = kinetics(spin_system)

    assert K.shape == (16, 16)
    assert K.nnz == 0


def test_a_real_rate_in_the_wrong_formalism_is_still_refused():
    spin_system = _spin_system(['1H', '13C'], 'zeeman-liouv', [[0], [1]])
    spin_system['chem']['rates'] = sps.csr_matrix((np.array([1.0]), (np.array([0]), np.array([1]))), shape=(2, 2))

    with pytest.raises(ValueError, match='only available for sphten-liouv'):
        kinetics(spin_system)


def test_a_stored_zero_flux_does_not_reach_the_formalism_guard():
    spin_system = _spin_system(['1H', '13C'], 'zeeman-liouv', [[0], [1]])
    spin_system['chem']['flux_rate'] = _stored_zero(0, 1)

    K = kinetics(spin_system)

    assert K.shape == (16, 16)
    assert K.nnz == 0


def test_a_stored_zero_flux_does_not_reach_the_flux_type_check():
    spin_system = _spin_system(['1H', '1H'], 'sphten-liouv', [[0, 1]])
    spin_system['chem']['flux_rate'] = _stored_zero(0, 1)
    spin_system['chem']['flux_type'] = 'not a flux type'

    assert kinetics(spin_system).nnz == 0


def test_stored_zeros_change_nothing_about_real_rates():
    rates = np.array([[-1.0, 0.0], [1.0, 0.0]])
    inter = {'chem': {'parts': [[0], [1]], 'rates': rates, 'concs': [1.0, 1.0]}}
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush'}, inter)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})

    spin_system['chem']['rates'] = rates
    from_dense = kinetics(spin_system)
    assert from_dense.nnz > 0

    spin_system['chem']['rates'] = sps.csr_matrix(rates)
    from_sparse = kinetics(spin_system)

    # The same rates, with a zero stored in both of the slots they leave over
    spin_system['chem']['rates'] = sps.csr_matrix(
        (np.array([-1.0, 0.0, 1.0, 0.0]), ([0, 0, 1, 1], [0, 1, 0, 1])), shape=(2, 2)
    )
    assert spin_system['chem']['rates'].nnz == 4
    from_stored_zeros = kinetics(spin_system)

    np.testing.assert_array_equal(from_dense.toarray(), from_sparse.toarray())
    np.testing.assert_array_equal(from_dense.toarray(), from_stored_zeros.toarray())


def test_a_stored_zero_beside_a_real_flux_changes_nothing():
    spin_system = _spin_system(['1H', '1H'], 'sphten-liouv', [[0, 1]])
    spin_system['chem']['flux_type'] = 'intermolecular'

    spin_system['chem']['flux_rate'] = np.array([[0.0, 3.0], [0.0, 0.0]])
    from_dense = kinetics(spin_system)
    assert from_dense.nnz > 0

    spin_system['chem']['flux_rate'] = sps.csr_matrix(
        (np.array([3.0, 0.0]), (np.array([0, 1]), np.array([1, 0]))), shape=(2, 2)
    )
    from_stored_zero = kinetics(spin_system)

    np.testing.assert_array_equal(from_dense.toarray(), from_stored_zero.toarray())


def test_no_chemistry_gives_the_zero_superoperator():
    spin_system = _spin_system(['1H', '1H'], 'sphten-liouv', [[0, 1]])

    K = kinetics(spin_system)

    assert K.shape == (16, 16)
    assert K.nnz == 0
