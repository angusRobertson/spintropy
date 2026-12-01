"""Tests for kernel/states/unit_state.py.

unit_state.m builds the zeeman-liouv state as speye(dim), then rho(:), then
rho/norm(rho,2), all of it sparse. The expected digits and positions below are
what it returned in MATLAB R2025b. The last tests pin that unit_state never
densifies a dim^2 vector on the way, and that the result is the one the dense
construction gives, to the bit.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.states.unit_state import unit_state


def _system(formalism: str, mults: list | None = None, basis_size: int = 4) -> dict:
    """The fields that unit_state reads."""
    return {
        'bas': {'formalism': formalism, 'basis': np.zeros((basis_size, 2))},
        'comp': {'mults': np.asarray(mults if mults is not None else [2])},
    }


def test_the_zeeman_liouville_state_is_what_unit_state_m_returned():
    """For mults [2 3], MATLAB's 36 x 1 has 1/sqrt(6) at elements 1, 8, 15, 22, 29 and 36."""
    rho = unit_state(_system('zeeman-liouv', [2, 3]))
    assert sps.issparse(rho) and rho.shape == (36, 1)
    np.testing.assert_array_equal(rho.tocoo().row, [0, 7, 14, 21, 28, 35])
    np.testing.assert_array_equal(rho.data, np.full(6, 0.40824829046386307))


@pytest.mark.parametrize('mults', [[2], [2, 2], [2, 3], [3, 3], [2, 2, 2, 2], [4, 4, 4], [5, 3, 2, 2]])
def test_the_sparse_construction_is_the_dense_one_to_the_bit(mults):
    """Every stored value, position and pointer equals what stretching a dense unit matrix gives."""
    dim = int(np.prod(mults))
    stretched = np.eye(dim).flatten(order='F')
    expected = sps.csc_matrix((stretched / np.linalg.norm(stretched, 2)).reshape(-1, 1))

    rho = unit_state(_system('zeeman-liouv', mults))

    assert rho.format == 'csc' and rho.shape == expected.shape and rho.dtype == expected.dtype
    assert rho.data.tobytes() == expected.data.tobytes()
    np.testing.assert_array_equal(rho.indices, expected.indices)
    np.testing.assert_array_equal(rho.indptr, expected.indptr)


def test_the_zeeman_liouville_arm_never_allocates_the_stretched_vector():
    """At dim 2048 a dense dim^2 vector is 33.5 MB, and the sparse construction needs far less than 4 MB."""
    spin_system = _system('zeeman-liouv', [2] * 11)

    # The peak of everything the call allocates, numpy's data included
    tracemalloc.start()
    rho = unit_state(spin_system)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert rho.shape == (2048**2, 1)
    assert peak < 4 * 2**20


def test_the_spherical_tensor_state_is_unit_population_of_the_first_basis_state():
    """sparse(1,1,1,size(basis,1),1)."""
    rho = unit_state(_system('sphten-liouv', basis_size=16))
    assert sps.issparse(rho) and rho.shape == (16, 1)
    np.testing.assert_array_equal(rho.toarray().ravel(), np.eye(16)[0])


def test_the_hilbert_state_is_the_unit_matrix():
    """speye(prod(mults))."""
    rho = unit_state(_system('zeeman-hilb', [2, 3]))
    assert sps.issparse(rho)
    np.testing.assert_array_equal(rho.toarray(), np.eye(6))


def test_an_unknown_formalism_is_refused():
    """The otherwise arm of the .m's switch."""
    with pytest.raises(ValueError, match=r'^unknown formalism specification\.$'):
        unit_state(_system('hilbert'))


@pytest.mark.parametrize('spin_system', [{}, {'bas': {}}], ids=['no-bas', 'no-formalism'])
def test_a_system_without_a_formalism_is_refused(spin_system):
    """The grumble of unit_state.m."""
    with pytest.raises(ValueError, match=r'does not contain the required information'):
        unit_state(spin_system)


@pytest.mark.parametrize('mults', [[2], [2, 3], [3, 3, 2], [4, 5]])
def test_the_liouville_state_is_the_hilbert_state_stretched_and_normalised(mults):
    """vec(unit_state in Hilbert space)/sqrt(dim), whichever way the two arms build it."""
    dim = int(np.prod(mults))
    stretched = unit_state(_system('zeeman-liouv', mults)).toarray().reshape((dim, dim), order='F')
    hilbert = unit_state(_system('zeeman-hilb', mults)).toarray()
    np.testing.assert_allclose(stretched * np.sqrt(dim), hilbert, rtol=1e-15, atol=0)
    assert np.linalg.norm(stretched) == pytest.approx(1.0, rel=1e-15)


@pytest.mark.parametrize('mults', [[2] * 11, [2] * 16], ids=['dim-2048', 'dim-65536'])
def test_no_dense_copy_is_taken_and_positions_hold_past_32_bit_indices(monkeypatch, mults):
    """The diagonal of the unit matrix lands at every (dim+1)-th element, and dim**2 reaches 2**32 here."""

    def refuse_a_dense_copy(*_args, **_kwargs):
        raise AssertionError('the zeeman-liouv arm made a sparse matrix dense')

    monkeypatch.setattr(sps.csc_matrix, 'toarray', refuse_a_dense_copy)
    dim = int(np.prod(mults))

    rho = unit_state(_system('zeeman-liouv', mults)).tocoo()

    assert rho.shape == (dim**2, 1)
    np.testing.assert_array_equal(np.sort(rho.row.astype(np.int64)), np.arange(dim, dtype=np.int64) * (dim + 1))
    np.testing.assert_allclose(rho.data, np.full(dim, 1.0 / np.sqrt(dim)), rtol=1e-15, atol=0)
