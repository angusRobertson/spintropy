"""Tests for kernel/overloads/polyadic/nnz.py.

The reference answers are @polyadic/nnz.m's own, printed by MATLAB R2025b. The
.m calls nnz on each element, and on an opium that is the class's own method:
zero for a zero coefficient, one otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.nnz import nnz
from spintropy.kernel.overloads.polyadic.plus import plus


def test_a_zero_opium_core_counts_nothing():
    """nnz(polyadic({{opium(2,0),eye(3)}})) is 3."""
    assert nnz(Polyadic([[Opium(2, 0), np.eye(3)]])) == 3


def test_a_unit_opium_core_counts_one():
    """nnz(polyadic({{opium(2,1),eye(3)}})) is 4."""
    assert nnz(Polyadic([[Opium(2, 1), np.eye(3)]])) == 4


def test_a_scaled_opium_core_counts_one():
    """Any non-zero coefficient, as nnz(opium(4,2)) is 1."""
    assert nnz(Polyadic([[Opium(2, 3.5), np.eye(3)]])) == 4


def test_zero_opiums_count_nothing_in_the_prefix_and_the_suffix():
    """The prefix and suffix loops read each element the same way."""
    polyadic = Polyadic([[np.eye(3)]])
    polyadic.prefix = [Opium(3, 0)]
    polyadic.suffix = [Opium(3, 0), Opium(3, 1)]
    assert nnz(polyadic) == 3 + 0 + 0 + 1


def test_a_nested_polyadic_counts_its_zero_opium_too():
    """A polyadic core recurses into the same count."""
    assert nnz(Polyadic([[Polyadic([[Opium(2, 0), np.eye(2)]]), sps.eye(3, format='csc')]])) == 2 + 3


def test_a_polyadic_of_a_zero_opium_is_a_zero_summand():
    """plus(polyadic({{opium(4,0)}}),polyadic({{B}})) is the double B in the .m, in both orders, by its nnz shortcut.

    MATLAB's simplify collapses the surviving one-core polyadic to its matrix, which
    the zero term of the longer path would stop it doing.
    """
    summand = np.array([[1.0, 2.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 5.0]])
    for answer in (
        plus(Polyadic([[Opium(4, 0)]]), Polyadic([[summand]])),
        plus(Polyadic([[summand]]), Polyadic([[Opium(4, 0)]])),
    ):
        assert isinstance(answer, np.ndarray)
        np.testing.assert_array_equal(answer, summand)


def test_an_opium_scaled_to_zero_counts_nothing():
    """nnz(polyadic({{opium(2,1)*0,eye(3)}})) is 3: arithmetic is how a zero opium arises."""
    assert nnz(Polyadic([[Opium(2) * 0, np.eye(3)]])) == 3
    assert nnz(Polyadic([[0 * Opium(2), np.eye(3)]])) == 3


def test_matrix_and_scalar_elements_count_their_non_zeros():
    """The arms that always worked: dense, sparse and a scalar."""
    polyadic = Polyadic([[np.array([[1.0, 0.0], [0.0, 2.0]]), sps.csc_matrix(np.array([[0.0, 3.0], [0.0, 0.0]]))]])
    assert nnz(polyadic) == 3


SWAP = np.array([[0.0, 1.0], [1.0, 0.0]])


def test_a_sparse_matrix_scaled_to_zero_counts_nothing():
    """`nnz(polyadic({{sparse(SWAP)*0,eye(2)}}))` is 2, and with a prefix `sparse(eye(3))*0` beside `eye(3)` 3, in
    MATLAB R2025b, whose sparse matrices store no zeros. SciPy keeps the entries a zero scales."""
    zeroed_core = sps.csr_matrix(SWAP) * 0
    prefixed = Polyadic([[np.eye(3)]])
    prefixed.prefix = [sps.csr_matrix(np.eye(3)) * 0]

    assert zeroed_core.nnz == 2
    assert nnz(Polyadic([[zeroed_core, np.eye(2)]])) == 2
    assert nnz(prefixed) == 3


def test_a_stored_zero_and_cancelling_duplicates_are_not_counted():
    """MATLAB's `nnz` counts the non-zero elements: a stored zero is none, and two entries of one element count as
    their sum, here 1 - 1 = 0 beside a 2."""
    stored_zero = sps.csr_matrix((np.array([1.0, 2.0, 0.0]), np.array([1, 0, 1]), np.array([0, 2, 3])), shape=(2, 2))
    duplicates = sps.coo_matrix((np.array([1.0, -1.0, 2.0]), (np.array([0, 0, 1]), np.array([0, 0, 1]))), shape=(2, 2))

    assert nnz(Polyadic([[stored_zero]])) == 2
    assert nnz(Polyadic([[duplicates]])) == 1


def test_the_count_leaves_the_callers_sparse_matrix_as_it_was_stored():
    """SciPy's own count sorts and sums a matrix in place, and a later product's sums follow the stored order, so a
    matrix that is not in canonical form is counted on a copy: its indices and values keep their order."""
    unsorted = sps.csr_matrix((np.array([1.0, 2.0, 3.0]), np.array([1, 0, 1]), np.array([0, 2, 3])), shape=(2, 2))
    duplicates = sps.coo_matrix((np.array([1.0, -1.0, 2.0]), (np.array([0, 0, 1]), np.array([0, 0, 1]))), shape=(2, 2))

    assert nnz(Polyadic([[unsorted]])) == 3
    assert nnz(Polyadic([[duplicates]])) == 1

    assert unsorted.indices.tolist() == [1, 0, 1] and unsorted.data.tolist() == [1.0, 2.0, 3.0]
    assert duplicates.row.tolist() == [0, 0, 1] and duplicates.data.tolist() == [1.0, -1.0, 2.0]


SPARSE_FORMATS = ['csr', 'csc', 'coo', 'bsr', 'dia', 'lil']


def _stored_zeros(form, kind):
    """A new 3x3 matrix of one non-zero element in the named SciPy format, which stores it beside two entries that
    hold zero."""
    entries = sps.csr_matrix((np.array([0.0, 5.0, 0.0]), np.array([0, 1, 2]), np.array([0, 2, 2, 3])), shape=(3, 3))
    return getattr(sps, f'{form}_{kind}')(entries)


@pytest.mark.parametrize('kind', ['matrix', 'array'])
@pytest.mark.parametrize('form', SPARSE_FORMATS)
def test_a_sparse_core_of_any_format_counts_its_non_zero_elements(form, kind):
    """MATLAB's `nnz(X)` is the number of non-zero elements of X, the count of `nnz(full(X))` however X is stored. In
    every SciPy format the matrix of `_stored_zeros` stores two zeros beside its one non-zero element, so a polyadic
    of it beside eye(2) counts 1 + 2, and the caller's matrix keeps the entries it stores."""
    matrix = _stored_zeros(form, kind)
    stored = matrix.nnz

    count = nnz(Polyadic([[matrix, np.eye(2)]]))

    assert stored > 1
    assert count == np.count_nonzero(matrix.toarray()) + 2 == 3
    assert matrix.nnz == stored


@pytest.mark.parametrize('affix', ['prefix', 'suffix'])
@pytest.mark.parametrize('kind', ['matrix', 'array'])
@pytest.mark.parametrize('form', SPARSE_FORMATS + ['dok'])
def test_a_sparse_affix_of_any_format_counts_its_non_zero_elements(form, kind, affix):
    """The prefix and suffix loops of `nnz.m` count each element the same way: eye(3) and the matrix of
    `_stored_zeros` count 3 + 1, and the caller's matrix keeps the entries it stores."""
    matrix = _stored_zeros(form, kind)
    stored = matrix.nnz
    polyadic = Polyadic([[np.eye(3)]])
    setattr(polyadic, affix, [matrix])

    count = nnz(polyadic)

    assert stored > 1
    assert count == 3 + np.count_nonzero(matrix.toarray()) == 4
    assert matrix.nnz == stored


def test_a_diagonal_format_counts_no_stored_entry_that_falls_outside_the_matrix():
    """A DIA matrix stores each diagonal at the matrix's width, and an entry outside the matrix is no element of it:
    here 7.0 above the first row, beside the stored zero and the 3.0 of the first superdiagonal. MATLAB's `nnz`
    counts the one non-zero element, and the polyadic of it beside eye(2) counts 1 + 2."""
    padded = sps.dia_matrix((np.array([[7.0, 0.0, 3.0]]), np.array([1])), shape=(3, 3))

    assert np.array_equal(padded.toarray(), [[0.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    assert nnz(Polyadic([[padded, np.eye(2)]])) == 3


A23 = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def _implicit(matrix=A23):
    """An implicit core description that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def test_an_implicit_core_counts_one():
    """`nnz(small)` is 1 in MATLAB: an action cannot be counted, and is not zero."""
    assert nnz(Polyadic([[_implicit()]])) == 1


def test_an_implicit_core_counts_one_beside_matrices():
    """MATLAB's two-term example counts 12: one for the handle, and 4+2+5 for the three matrices."""
    polyadic = Polyadic(
        [
            [_implicit(), np.array([[1.0, 2.0], [3.0, 4.0]])],
            [np.array([[1, 1j], [2, 0]]), np.array([[1, 0, 2], [0, 3j, 1]])],
        ]
    )

    assert nnz(polyadic) == 12


def test_a_scalar_prefix_adds_the_count_of_its_opium():
    """`nnz(prefix(2i,small))` is 2 in MATLAB."""
    from spintropy.kernel.overloads.polyadic.prefix import prefix

    assert nnz(prefix(2j, Polyadic([[_implicit()]]))) == 2


def test_an_action_is_counted_without_being_read(monkeypatch):
    """The count of an implicit core is one by rule: the element counter is never handed the callable."""
    import spintropy.kernel.overloads.polyadic.nnz as nnz_module

    counted = []
    count_element = nnz_module._nnz_element

    def recording_count(obj):
        counted.append(obj)
        return count_element(obj)

    monkeypatch.setattr(nnz_module, '_nnz_element', recording_count)

    assert nnz(Polyadic([[_implicit(), np.eye(2)]])) == 3
    assert len(counted) == 1 and not callable(counted[0])
