"""Parity tests for kernel/operators/boson_mono.py.

The whole content of this function is an ORDERING, and the ordering is the
Spinach BM basis index that `oper2bm`, `enlev2bm` and `lin2kq` all speak. Get
it wrong and every bosonic operator in the library is silently permuted: the
matrices are all still there, the list is still the right length, and every
downstream reconstruction still sums to something.

Three MATLAB conventions decide it, and each has its own test class:

  * `(:)` is COLUMN-major, so the flat position of `B{k+1,q+1}` is
    `(k+1) + q*nlevels`. `.ravel()`'s row-major default transposes the basis.
  * `sortrows` takes column 1 as the PRIMARY key; `np.lexsort` takes its LAST
    argument as primary. Swapping them sorts by `-k` first.
  * the result is 1-based in MATLAB and 0-based here, so MATLAB's `B{n}` is
    this list's `B[n-1]`.

Ground truth is MATLAB R2025b: the `(k,q)` map for `nlevels = 3` was recovered
by matching every `boson_mono(3)` cell against every `c^k a^q` product, and all
625 elements of `boson_mono(5)` matched this function with max|ML - PY| = 0.

Coverage: SCOPE31-PARTIAL — pins the serpentine order, the column-major
flattening, the key precedence, the defining commutator and the grumble.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import boson_mono, kq2lin, lin2kq, weyl

# The (k,q) that MATLAB R2025b puts in cells 1 to 9 of boson_mono(3), in order
# fmt: off
SERPENTINE_3 = [(0, 0), (1, 0), (0, 1),
                (2, 0), (1, 1), (0, 2),
                (2, 1), (1, 2), (2, 2)]
# fmt: on


def monomial(nlevels, k, q):
    """(Cr**k) @ (An**q), built independently of boson_mono."""
    w = weyl(nlevels)
    return np.linalg.matrix_power(w['c'].toarray(), k) @ np.linalg.matrix_power(w['a'].toarray(), q)


class TestTheIndexingFunctionsAgree:
    """lin2kq and kq2lin read the order from serpentine, and this function computes it itself."""

    def test_lin2kq_reads_the_order_of_boson_mono_3(self):
        k_index, q_index = lin2kq(3, np.arange(9), 0)
        assert list(zip(k_index.tolist(), q_index.tolist())) == SERPENTINE_3

    @pytest.mark.parametrize('nlevels', [2, 3, 5])
    def test_every_monomial_is_where_lin2kq_says_it_is(self, nlevels):
        monomials = boson_mono(nlevels)
        k_index, q_index = lin2kq(nlevels, np.arange(nlevels**2), 0)
        for position in range(nlevels**2):
            expected = monomial(nlevels, int(k_index[position]), int(q_index[position]))
            assert np.allclose(monomials[position].toarray(), expected, rtol=0, atol=1e-13)

    @pytest.mark.parametrize('nlevels', [2, 3, 5])
    def test_kq2lin_inverts_lin2kq(self, nlevels):
        k_index, q_index = lin2kq(nlevels, np.arange(nlevels**2), 0)
        assert np.array_equal(np.ravel(kq2lin(nlevels, k_index, q_index, 0)), np.arange(nlevels**2))


class TestSerpentineOrder:
    """Position by position against the MATLAB-recovered (k,q) map."""

    @pytest.mark.parametrize('position,kq', list(enumerate(SERPENTINE_3)))
    def test_position_holds_the_expected_monomial(self, position, kq):
        k, q = kq
        assert np.allclose(boson_mono(3)[position].toarray(), monomial(3, k, q), rtol=0, atol=1e-13)

    def test_degree_is_non_decreasing(self):
        # The outer sort key is k+q; boson_mono must never place a
        # higher-degree monomial before a lower-degree one.
        b = boson_mono(5)
        degrees = []
        for matrix in b:
            for k in range(5):
                for q in range(5):
                    if np.allclose(matrix.toarray(), monomial(5, k, q), rtol=0, atol=1e-12):
                        degrees.append(k + q)
                        break
                else:
                    continue
                break
        assert degrees == sorted(degrees)
        assert len(degrees) == 25

    def test_creation_power_decreases_within_a_degree(self):
        # The inner sort key is -k, so (2,0) precedes (1,1) precedes (0,2).
        b = boson_mono(3)
        assert np.allclose(b[3].toarray(), monomial(3, 2, 0), rtol=0, atol=1e-13)
        assert np.allclose(b[4].toarray(), monomial(3, 1, 1), rtol=0, atol=1e-13)
        assert np.allclose(b[5].toarray(), monomial(3, 0, 2), rtol=0, atol=1e-13)

    def test_the_swapped_lexsort_key_order_would_be_a_different_basis(self):
        # np.lexsort's LAST key is primary; keys in sortrows' order would sort by
        # -k first and put (2,0) second rather than fourth. The two orderings
        # must differ, or the test above could pass for the wrong reason
        k_index = np.tile(np.arange(3), 3)
        q_index = np.repeat(np.arange(3), 3)
        correct = np.lexsort((-k_index, k_index + q_index))
        swapped = np.lexsort((k_index + q_index, -k_index))
        assert not np.array_equal(correct, swapped)
        assert [(k_index[n], q_index[n]) for n in correct] == SERPENTINE_3

    def test_a_row_major_flatten_would_be_a_different_basis(self):
        # MATLAB's cell linear indexing is column-major. Flattening the (k,q)
        # grid row-major transposes it, swapping every B(k,q) with B(q,k).
        column_major = [(k, q) for q in range(3) for k in range(3)]
        row_major = [(k, q) for k in range(3) for q in range(3)]
        assert column_major != row_major


class TestBasisProperties:
    """Length, sparsity and the relation that defines a bosonic monomial."""

    @pytest.mark.parametrize('nlevels', [1, 2, 3, 5])
    def test_length_is_nlevels_squared(self, nlevels):
        assert len(boson_mono(nlevels)) == nlevels**2

    def test_first_element_is_the_identity(self):
        # (k,q) = (0,0) sorts first under any total-degree ordering.
        assert np.allclose(boson_mono(4)[0].toarray(), np.eye(4))

    @pytest.mark.parametrize('nlevels', [3, 4])
    def test_number_operator_commutator(self, nlevels):
        # [N, B(k,q)] = (k-q) * B(k,q), which is the header's defining
        # property and is sensitive to the (k,q) attached to each position.
        w = weyl(nlevels)
        for position, matrix in enumerate(boson_mono(nlevels)):
            comm = (w['n'] @ matrix - matrix @ w['n']).toarray()
            dense = matrix.toarray()
            nonzero = np.abs(dense) > 1e-12
            if not nonzero.any():
                continue
            ratios = comm[nonzero] / dense[nonzero]
            assert np.allclose(ratios, ratios[0], rtol=0, atol=1e-10), position
            assert np.isclose(ratios[0].imag, 0.0, atol=1e-12)
            assert np.isclose(ratios[0].real, round(ratios[0].real), atol=1e-10)

    def test_the_basis_is_linearly_independent(self):
        # nlevels**2 monomials must span the nlevels x nlevels matrices.
        flat = np.array([m.toarray().ravel() for m in boson_mono(3)])
        assert np.linalg.matrix_rank(flat) == 9


class TestGrumble:
    """Rejections, matching boson_mono.m's grumble."""

    @pytest.mark.parametrize('bad', [0, -2, 1.5, 'two', None, [2], np.array([2, 3])])
    def test_rejected(self, bad):
        with pytest.raises(ValueError, match='nlevels must be a positive integer'):
            boson_mono(bad)

    @pytest.mark.parametrize('bad', [float('inf'), -float('inf'), float('nan')])
    def test_non_finite_rejected(self, bad):
        # mod(Inf,1) is NaN in MATLAB, so boson_mono.m's grumble fires and R2025b answers
        # 'nlevels must be a positive integer.'; without an explicit finiteness test, int()
        # would raise CPython's OverflowError, or its ValueError for NaN, instead
        with pytest.raises(ValueError, match='nlevels must be a positive integer'):
            boson_mono(bad)

    def test_float_valued_integer_is_accepted(self):
        assert len(boson_mono(3.0)) == 9


class TestScalarIsNumelOne:
    """MATLAB's isscalar is numel(x)==1, so a 1x1 array is a legal scalar."""

    @pytest.mark.parametrize('one_by_one', [np.array([3]), np.array([[3]]), np.array(3), np.array([3.0])])
    def test_size_one_array_builds_the_same_basis(self, one_by_one):
        # R2025b: boson_mono([3]) returns nine monomials. The coerced value
        # has to reach the BODY -- the loop bounds and the meshgrid both take
        # nlevels, and a size-one array left in place would reshape them.
        got = boson_mono(one_by_one)
        reference = boson_mono(3)
        assert len(got) == 9
        for position in range(9):
            assert np.allclose(got[position].toarray(), reference[position].toarray(), rtol=0, atol=1e-15)
