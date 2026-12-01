"""Parity tests for kernel/operators/weyl.py.

Ground truth is MATLAB R2025b, `weyl(4)` printed element for element.

The single thing most likely to be wrong in this file is the `spdiags`
truncation convention: MATLAB is handed a length-`nlevels` column for each
ladder operator and drops the LAST element for the subdiagonal and the FIRST
for the superdiagonal, so `sqrt(0:(nlevels-1))`'s leading zero never reaches
the matrix. `scipy.sparse.diags` has no such rule. A body that transcribed the
two MATLAB columns literally would put a zero in the top-right corner of the
annihilation operator and lose `sqrt(nlevels-1)` from the bottom-right — a
truncated-mode operator that still looks plausible. TestLadderElements pins
both corners.

Coverage: SCOPE31-PARTIAL — pins the element values, the four commutation
relations including the edge-state defect, the dtype and the grumble.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import weyl

# Values printed by MATLAB R2025b for weyl(4); sqrt(1), sqrt(2), sqrt(3)
LADDER_4 = [1.0, 1.4142135623730951, 1.7320508075688772]


class TestLadderElements:
    """The ladder diagonals, against the MATLAB print-out."""

    def test_creation_subdiagonal(self):
        c = weyl(4)['c'].toarray()
        assert np.allclose([c[n + 1, n] for n in range(3)], LADDER_4, rtol=0, atol=1e-15)

    def test_annihilation_superdiagonal(self):
        a = weyl(4)['a'].toarray()
        assert np.allclose([a[n, n + 1] for n in range(3)], LADDER_4, rtol=0, atol=1e-15)

    def test_annihilation_does_not_start_with_the_discarded_zero(self):
        # MATLAB feeds spdiags sqrt(0:nlevels-1) and d=+1 discards the head.
        # A literal transcription would leave a[0,1] == 0 and lose sqrt(3).
        a = weyl(4)['a'].toarray()
        assert a[0, 1] == pytest.approx(1.0)
        assert a[2, 3] == pytest.approx(np.sqrt(3.0))

    def test_creation_does_not_keep_the_discarded_tail(self):
        # MATLAB feeds spdiags sqrt(1:nlevels) and d=-1 discards the tail,
        # so sqrt(4) must appear nowhere in the creation operator.
        c = weyl(4)['c'].toarray()
        assert not np.any(np.isclose(np.abs(c), 2.0))

    def test_number_operator_diagonal(self):
        n = weyl(4)['n'].toarray()
        assert np.allclose(np.diag(n), [0.0, 1.0, 2.0, 3.0], rtol=0, atol=1e-15)

    def test_unit_operator(self):
        assert np.allclose(weyl(5)['u'].toarray(), np.eye(5))

    def test_only_the_ladder_diagonals_are_populated(self):
        c = weyl(5)['c'].toarray()
        a = weyl(5)['a'].toarray()
        assert np.count_nonzero(c) == 4
        assert np.count_nonzero(a) == 4


class TestCommutationRelations:
    """The header's normalisation promises, including the one that fails."""

    @pytest.mark.parametrize('nlevels', [2, 3, 5, 8])
    def test_creation_times_annihilation_is_the_number_operator(self, nlevels):
        w = weyl(nlevels)
        lhs = (w['c'] @ w['a']).toarray()
        assert np.allclose(lhs, w['n'].toarray(), rtol=0, atol=1e-14)

    @pytest.mark.parametrize('nlevels', [2, 3, 5, 8])
    def test_number_commutator_with_creation(self, nlevels):
        w = weyl(nlevels)
        comm = (w['n'] @ w['c'] - w['c'] @ w['n']).toarray()
        assert np.allclose(comm, w['c'].toarray(), rtol=0, atol=1e-14)

    @pytest.mark.parametrize('nlevels', [2, 3, 5, 8])
    def test_number_commutator_with_annihilation(self, nlevels):
        w = weyl(nlevels)
        comm = (w['n'] @ w['a'] - w['a'] @ w['n']).toarray()
        assert np.allclose(comm, -w['a'].toarray(), rtol=0, atol=1e-14)

    @pytest.mark.parametrize('nlevels', [2, 3, 5, 8])
    def test_ladder_commutator_is_unity_except_at_the_edge(self, nlevels):
        # [A.a, A.c] == A.u apart from the top state, where the truncation
        # forces (1 - nlevels). Upstream says so and it is unavoidable.
        w = weyl(nlevels)
        comm = (w['a'] @ w['c'] - w['c'] @ w['a']).toarray()
        expected = np.eye(nlevels, dtype=complex)
        expected[nlevels - 1, nlevels - 1] = 1 - nlevels
        assert np.allclose(comm, expected, rtol=0, atol=1e-13)


class TestContainer:
    """Shape, keys, sparsity and dtype."""

    def test_all_four_keys_present(self):
        assert set(weyl(3)) == {'u', 'c', 'a', 'n'}

    @pytest.mark.parametrize('key', ['u', 'c', 'a', 'n'])
    def test_every_operator_is_sparse_and_complex(self, key):
        # isreal(weyl(4).c) is 0 in MATLAB: the container is complex even
        # though every stored value has a zero imaginary part.
        operator = weyl(4)[key]
        assert sps.issparse(operator)
        assert np.iscomplexobj(operator.toarray())

    @pytest.mark.parametrize('nlevels', [1, 2, 7])
    def test_shape_follows_nlevels(self, nlevels):
        for operator in weyl(nlevels).values():
            assert operator.shape == (nlevels, nlevels)

    def test_single_level_mode_has_empty_ladders(self):
        # A one-level ladder has nowhere to climb: MATLAB's spdiags puts a
        # length-zero diagonal into a 1x1 matrix.
        w = weyl(1)
        assert w['c'].toarray()[0, 0] == 0
        assert w['a'].toarray()[0, 0] == 0
        assert w['n'].toarray()[0, 0] == 0
        assert w['u'].toarray()[0, 0] == 1


class TestGrumble:
    """Rejections, matching weyl.m's grumble."""

    @pytest.mark.parametrize('bad', [0, -1, 2.5, 'three', None, [3], np.array([3, 4]), np.array([[1, 2], [3, 4]])])
    def test_rejected(self, bad):
        with pytest.raises(ValueError, match='nlevels must be a positive real integer'):
            weyl(bad)

    @pytest.mark.parametrize('bad', [float('inf'), -float('inf'), float('nan'), np.float64('inf'), np.float64('nan')])
    def test_non_finite_rejected(self, bad):
        # mod(Inf,1) and mod(NaN,1) are both NaN in MATLAB, so R2025b answers weyl(Inf) and
        # weyl(NaN) with 'nlevels must be a positive real integer.'; without an explicit
        # finiteness test, int() would raise CPython's OverflowError or ValueError instead
        with pytest.raises(ValueError, match='nlevels must be a positive real integer'):
            weyl(bad)

    def test_complex_typed_level_count_rejected(self):
        # isreal is a property of the TYPE in MATLAB, so complex(4,0) is not
        # real and weyl(complex(4,0)) errors there even though the value is 4.
        with pytest.raises(ValueError, match='nlevels must be a positive real integer'):
            weyl(np.array([4 + 0j]))

    def test_float_valued_integer_is_accepted(self):
        # MATLAB has no integer literal type: mod(nlevels,1)~=0 is a VALUE
        # check, so 3.0 is a positive integer as far as weyl.m is concerned.
        assert weyl(3.0)['n'].shape == (3, 3)

    def test_numpy_integer_is_accepted(self):
        assert weyl(np.int64(4))['n'].shape == (4, 4)


class TestScalarIsNumelOne:
    """MATLAB's isscalar is numel(x)==1, so a 1x1 array is a legal scalar."""

    @pytest.mark.parametrize('one_by_one', [np.array([4]), np.array([[4]]), np.array(4), np.array([4.0])])
    def test_size_one_array_builds_the_same_operators(self, one_by_one):
        # R2025b: weyl([4]) returns a 4x4. The coerced value has to reach the
        # BODY, not merely pass the grumble -- a size-one array left in place
        # would broadcast into the diagonal builders instead of sizing them.
        w = weyl(one_by_one)
        assert w['u'].shape == (4, 4)
        assert np.allclose(w['n'].toarray(), np.diag([0.0, 1.0, 2.0, 3.0]), rtol=0, atol=1e-15)
        assert np.allclose(w['c'].toarray(), weyl(4)['c'].toarray(), rtol=0, atol=1e-15)
        assert np.allclose(w['a'].toarray(), weyl(4)['a'].toarray(), rtol=0, atol=1e-15)
