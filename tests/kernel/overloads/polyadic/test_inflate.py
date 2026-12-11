"""Tests for kernel/overloads/polyadic/inflate.py.

Target: src/spintropy/kernel/overloads/polyadic/inflate.py

`@polyadic/inflate.m` sizes the sparse sum from the **core** dimensions,

    nrows=prod(cellfun(@(x)size(x,1),p.cores{1}));
    ncols=prod(cellfun(@(x)size(x,2),p.cores{1}));

and multiplies by the prefixes and suffixes afterwards. Sized with
`@polyadic/size`, the **outer** dimensions, a non-square prefix or suffix would
raise. MATLAB R2025b, one probe, with the matrices below:

    inflate(suffix(prefix(left,p),right))                 -> 5x4, full, FIRST_ROW below, equal to left*kk*right
    inflate(suffix(prefix(pre,p),suf))                    -> 8x7, full, equal to pre*kk*suf
    inflate(suffix(prefix(sparse(left),p),sparse(right))) -> 5x4, sparse, equal to left*kk*right
    inflate(prefix(left,p))                               -> 5x6, equal to left*kk
    inflate(suffix(p,right))                              -> 6x4, equal to kk*right

The dense product with the factors opened, `kk`, is the independent check.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.inflate import inflate
from spintropy.kernel.overloads.polyadic.mtimes import mtimes as polyadic_mtimes
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix

A = np.array([[1.0, 2.0], [3.0, 4.0]])
C = np.array([[0.0, 1.0], [1.0, 1.0]])
B = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [4.0, 0.0, 5.0]])
D = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
KK = np.kron(A, B) + np.kron(C, D)

# The MATLAB probe's reshape(1:n,m,k), which fills by column
LEFT = np.arange(1.0, 31.0).reshape(5, 6, order='F')
RIGHT = np.arange(1.0, 25.0).reshape(6, 4, order='F')
PRE = np.arange(1.0, 49.0).reshape(8, 6, order='F')
SUF = np.arange(1.0, 43.0).reshape(6, 7, order='F')

MATLAB_5X4 = np.array(
    [
        [11448.0, 29250.0, 47052.0, 64854.0],
        [12086.0, 30860.0, 49634.0, 68408.0],
        [12724.0, 32470.0, 52216.0, 71962.0],
        [13362.0, 34080.0, 54798.0, 75516.0],
        [14000.0, 35690.0, 57380.0, 79070.0],
    ]
)


def _polyadic():
    """A fresh two-term polyadic, kron(A,B) + kron(C,D), 6 x 6."""

    return Polyadic([[A, B], [C, D]])


def test_an_outer_shape_smaller_than_the_core_gives_matlabs_answer():
    """The 5x6 prefix and 6x4 suffix: scipy would refuse the core indices of an outer-sized sum."""

    answer = inflate(suffix(prefix(LEFT, _polyadic()), RIGHT))
    assert answer.shape == (5, 4)
    assert not sps.issparse(answer)
    assert np.array_equal(np.asarray(answer), MATLAB_5X4)
    assert np.array_equal(np.asarray(answer), LEFT @ KK @ RIGHT)


def test_an_outer_shape_larger_than_the_core_gives_the_product():
    """The 8x6 prefix and 6x7 suffix: an outer-sized sum pads the core, and the product mismatches."""

    answer = inflate(suffix(prefix(PRE, _polyadic()), SUF))
    assert answer.shape == (8, 7)
    assert not sps.issparse(answer)
    assert np.array_equal(np.asarray(answer), PRE @ KK @ SUF)


def test_sparse_affixes_keep_the_answer_sparse():
    """Sparse prefix and suffix, as the docstring promises."""

    answer = inflate(suffix(prefix(sps.csc_matrix(LEFT), _polyadic()), sps.csc_matrix(RIGHT)))
    assert sps.issparse(answer)
    assert answer.shape == (5, 4)
    assert np.array_equal(answer.toarray(), LEFT @ KK @ RIGHT)


@pytest.mark.parametrize(
    'build, reference',
    [
        (lambda: prefix(LEFT, _polyadic()), LEFT @ KK),
        (lambda: suffix(_polyadic(), RIGHT), KK @ RIGHT),
        (lambda: prefix(sps.csc_matrix(LEFT), _polyadic()), LEFT @ KK),
        (lambda: suffix(_polyadic(), sps.csc_matrix(RIGHT)), KK @ RIGHT),
    ],
)
def test_one_affix_alone_changes_one_dimension(build, reference):
    """A prefix alone changes the rows, and a suffix alone the columns."""

    answer = inflate(build())
    answer = answer.toarray() if sps.issparse(answer) else np.asarray(answer)
    assert answer.shape == reference.shape
    assert np.array_equal(answer, reference)


def test_two_prefixes_and_two_suffixes():
    """The chain: the core sum is sized by neither end."""

    outer_left = np.arange(1.0, 16.0).reshape(3, 5, order='F')
    outer_right = np.arange(1.0, 13.0).reshape(4, 3, order='F')
    answer = inflate(suffix(suffix(prefix(outer_left, prefix(LEFT, _polyadic())), RIGHT), outer_right))
    assert answer.shape == (3, 3)
    assert np.array_equal(np.asarray(answer), outer_left @ LEFT @ KK @ RIGHT @ outer_right)


def test_a_zero_sum_under_an_affix_has_the_core_shape():
    """The empty arm: `sparse([],[],[],nrows,ncols)` is sized from the cores as well."""

    answer = inflate(suffix(prefix(LEFT, Polyadic([[np.zeros((2, 2)), B]])), RIGHT))
    assert answer.shape == (5, 4)
    assert np.array_equal(np.asarray(answer), np.zeros((5, 4)))


def test_an_unaffixed_polyadic_is_what_it_was():
    """A working input: sparse, with the value of the opened product."""

    answer = inflate(_polyadic())
    assert sps.issparse(answer)
    assert answer.shape == (6, 6)
    assert np.array_equal(answer.toarray(), KK)


def test_a_square_affix_is_what_it_was():
    """A working input: square affixes never told the two sizes apart."""

    square = np.arange(1.0, 37.0).reshape(6, 6, order='F')
    answer = inflate(suffix(prefix(square, _polyadic()), square))
    assert answer.shape == (6, 6)
    assert np.array_equal(np.asarray(answer), square @ KK @ square)


def test_an_opium_core_alone_is_what_it_was():
    """A working input: an opium's size is its dimension."""

    answer = inflate(Polyadic([[Opium(2, 3), B]]))
    assert np.array_equal(answer.toarray(), np.kron(3 * np.eye(2), B))


def test_an_opium_core_under_a_non_square_prefix():
    """The opium's dimension enters the core size that the sum is built with."""

    answer = inflate(prefix(LEFT, Polyadic([[Opium(2, 3), B]])))
    assert np.array_equal(np.asarray(answer), LEFT @ np.kron(3 * np.eye(2), B))


def test_a_nested_polyadic_core_is_sized_after_it_is_inflated():
    """A nested core with an affix of its own contributes its outer shape."""

    nested = prefix(np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]), Polyadic([[B]]))
    answer = inflate(Polyadic([[A, nested]]))
    reference = np.kron(A, np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]) @ B)
    assert answer.shape == reference.shape
    assert np.array_equal(answer.toarray(), reference)


def test_a_plain_matrix_comes_back_sparse():
    """Working inputs: inflate()'s early return for what is not a polyadic."""

    assert sps.issparse(inflate(A))
    assert np.array_equal(inflate(A).toarray(), A)
    sparse_input = sps.csc_matrix(A)
    assert inflate(sparse_input) is sparse_input


@pytest.mark.parametrize('multiplier', [1.0, np.float64(1.0)], ids=['python', 'numpy'])
def test_a_number_among_the_cores_inflates_with_square_affixes(multiplier):
    """A NumPy number has the shape (), and must size as the number it is: MATLAB's answer is M*3*M."""
    square = np.arange(1.0, 17.0).reshape(4, 4, order='F')
    polyadic = Polyadic([[3.0, np.eye(4)]])
    polyadic.prefix = [square.copy()]
    polyadic.suffix = [square.copy()]
    answer = inflate(polyadic_mtimes(polyadic, multiplier))
    answer = answer.toarray() if sps.issparse(answer) else np.asarray(answer)
    assert np.array_equal(answer, square @ (3.0 * np.eye(4)) @ square)


class TestTheCallersPolyadic:
    """inflate.m works on its own copy of the object, so the caller's keeps its nested polyadics."""

    @staticmethod
    def _nested():
        inner = Polyadic([[np.array([[1.0, 2.0], [3.0, 4.0]]), np.eye(2)]])
        return inner, Polyadic([[inner, np.array([[0.0, 1.0], [1.0, 0.0]])]])

    def test_a_nested_core_stays_nested_and_gives_the_kronecker_product(self):
        inner, nested = self._nested()
        answer = inflate(nested)
        assert nested.cores[0][0] is inner
        expected = np.kron(np.kron([[1.0, 2.0], [3.0, 4.0]], np.eye(2)), [[0.0, 1.0], [1.0, 0.0]])
        np.testing.assert_array_equal(answer.toarray(), expected)

    def test_the_method_leaves_the_object_as_the_function_does(self):
        inner, nested = self._nested()
        nested.inflate()
        assert nested.cores[0][0] is inner

    def test_a_nested_prefix_and_suffix_stay_nested(self):
        outer = Polyadic([[np.eye(2), np.eye(2)]])
        nested_prefix = Polyadic([[np.eye(2), 2.0 * np.eye(2)]])
        nested_suffix = Polyadic([[np.eye(2), 3.0 * np.eye(2)]])
        outer.prefix = [nested_prefix]
        outer.suffix = [nested_suffix]
        answer = inflate(outer)
        answer = answer.toarray() if sps.issparse(answer) else np.asarray(answer)
        assert outer.prefix[0] is nested_prefix
        assert outer.suffix[0] is nested_suffix
        np.testing.assert_array_equal(answer, 6.0 * np.eye(4))

    def test_two_levels_of_nesting_all_survive_and_a_second_inflate_agrees(self):
        """The recursion works on copies at every depth, and the same object inflates to the same matrix twice."""
        innermost = Polyadic([[np.array([[1.0, 2.0], [3.0, 4.0]])]])
        middle = Polyadic([[innermost, np.eye(2)]])
        outer = Polyadic([[middle, np.array([[0.0, 1.0], [1.0, 0.0]])]])
        first = inflate(outer)
        assert outer.cores[0][0] is middle
        assert middle.cores[0][0] is innermost
        second = inflate(outer)
        np.testing.assert_array_equal(first.toarray(), second.toarray())


A23 = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def _implicit(matrix=A23):
    """An implicit core description that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def test_an_implicit_core_cannot_be_materialised():
    """`inflate(small)`, as MATLAB refused it."""
    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        inflate(Polyadic([[_implicit()]]))


def test_a_nested_implicit_core_is_refused():
    """A nested polyadic is inflated by the same function, as a core and as an affix."""
    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        inflate(Polyadic([[A, Polyadic([[_implicit()]])]]))

    outer = Polyadic([[np.eye(3)]])
    outer.prefix = [Polyadic([[_implicit()]])]
    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        inflate(outer)


def test_a_scalar_prefix_of_a_one_by_one_polyadic_inflates_to_a_sparse_matrix():
    """`inflate(prefix(2,polyadic({{3}})))` is a sparse 6 in MATLAB: the opium the product leaves is materialised."""
    from spintropy.kernel.overloads.polyadic.prefix import prefix

    left = inflate(prefix(2, Polyadic([[np.array([[3.0]])]])))

    assert sps.issparse(left)
    assert left.shape == (1, 1)
    assert left.toarray()[0, 0] == 6.0


def test_a_scalar_suffix_of_a_one_by_one_polyadic_inflates_to_a_sparse_matrix():
    """`inflate(suffix(polyadic({{3}}),2))` is a sparse 6 in MATLAB."""
    from spintropy.kernel.overloads.polyadic.suffix import suffix

    right = inflate(suffix(Polyadic([[np.array([[3.0]])]]), 2))

    assert sps.issparse(right)
    assert right.toarray()[0, 0] == 6.0


def test_an_opium_prefix_of_a_matrix_polyadic_stays_sparse():
    """`inflate(prefix(opium(2,3),polyadic({{[1 2;3 4]}})))` is sparse, three times the matrix, in MATLAB."""
    from spintropy.kernel.overloads.polyadic.prefix import prefix

    answer = inflate(prefix(Opium(2, 3), Polyadic([[A]])))

    assert sps.issparse(answer)
    assert np.array_equal(answer.toarray(), 3 * A)


@pytest.mark.parametrize('side', ['prefix', 'suffix'])
def test_an_opium_left_by_an_affix_product_is_materialised(side):
    """An opium of dimension 3 set beside a 1x1 core, past the checks of `prefix` and `suffix`: the product of the
    opium with the one-element sum is an opium, and `inflate` hands it back as the sparse matrix it stands for.
    MATLAB R2025b gives a 3x3 sparse 6*I on either side."""
    polyadic = Polyadic([[np.array([[3.0]])]])
    setattr(polyadic, side, [Opium(3, 2)])

    answer = inflate(polyadic)

    assert sps.issparse(answer)
    assert np.array_equal(answer.toarray(), 6 * np.eye(3))
