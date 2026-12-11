"""Tests for kernel/overloads/polyadic/mtimes.py.

Target: src/spintropy/kernel/overloads/polyadic/mtimes.py

`mtimes.m` tries its branches in a fixed order: a scalar, a sparse matrix and a
full matrix on the left, then the same three on the right, then two polyadics,
and it refuses anything else. Each test below takes one branch and checks the
product against the matrix it must equal. That matrix is opened with NumPy
alone, from the operands' Kronecker cores, prefixes and suffixes (`_dense`),
never through the package's own `full`, so a fault shared by the overloads cannot
cancel out.

Every matrix is complex with small integer parts, so every product is exact in
floating point whatever the order of the sums, and each check is an equality.
`_gaussian_integers` builds them from a formula that MATLAB spells
`(mod(K,7)-3)+1i*(mod(K,5)-2)` with `K=reshape(offset:offset+rows*cols-1,rows,cols)`.

The full-matrix-on-the-left branch computes `A*B` as `(B'*A')'`. The inner
product, a polyadic times a full matrix, comes back from the
full-matrix-on-the-right branch as a full matrix (`C=full(C)`), so the outer
`ctranspose` is MATLAB's built-in conjugate transpose. Applying the polyadic
`ctranspose` there instead would raise `AttributeError: 'numpy.ndarray' object
has no attribute 'cores'` on every full matrix times a polyadic.

Three tests of that branch compare with no product computed here. `pre*p` of
`polyadic_test_2.m`, reduced to a 3x4 matrix times a two-term polyadic of 2x2
and 2x1 cores with a sparse core in its second term, must give the 3x2 matrix
multiplied out by hand. The unit matrix on the left must give back the
polyadic's own 4x2 matrix, also multiplied out by hand, and the product must be
linear over the complex numbers in its left factor. MATLAB R2025b returned
exactly those two matrices for `pre*p` and `eye(4)*p` on the same inputs, and
`(alpha*pre)*p` equal to `alpha*(pre*p)`.
An outer conjugate transpose that keeps only its transposition fails all three
tests, one that keeps only its conjugation or is left out returns the wrong
shape, and transposing the matrix without conjugating it on the way in fails
the first and the third.

MATLAB R2026a, as recorded in `test_polyadic.py` beside this file, returns a
double equal to the dense product for a full matrix times a polyadic:

    P=polyadic({{A2,B2}}); M=reshape(1:16,4,4);
    R1=M*P;  class(R1)  ->  double     norm(full(R1)-M*kron(A2,B2),1)  ->  0

MATLAB R2025b was run on this file's matrices, built there with the formula
above. For fourteen of the products below, at least one through each branch
that returns one, MATLAB's result equalled the dense product exactly (a
1-norm error of 0), `M*P` came back real, and `mtimes`'s products equalled
MATLAB's element for element.

The core terms of a large polyadic times a full matrix are computed in threads
(`DIV: 09aa831aed66d3bdcedea3`). The classes at the end of the file hold that
path to the serial loop's bytes and to the exact dense product, and hold its
gate and its four guarantees:

- every condition of the gate sends its product to the serial loop: one term,
  a factor that is not an array, a SciPy matrix or an opium (a nested
  polyadic, a device array, a number), too little work, `SPINTROPY_SERIAL=1`,
  a pool worker, one CPU, and another threaded product already running. Each
  test of a condition was run against a copy of the module with that
  condition deleted, and failed there;
- at most four terms are in flight, the next one only once the oldest has been
  added, and the terms are added in their order whatever order they finish in;
- dense factor products run one at a time (`KEEP: 861442b466bb525cd18bcb`);
- each worker runs its BLAS at the calling thread's width
  (`KEEP: 9e2721f24500849c65e273`). A dense complex product's bits depend on
  the BLAS width on some builds, OpenBLAS's among them, and the test of this
  skips where they do not;
- the module's lock is free after the product, an error in a term included,
  and no thread outlives the call.

A product with a single-precision operand is single precision
(`DIV: 4913eb9992d489554ebabf`). MATLAB R2025b returned class single for each of
the thirty products of `SINGLE_PRODUCTS`: a single block, core, prefix, suffix
or opium coefficient, a single number that scaled the polyadic first, and a
single core merged into another. NumPy promotes a single beside a double to
double, so the class `TestSinglePrecision` holds the data type of each product
to MATLAB's, real or complex as MATLAB's was, and its values to the exact
integer product, four of them also to the numbers MATLAB returned. It also
holds the data types of the cores a single number or a merge leaves behind
(`KEEP: 62ffd215278efde801e190`, `KEEP: 348b5e49959f275fa6000f`), that a double
number leaves a single core single, as MATLAB's double times single is single,
and a double core double, term by term, and that a product of doubles stays
double.

A zero that lands in a sparse core kills its term, because the term is tested
for non-zero elements, as MATLAB's `nnz` counts them, and not for the entries
SciPy stores: a SciPy matrix times zero keeps them.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import threading
import time

import numpy as np
import pytest
import scipy.sparse as sps
import threadpoolctl

import spintropy.kernel.overloads.polyadic.mtimes as mtimes_module
import spintropy.kernel.utilities.parallel as parallel_module
from _device_standin import DeviceArray, install_cupy_backend, install_device_backend
from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.mtimes import mtimes
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix

# The matrices of the measured MATLAB product M*P in the module docstring
A2 = np.array([[1.0, 2.0], [3.0, 4.0]])
B2 = np.array([[0.0, 1.0], [1.0, 0.0]])
M4 = np.arange(1.0, 17.0).reshape(4, 4, order='F')

# The 4x2 matrix of `small_two_term_polyadic`, kron(a,b) + kron(c,d) multiplied out by hand
SMALL_P_BY_HAND = np.array([[1.0, 2.0 + 1.0j], [-1.0j, 2.0], [2.0j, 2.0], [1.0j, -2.0j]])

# A 3x4 stand-in for the example's `pre`, and its product with that matrix, multiplied out by hand
SMALL_PRE = np.array([[1.0, 0.0, 1.0j, 0.0], [0.0, 2.0, 0.0, -1.0], [1.0j, 1.0, 0.0, 1.0]])
SMALL_PRE_TIMES_P_BY_HAND = np.array([[-1.0, 2.0 + 3.0j], [-3.0j, 4.0 + 2.0j], [1.0j, 1.0]])


@pytest.fixture
def two_term_polyadic():
    """kron(a,b) + kron(c,d) with c sparse, a 6x6 matrix shaped as `polyadic_test_2.m` builds it."""
    a = _gaussian_integers(2, 2, 0)
    b = _gaussian_integers(3, 3, 4)
    c = sps.csc_matrix(np.array([[1.0 - 1.0j, 0.0], [2.0j, -2.0]]))
    d = _gaussian_integers(3, 3, 13)
    return Polyadic([[a, b], [c, d]])


@pytest.fixture
def rectangular_polyadic():
    """kron of a 2x4 and a 3x2 core, a 6x8 matrix."""
    return Polyadic([[_gaussian_integers(2, 4, 22), _gaussian_integers(3, 2, 30)]])


@pytest.fixture
def small_two_term_polyadic():
    """`polyadic_test_2.m`'s `p` with 2x2 and 2x1 cores, c sparse, a 4x2 matrix small enough to multiply out by hand."""
    a = np.array([[1.0, 1.0j], [0.0, 2.0]])
    b = np.array([[1.0], [-1.0j]])
    c = sps.csc_matrix(np.array([[0.0, 1.0], [1.0j, 0.0]]))
    d = np.array([[2.0], [1.0]])
    return Polyadic([[a, b], [c, d]])


def test_a_full_matrix_times_a_polyadic_is_the_dense_product(two_term_polyadic):
    """`pre*p` of `polyadic_test_2.m`: a full 8x6 matrix times the 6x6 polyadic."""
    pre = _gaussian_integers(8, 6, 36)

    product = mtimes(pre, two_term_polyadic)

    assert isinstance(product, np.ndarray)
    assert np.array_equal(product, pre @ _dense(two_term_polyadic))


def test_a_full_matrix_times_a_polyadic_is_matlabs_double():
    """MATLAB's `M*P` is a real double equal to `M*kron(A2,B2)`, with a 1-norm error of 0."""
    product = mtimes(M4, Polyadic([[A2, B2]]))

    assert isinstance(product, np.ndarray)
    assert not np.iscomplexobj(product)
    assert np.array_equal(product, M4 @ np.kron(A2, B2))


def test_a_full_matrix_times_a_polyadic_with_rectangular_cores(rectangular_polyadic):
    """A 5x6 matrix times a 6x8 polyadic is the 5x8 dense product."""
    left = _gaussian_integers(5, 6, 84)

    product = mtimes(left, rectangular_polyadic)

    assert product.shape == (5, 8)
    assert np.array_equal(product, left @ _dense(rectangular_polyadic))


def test_a_full_matrix_times_a_polyadic_with_a_prefix_and_a_suffix(two_term_polyadic):
    """The polyadic's conjugate transpose swaps its prefix and suffix, and the product undoes it."""
    framed = two_term_polyadic
    framed.prefix = [_gaussian_integers(5, 6, 114)]
    framed.suffix = [_gaussian_integers(6, 4, 144)]
    left = _gaussian_integers(3, 5, 168)

    product = mtimes(left, framed)

    assert product.shape == (3, 4)
    assert np.array_equal(product, left @ _dense(framed))


def test_the_infix_form_reaches_the_same_branch(two_term_polyadic):
    """`pre @ p` defers from NumPy to the polyadic and gives the same dense product."""
    pre = _gaussian_integers(8, 6, 36)

    product = pre @ two_term_polyadic

    assert isinstance(product, np.ndarray)
    assert np.array_equal(product, pre @ _dense(two_term_polyadic))


def test_a_vector_on_the_left_is_a_row_vector(two_term_polyadic):
    """A 1-D left operand acts as a row vector, as it does for NumPy's own `@`."""
    row = _gaussian_integers(1, 6, 183).ravel()

    product = mtimes(row, two_term_polyadic)

    assert product.shape == (6,)
    assert np.array_equal(product, row @ _dense(two_term_polyadic))


def test_a_full_matrix_times_a_polyadic_leaves_both_operands_unchanged(two_term_polyadic):
    """MATLAB passes both operands by value, so the call must not alter either."""
    pre = _gaussian_integers(8, 6, 36)
    pre_before = pre.copy()
    dense_before = _dense(two_term_polyadic)

    mtimes(pre, two_term_polyadic)

    assert np.array_equal(pre, pre_before)
    assert np.array_equal(_dense(two_term_polyadic), dense_before)
    assert sps.issparse(two_term_polyadic.cores[1][0])
    assert two_term_polyadic.prefix == []
    assert two_term_polyadic.suffix == []


def test_a_small_pre_times_p_is_the_product_multiplied_out_by_hand(small_two_term_polyadic):
    """`pre*p` of `polyadic_test_2.m`, on a 3x4 matrix and a 4x2 polyadic, is the 3x2 matrix worked by hand."""
    product = mtimes(SMALL_PRE, small_two_term_polyadic)

    assert isinstance(product, np.ndarray)
    assert product.shape == (3, 2)
    assert np.array_equal(product, SMALL_PRE_TIMES_P_BY_HAND)


def test_the_unit_matrix_on_the_left_gives_back_the_polyadics_own_matrix(small_two_term_polyadic):
    """`eye(4)*p` is the 4x2 matrix of the polyadic, worked by hand."""
    product = mtimes(np.eye(4), small_two_term_polyadic)

    assert product.shape == (4, 2)
    assert np.array_equal(product, SMALL_P_BY_HAND)


def test_a_full_matrix_times_a_polyadic_is_linear_over_the_complex_numbers(small_two_term_polyadic):
    """`(alpha*M)*p` is `alpha*(M*p)` for a non-real `alpha`, which a conjugated result or a conjugated `M` breaks."""
    alpha = 2.0 - 1.0j

    matrix_scaled_first = mtimes(alpha * SMALL_PRE, small_two_term_polyadic)
    product_scaled_after = alpha * mtimes(SMALL_PRE, small_two_term_polyadic)

    assert np.array_equal(matrix_scaled_first, product_scaled_after)


def test_a_polyadic_times_a_full_matrix_is_the_dense_product(two_term_polyadic):
    """`p*suf` of `polyadic_test_2.m`: the 6x6 polyadic times a full 6x7 matrix."""
    suf = _gaussian_integers(6, 7, 189)

    product = mtimes(two_term_polyadic, suf)

    assert isinstance(product, np.ndarray)
    assert np.array_equal(product, _dense(two_term_polyadic) @ suf)


def test_a_polyadic_with_rectangular_cores_times_a_full_matrix(rectangular_polyadic):
    """The product has the polyadic's row count, not the full matrix's."""
    right = _gaussian_integers(8, 3, 231)

    product = mtimes(rectangular_polyadic, right)

    assert product.shape == (6, 3)
    assert np.array_equal(product, _dense(rectangular_polyadic) @ right)


@pytest.mark.parametrize('scalar', [3, -2.5, 1.5 - 2.0j, np.float64(0.5)])
def test_a_scalar_on_either_side_scales_the_polyadic(two_term_polyadic, scalar):
    """`3*p` and `p*3` stay polyadics, scaled by the number."""
    on_the_left = mtimes(scalar, two_term_polyadic)
    on_the_right = mtimes(two_term_polyadic, scalar)

    assert isinstance(on_the_left, Polyadic)
    assert isinstance(on_the_right, Polyadic)
    assert np.array_equal(_dense(on_the_left), scalar * _dense(two_term_polyadic))
    assert np.array_equal(_dense(on_the_right), scalar * _dense(two_term_polyadic))


def test_a_sparse_matrix_on_either_side_is_attached_not_multiplied(two_term_polyadic):
    """`sparse(pre)*p` and `p*sparse(suf)` stay polyadics, the matrix kept as a prefix or a suffix."""
    pre = sps.csc_matrix(_gaussian_integers(8, 6, 36))
    suf = sps.csc_matrix(_gaussian_integers(6, 7, 189))

    prefixed = mtimes(pre, two_term_polyadic)
    suffixed = mtimes(two_term_polyadic, suf)

    assert isinstance(prefixed, Polyadic)
    assert isinstance(suffixed, Polyadic)
    assert len(prefixed.prefix) == 1 and sps.issparse(prefixed.prefix[0])
    assert len(suffixed.suffix) == 1 and sps.issparse(suffixed.suffix[0])
    assert np.array_equal(_dense(prefixed), pre.toarray() @ _dense(two_term_polyadic))
    assert np.array_equal(_dense(suffixed), _dense(two_term_polyadic) @ suf.toarray())


def test_two_single_term_polyadics_multiply_core_by_core():
    """Matching single-term polyadics merge into one term of core products."""
    first = Polyadic([[_gaussian_integers(2, 4, 255), _gaussian_integers(3, 3, 263)]])
    second = Polyadic([[_gaussian_integers(4, 2, 272), _gaussian_integers(3, 2, 280)]])

    product = mtimes(first, second)

    assert isinstance(product, Polyadic)
    assert len(product.cores) == 1
    assert product.suffix == []
    assert np.array_equal(_dense(product), _dense(first) @ _dense(second))


def test_two_polyadics_that_cannot_merge_are_chained(two_term_polyadic, rectangular_polyadic):
    """`p*r` of `polyadic_test_2.m`: a two-term polyadic takes the other as a suffix."""
    product = mtimes(two_term_polyadic, rectangular_polyadic)

    assert isinstance(product, Polyadic)
    assert len(product.suffix) == 1
    assert np.array_equal(_dense(product), _dense(two_term_polyadic) @ _dense(rectangular_polyadic))


def test_operands_that_are_neither_numeric_nor_polyadic_are_refused(two_term_polyadic):
    """`mtimes.m` ends in an error for an operand that no branch takes."""
    not_a_matrix: Any = 'not a matrix'

    with pytest.raises(ValueError, match='operands must be either numeric or polyadic objects'):
        mtimes(two_term_polyadic, not_a_matrix)


@pytest.mark.parametrize('scalar', [np.array(2.0), np.array([2.0]), np.array([[2.0]]), sps.csr_matrix([[2.0]])])
def test_a_one_element_array_on_the_right_scales_the_polyadic(two_term_polyadic, scalar):
    """`P*[2]`: the plain product by the dense inflation, and exactly what the number 2 gives."""
    product = mtimes(two_term_polyadic, scalar)

    assert isinstance(product, Polyadic)
    assert np.array_equal(_dense(product), _dense(two_term_polyadic) * 2.0)
    assert np.array_equal(_dense(product), _dense(mtimes(two_term_polyadic, 2.0)))
    assert not product.prefix and not product.suffix


@pytest.mark.parametrize('scalar', [np.array(2.0), np.array([2.0]), np.array([[2.0]]), sps.csr_matrix([[2.0]])])
def test_a_one_element_array_on_the_left_scales_the_polyadic(two_term_polyadic, scalar):
    """`[2]*P`: the plain product by the dense inflation, and exactly what the number 2 gives."""
    product = mtimes(scalar, two_term_polyadic)

    assert isinstance(product, Polyadic)
    assert np.array_equal(_dense(product), 2.0 * _dense(two_term_polyadic))
    assert np.array_equal(_dense(product), _dense(mtimes(2.0, two_term_polyadic)))
    assert not product.prefix and not product.suffix


def test_the_infix_form_takes_a_1x1_array_too(two_term_polyadic):
    """`@` reaches the same branches."""
    assert np.array_equal(_dense(two_term_polyadic @ np.array([[2.0]])), 2.0 * _dense(two_term_polyadic))
    assert np.array_equal(_dense(np.array([[2.0]]) @ two_term_polyadic), 2.0 * _dense(two_term_polyadic))


def test_a_one_element_array_lands_in_the_smallest_core_as_matlabs_does():
    """`polyadic({{eye(2),eye(2)}})*2`, MATLAB R2025b: 2*eye(2) in core one, opium(2,1) in core two."""
    for product in (
        mtimes(Polyadic([[np.eye(2), np.eye(2)]]), np.array([[2.0]])),
        mtimes(sps.csr_matrix([[2.0]]), Polyadic([[np.eye(2), np.eye(2)]])),
    ):
        assert np.array_equal(product.cores[0][0], 2.0 * np.eye(2))
        assert isinstance(product.cores[0][1], Opium)
        assert product.cores[0][1].dim == 2
        assert product.cores[0][1].coeff == 1


def test_a_complex_1x1_array_keeps_its_imaginary_part(two_term_polyadic):
    """The value is taken whole."""
    scalar = np.array([[1.5 - 2.0j]])

    assert np.array_equal(_dense(mtimes(two_term_polyadic, scalar)), _dense(two_term_polyadic) * (1.5 - 2.0j))


def test_a_0d_array_on_the_left_scales_a_polyadic_of_one_row():
    """A 0-d array on the left is a number at any size of polyadic, as `2*polyadic({{[1 2],[1 0]}})` is in MATLAB."""
    row = Polyadic([[np.array([[1.0, 2.0]]), np.array([[1.0, 0.0]])]])

    product = mtimes(np.array(2.0), row)

    assert isinstance(product, Polyadic)
    assert np.array_equal(_dense(product), np.array([[2.0, 0.0, 4.0, 0.0]]))


@pytest.mark.parametrize(
    'scalar',
    [2.0, np.float64(2.0), np.array(2.0), np.array([[2.0]]), sps.csr_matrix([[2.0]])],
    ids=['number', 'numpy number', '0-d', '1x1', 'sparse'],
)
def test_a_scalar_on_the_right_of_a_one_column_polyadic_is_a_state(scalar):
    """`polyadic({{[1;2],[1;0]}})*2` and `*sparse(2)`: MATLAB R2025b returns the full column [2;0;4;0], not a
    polyadic, because a scalar beside one column is a block the polyadic acts on."""
    column = Polyadic([[np.array([[1.0], [2.0]]), np.array([[1.0], [0.0]])]])

    product = mtimes(column, scalar)

    assert isinstance(product, np.ndarray)
    assert np.array_equal(product, np.array([[2.0], [0.0], [4.0], [0.0]]))


def test_a_scalar_on_the_left_of_a_one_column_polyadic_still_scales_it():
    """`2*polyadic({{[1;2],[1;0]}})` and `polyadic({{[1 2],[1 0]}})*2` are polyadics in MATLAB."""
    column = Polyadic([[np.array([[1.0], [2.0]]), np.array([[1.0], [0.0]])]])
    row = Polyadic([[np.array([[1.0, 2.0]]), np.array([[1.0, 0.0]])]])

    assert isinstance(mtimes(2.0, column), Polyadic)
    assert isinstance(mtimes(row, 2.0), Polyadic)
    assert np.array_equal(_dense(mtimes(row, 2.0)), np.array([[2.0, 0.0, 4.0, 0.0]]))


def test_a_one_element_array_that_conforms_gives_what_it_gave():
    """A multiplier that a matrix product can take stays one: these worked, and these are their answers."""
    column = Polyadic([[np.array([[1.0], [2.0]]), np.array([[1.0], [0.0]])]])
    row = Polyadic([[np.array([[1.0, 2.0]]), np.array([[1.0, 0.0]])]])
    column_matrix = np.array([[2.0], [0.0], [4.0], [0.0]])
    row_matrix = np.array([[2.0, 0.0, 4.0, 0.0]])

    # The full-matrix branch, with its shape from the multiplier
    assert np.array_equal(mtimes(column, np.array([[2.0]])), column_matrix)
    assert np.array_equal(mtimes(column, np.array([2.0])), column_matrix.ravel())
    assert np.array_equal(mtimes(np.array([[2.0]]), row), row_matrix)
    assert np.array_equal(mtimes(np.array([2.0]), row), row_matrix.ravel())

    # The sparse branch on the left, which attaches the multiplier
    assert len(mtimes(sps.csr_matrix([[2.0]]), row).prefix) == 1
    assert np.array_equal(_dense(mtimes(sps.csr_matrix([[2.0]]), row)), row_matrix)


def test_a_1x1_sparse_zero_gives_what_the_number_zero_gives():
    """A zero in the size of the polyadic, where attaching the multiplier gave a zero in the size of the multiplier."""
    polyadic = Polyadic([[np.eye(2), np.eye(2)]])

    for product, from_the_number in (
        (mtimes(polyadic, sps.csr_matrix((1, 1))), mtimes(polyadic, 0.0)),
        (mtimes(sps.csr_matrix((1, 1)), polyadic), mtimes(0.0, polyadic)),
    ):
        assert sps.issparse(product) and sps.issparse(from_the_number)
        assert product.shape == from_the_number.shape == (4, 4)
        assert product.nnz == from_the_number.nnz == 0


@pytest.mark.parametrize('side', ['left', 'right'])
def test_zero_times_a_polyadic_with_a_sparse_smallest_core_is_a_sparse_zero(side):
    """`0*polyadic({{sparse(A1),reshape(1:9,3,3)}})` and `*0`, MATLAB R2025b: a 6x6 sparse zero of class double.

    The zero lands in the sparse core, and SciPy keeps the entries a zero scales, where MATLAB's sparse
    matrices store none: the term dies because its core has no non-zero element, whatever SciPy stores.
    """
    polyadic = Polyadic([[sps.csc_matrix(A2), np.arange(1.0, 10.0).reshape(3, 3, order='F')]])

    product = mtimes(0, polyadic) if side == 'left' else mtimes(polyadic, 0)

    assert sps.issparse(product)
    assert product.shape == (6, 6) and product.dtype == np.float64
    assert product.count_nonzero() == 0


def test_a_logical_1x1_does_not_scale_the_polyadic(two_term_polyadic):
    """`true*P` is refused by MATLAB, because a logical is not numeric, and mtimes() raises."""
    with pytest.raises(ValueError):
        mtimes(np.array([[True]]), two_term_polyadic)
    with pytest.raises(ValueError):
        mtimes(two_term_polyadic, np.array([[True]]))


def test_a_one_element_array_leaves_both_operands_unchanged(two_term_polyadic):
    """MATLAB passes by value."""
    before = _dense(two_term_polyadic).copy()
    scalar = np.array([[2.0]])

    mtimes(two_term_polyadic, scalar)
    mtimes(scalar, two_term_polyadic)

    assert np.array_equal(_dense(two_term_polyadic), before)
    assert scalar.item() == 2.0


def _gaussian_integers(rows, cols, offset):
    """A complex matrix with integer parts from -3 to 3 and from -2 to 2."""

    # Consecutive integers, laid out column by column as MATLAB's reshape does
    counter = np.arange(offset, offset + rows * cols).reshape(rows, cols, order='F')

    # Small real and imaginary parts that cycle with different periods
    return (counter % 7 - 3) + 1j * (counter % 5 - 2)


def _dense(operand):
    """The matrix an operand stands for, opened with NumPy alone."""

    # A polyadic is its sum of Kronecker products, between its prefixes and suffixes
    if isinstance(operand, Polyadic):
        matrix: Any = 0
        for term in operand.cores:
            kron_product = _dense(term[0])
            for core in term[1:]:
                kron_product = np.kron(kron_product, _dense(core))
            matrix = matrix + kron_product
        for prefix_matrix in reversed(operand.prefix):
            matrix = _dense(prefix_matrix) @ matrix
        for suffix_matrix in operand.suffix:
            matrix = matrix @ _dense(suffix_matrix)
        return matrix

    # An opium is a multiple of the unit matrix
    if isinstance(operand, Opium):
        return operand.to_dense()

    # A sparse matrix is opened up
    if sps.issparse(operand):
        return operand.toarray()

    # A full matrix is itself
    return np.asarray(operand)


@pytest.mark.parametrize(
    'scalar', [np.array([[2.0]]), sps.csr_matrix([[2.0]]), np.array(2.0)], ids=['1x1', 'sparse', '0-d']
)
def test_the_one_element_array_answers_what_the_number_answers(scalar):
    """The multiplier is unwrapped to a Python number, so the core it leaves can still be sized."""
    from_the_number = mtimes(Polyadic([[2.0, np.eye(2)]]), 2.0)
    answer = mtimes(Polyadic([[2.0, np.eye(2)]]), scalar)
    assert np.asarray(answer.cores[0][0]).item() == np.asarray(from_the_number.cores[0][0]).item() == 4.0
    assert answer.shape == from_the_number.shape


def _assert_same_bytes(answer, reference):
    """The same array to the byte: type, shape, layout, values and bit patterns."""
    assert type(answer) is type(reference)
    assert answer.dtype == reference.dtype
    assert answer.shape == reference.shape
    assert answer.flags['C_CONTIGUOUS'] == reference.flags['C_CONTIGUOUS']
    assert np.array_equal(answer, reference)
    assert answer.tobytes() == reference.tobytes()


class _CoreTermsSpy:
    """Counts the calls of the threaded core-term helper, and keeps the thread count of each, calling through."""

    def __init__(self, monkeypatch):
        self.thread_counts: list[int] = []
        original = mtimes_module._add_core_terms_threaded

        def counting(cores, B, C, n_threads):
            self.thread_counts.append(n_threads)
            return original(cores, B, C, n_threads)

        monkeypatch.setattr(mtimes_module, '_add_core_terms_threaded', counting)

    @property
    def calls(self):
        return len(self.thread_counts)


def _core_machine(monkeypatch, n_cpus):
    """The mtimes module and is_serial() see n_cpus CPUs, outside a pool worker, with parallel runs allowed."""
    monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
    monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
    monkeypatch.setattr(mtimes_module, '_cpu_count', lambda: n_cpus)
    monkeypatch.setattr(parallel_module, '_cpu_count', lambda: n_cpus)


def _serial_product(monkeypatch, polyadic, matrix):
    """The serial loop's product: the gate closed by SPINTROPY_SERIAL=1, and the threaded helper seen not to run."""
    with monkeypatch.context() as patch:
        patch.setenv('SPINTROPY_SERIAL', '1')
        spy = _CoreTermsSpy(patch)
        product = mtimes(polyadic, matrix)
    assert spy.calls == 0
    return product


def _gated_product(monkeypatch, polyadic, matrix, n_cpus):
    """The product with n_cpus CPUs and no work threshold, and the spy that saw which path ran."""
    with monkeypatch.context() as patch:
        _core_machine(patch, n_cpus)
        patch.setattr(mtimes_module, '_THREADED_CORES_MIN_WORK', 0)
        spy = _CoreTermsSpy(patch)
        product = mtimes(polyadic, matrix)
    return product, spy


@pytest.fixture
def core_lock_released():
    """The module's lock, released at teardown if a failing test left it held."""
    yield mtimes_module._THREADED_CORES_LOCK
    if mtimes_module._THREADED_CORES_LOCK.locked():
        mtimes_module._THREADED_CORES_LOCK.release()


def _random_factor(rng, rows, cols, kind):
    """One Kronecker factor: dense, CSC or CSR with about a third of its entries, or an opium."""
    if kind == 'opium one':
        return Opium(rows, 1)
    if kind == 'opium 2.5':
        return Opium(rows, 2.5)
    dense = rng.standard_normal((rows, cols)) + 1j * rng.standard_normal((rows, cols))
    if kind == 'dense':
        return dense
    dense[rng.random((rows, cols)) > 0.35] = 0
    return sps.csc_matrix(dense) if kind == 'csc' else sps.csr_matrix(dense)


def _sparse_mixer(rng, n, storage):
    """The unit matrix plus about one entry in twenty at random, as a sparse n x n matrix."""
    scattered = rng.standard_normal((n, n)) * (rng.random((n, n)) < 0.05)
    return (sps.csc_matrix(scattered) + sps.eye(n, format='csc')).asformat(storage)


# Factor shapes shared by every term: square, rectangular, and one with a wide dense product
_FACTOR_SHAPES = [
    [(4, 4), (6, 6), (5, 5)],
    [(3, 4), (5, 5), (6, 3)],
    [(16, 16), (20, 20)],
    [(2, 2), (7, 9), (11, 11)],
]


def _random_polyadic(seed):
    """A random polyadic of 2 to 7 terms of dense, sparse and opium factors, with a sparse prefix and suffix on one
    case in three, and a random full matrix it can multiply: 1-D, one column or three."""
    rng = np.random.default_rng(seed)
    shapes = _FACTOR_SHAPES[seed % len(_FACTOR_SHAPES)]
    cores = []
    for _ in range([2, 3, 5, 7][seed % 4]):
        core = []
        for rows, cols in shapes:
            kinds = ['dense', 'csc', 'csr'] + (['opium one', 'opium 2.5'] if rows == cols else [])
            core.append(_random_factor(rng, rows, cols, kinds[rng.integers(0, len(kinds))]))
        cores.append(core)
    polyadic = Polyadic(cores)
    n_rows = int(np.prod([rows for rows, _ in shapes]))
    n_cols = int(np.prod([cols for _, cols in shapes]))
    if seed % 3 == 1:
        polyadic.prefix = [_sparse_mixer(rng, n_rows, 'csc')]
        polyadic.suffix = [_sparse_mixer(rng, n_cols, 'csr')]
    width = [None, 1, 3][seed % 3]
    shape = (n_cols,) if width is None else (n_cols, width)
    return polyadic, rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


class TestThreadedCoreTermsAreTheSerialLoopsBytes:
    """`DIV: 09aa831aed66d3bdcedea3`: the core terms' kronm products are computed in threads and added in order, so
    the product must be the serial loop's to the byte. The reference is the serial loop under SPINTROPY_SERIAL=1;
    the work threshold is set to zero so that small products take the path."""

    @pytest.mark.parametrize('seed', range(12))
    def test_random_polyadics_give_the_serial_bytes(self, monkeypatch, seed):
        polyadic, matrix = _random_polyadic(seed)
        untouched = matrix.copy()
        reference = _serial_product(monkeypatch, polyadic, matrix)

        product, spy = _gated_product(monkeypatch, polyadic, matrix, n_cpus=8)

        assert spy.thread_counts == [min(8, 4, len(polyadic.cores))]
        _assert_same_bytes(product, reference)
        assert matrix.tobytes() == untouched.tobytes()

    @pytest.mark.parametrize('n_cpus', [2, 3, 4, 8])
    def test_gaussian_integer_polyadics_give_the_exact_dense_product(self, monkeypatch, n_cpus):
        """Integer parts keep every sum exact in any order, so the product is the matrix opened with NumPy alone."""
        cores = [
            [_gaussian_integers(2, 2, 0), sps.csc_matrix(_gaussian_integers(3, 3, 4)), _gaussian_integers(4, 2, 13)],
            [sps.csr_matrix(_gaussian_integers(2, 2, 21)), Opium(3, 2), _gaussian_integers(4, 2, 30)],
            [Opium(2, -1), _gaussian_integers(3, 3, 38), sps.csc_matrix(_gaussian_integers(4, 2, 47))],
            [_gaussian_integers(2, 2, 55), _gaussian_integers(3, 3, 59), _gaussian_integers(4, 2, 68)],
            [Opium(2, 1j), Opium(3, 3), _gaussian_integers(4, 2, 76)],
        ]
        polyadic = Polyadic(cores)
        matrix = _gaussian_integers(12, 5, 84)

        product, spy = _gated_product(monkeypatch, polyadic, matrix, n_cpus=n_cpus)

        assert spy.thread_counts == [min(n_cpus, 4)]
        assert np.array_equal(product, _dense(polyadic) @ matrix)


class _TermWatcher:
    """Watches the products of the terms of one polyadic: which have started, how many run at once, and how many had
    started when the slow term finished."""

    def __init__(self, slow_coefficient=None, delay=0.0):
        self.slow_coefficient = slow_coefficient
        self.delay = delay
        self.guard = threading.Lock()
        self.started = []
        self.running = 0
        self.most_running = 0
        self.started_when_slow_finished = None

    def enter(self, coefficient):
        with self.guard:
            self.started.append(coefficient)
            self.running += 1
            self.most_running = max(self.most_running, self.running)

    def leave(self):
        with self.guard:
            self.running -= 1


class _WatchedOpium(Opium):
    """An opium whose product with a matrix is watched, and held back when it is the watcher's slow term."""

    watcher: _TermWatcher = _TermWatcher()

    def __matmul__(self, other):
        watcher = type(self).watcher
        watcher.enter(self.coeff)
        try:
            if self.coeff == watcher.slow_coefficient:
                time.sleep(watcher.delay)
                with watcher.guard:
                    watcher.started_when_slow_finished = len(watcher.started)
            return super().__matmul__(other)
        finally:
            watcher.leave()


class _WatchedDense(np.ndarray):
    """A dense factor whose products with a matrix are watched, each taking a few milliseconds."""

    watcher: _TermWatcher = _TermWatcher()

    def __matmul__(self, other):
        watcher = _WatchedDense.watcher
        watcher.enter(None)
        try:
            time.sleep(0.005)
            return np.asarray(self) @ other
        finally:
            watcher.leave()


class _FailingOpium(Opium):
    """An opium whose product with a matrix fails, as a term that raises would."""

    def __matmul__(self, other):
        raise ValueError('a planted failure in one core term')


class TestTheTermsInFlightAndTheirOrder:
    """Seven single-opium terms, `2**53` and `-2**53` among them, with the first held back for 0.3 s. The window is
    min(8 CPUs, 4, 7 terms) = 4: terms 0 to 3 are put in flight together, and term 4 only once term 0 has been
    added, so exactly four terms have started when term 0 finishes. Added in order the sum is
    1 + 2**53 - 2**53 + 3 + 5 + 7 + 9 = 24, because 2**53 + 1 rounds to 2**53; a term 0 added after the two large
    ones would survive, and give 25."""

    COEFFICIENTS = [1.0, 2.0**53, -(2.0**53), 3.0, 5.0, 7.0, 9.0]

    def _polyadic(self):
        return Polyadic([[_WatchedOpium(6, coefficient)] for coefficient in self.COEFFICIENTS])

    def test_four_terms_are_in_flight_and_they_are_added_in_order(self, monkeypatch):
        matrix = np.ones((6, 2))
        monkeypatch.setattr(_WatchedOpium, 'watcher', _TermWatcher())
        reference = _serial_product(monkeypatch, self._polyadic(), matrix)
        watcher = _TermWatcher(slow_coefficient=1.0, delay=0.3)
        monkeypatch.setattr(_WatchedOpium, 'watcher', watcher)

        product, spy = _gated_product(monkeypatch, self._polyadic(), matrix, n_cpus=8)

        assert spy.thread_counts == [4]
        assert watcher.started_when_slow_finished == 4
        assert watcher.most_running <= 4
        assert sorted(watcher.started) == sorted(self.COEFFICIENTS)
        assert np.array_equal(product, np.full((6, 2), 24.0))
        _assert_same_bytes(product, reference)

    def test_dense_factor_products_run_one_at_a_time(self, monkeypatch):
        """`KEEP: 861442b466bb525cd18bcb`: four terms of two dense factors each, every product held a few ms."""
        rng = np.random.default_rng(31)
        cores = [
            [
                np.asarray(rng.standard_normal((3, 3))).view(_WatchedDense),
                rng.standard_normal((4, 4)).view(_WatchedDense),
            ]
            for _ in range(4)
        ]
        matrix = rng.standard_normal((12, 2))
        monkeypatch.setattr(_WatchedDense, 'watcher', _TermWatcher())
        reference = _serial_product(monkeypatch, Polyadic(cores), matrix)
        watcher = _TermWatcher()
        monkeypatch.setattr(_WatchedDense, 'watcher', watcher)

        product, spy = _gated_product(monkeypatch, Polyadic(cores), matrix, n_cpus=8)

        assert spy.thread_counts == [4]
        assert len(watcher.started) == 8
        assert watcher.most_running == 1
        _assert_same_bytes(product, reference)


def _openmp_counts():
    """The OpenMP thread counts the calling thread reads."""
    return [lib.num_threads for lib in threadpoolctl.ThreadpoolController().lib_controllers if lib.user_api == 'openmp']


class TestTheWorkersRunTheirBlasAtTheClientsWidth:
    """`KEEP: 9e2721f24500849c65e273`. An OpenMP-threaded BLAS reads the calling thread's OpenMP count, which a new
    thread does not inherit, and on some builds a dense complex product's bits depend on that width. The calling
    thread is set to a width other than the one a new thread starts with, and the threaded product must still be
    the serial one, computed at the calling thread's width."""

    def test_the_threaded_product_is_the_serial_one_at_the_callers_width(self, monkeypatch):
        if not _openmp_counts():
            pytest.skip('no OpenMP runtime is loaded, so a BLAS width has no per-thread part to carry')
        with ThreadPoolExecutor(max_workers=1) as executor:
            fresh_width = max(executor.submit(_openmp_counts).result())
        client_width = 1 if fresh_width > 1 else 4

        # Three terms of an opium and a dense 16 x 16 factor, whose first product in kronm is (16,16) @ (16,1024)
        rng = np.random.default_rng(41)
        dense_factors = [rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16)) for _ in range(3)]
        polyadic = Polyadic([[Opium(1024, 1.0 + n), dense_factors[n]] for n in range(3)])
        matrix = rng.standard_normal(16 * 1024) + 1j * rng.standard_normal(16 * 1024)

        # Only a BLAS whose bits move with its width can show which width a worker ran at
        first_operand = np.reshape(matrix, (16, 1024), order='F')
        with threadpoolctl.threadpool_limits(limits=client_width):
            at_client_width = dense_factors[0] @ first_operand
        with threadpoolctl.threadpool_limits(limits=fresh_width):
            at_fresh_width = dense_factors[0] @ first_operand
        if at_client_width.tobytes() == at_fresh_width.tobytes():
            pytest.skip(f'this BLAS gives the same bits at widths {client_width} and {fresh_width}')

        with threadpoolctl.threadpool_limits(limits=client_width):
            reference = _serial_product(monkeypatch, polyadic, matrix)
            product, spy = _gated_product(monkeypatch, polyadic, matrix, n_cpus=4)

        assert spy.thread_counts == [3]
        _assert_same_bytes(product, reference)


def _opium_terms(n_terms, dim=6):
    """n_terms single-opium core terms of dimension dim."""
    return [[Opium(dim, 1.0 + n)] for n in range(n_terms)]


class _DeviceFactor:
    """Stands in for a factor on the device: a shape and a matrix product, as a CuPy array has, and no NumPy array."""

    def __init__(self, matrix):
        self.matrix = matrix
        self.shape = matrix.shape

    def __matmul__(self, other):
        return self.matrix @ other


class TestTheCoreTermGate:
    """Each condition of `_core_thread_count` on its own sends a product the threaded path would take to the serial
    loop. The first test is the control: with every condition met, the count is min(CPUs, 4, terms)."""

    @pytest.mark.parametrize('n_cpus, n_terms, count', [(8, 7, 4), (3, 7, 3), (8, 2, 2), (2, 7, 2), (8, 4, 4)])
    def test_with_every_condition_met_the_count_is_the_window(self, monkeypatch, n_cpus, n_terms, count):
        _core_machine(monkeypatch, n_cpus)
        assert mtimes_module._core_thread_count(_opium_terms(n_terms), np.empty(10_000_000, complex)) == count

    def test_the_work_threshold_is_fifteen_million(self, monkeypatch):
        """14,999,999 is 7 terms times 2,142,857 elements; 15,000,000 is 5 terms times 3,000,000."""
        _core_machine(monkeypatch, 8)
        assert mtimes_module._core_thread_count(_opium_terms(7), np.empty(2_142_857, complex)) == 0
        assert mtimes_module._core_thread_count(_opium_terms(5), np.empty(3_000_000, complex)) == 4

    def test_one_term_is_refused(self, monkeypatch):
        _core_machine(monkeypatch, 8)
        assert mtimes_module._core_thread_count(_opium_terms(1), np.empty(20_000_000, complex)) == 0

    @pytest.mark.parametrize(
        'factor',
        [
            pytest.param(Polyadic([[np.eye(2), np.eye(3)]]), id='nested polyadic'),
            pytest.param(_DeviceFactor(np.eye(6)), id='device array'),
            pytest.param(2.0, id='number'),
        ],
    )
    def test_a_factor_that_is_no_array_sparse_matrix_or_opium_is_refused(self, monkeypatch, factor):
        _core_machine(monkeypatch, 8)
        cores = _opium_terms(5)
        cores[3] = [factor]
        assert mtimes_module._core_thread_count(cores, np.empty(5_000_000, complex)) == 0

    def test_dense_and_sparse_factors_are_admitted(self, monkeypatch):
        _core_machine(monkeypatch, 8)
        cores = [[np.eye(2), sps.eye(3, format='csc')], [sps.eye(2, format='csr'), Opium(3, 2)]]
        assert mtimes_module._core_thread_count(cores, np.empty(10_000_000, complex)) == 2

    def test_serial_runs_are_honoured(self, monkeypatch):
        _core_machine(monkeypatch, 8)
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        assert mtimes_module._core_thread_count(_opium_terms(7), np.empty(5_000_000, complex)) == 0

    def test_a_pool_worker_is_refused(self, monkeypatch):
        """A worker is refused through is_serial(), which reads the worker brand."""
        monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
        monkeypatch.setenv('SPINTROPY_WORKER', '1')
        assert mtimes_module._core_thread_count(_opium_terms(7), np.empty(5_000_000, complex)) == 0

    @pytest.mark.parametrize('n_cpus', [0, 1])
    def test_one_cpu_or_none_is_refused(self, monkeypatch, n_cpus):
        _core_machine(monkeypatch, n_cpus)
        assert mtimes_module._core_thread_count(_opium_terms(7), np.empty(5_000_000, complex)) == 0

    def test_one_cpu_seen_by_the_gate_alone_is_refused(self, monkeypatch):
        """is_serial() sees four CPUs and the gate one: the gate's own count must refuse."""
        _core_machine(monkeypatch, 4)
        monkeypatch.setattr(mtimes_module, '_cpu_count', lambda: 1)
        assert mtimes_module._core_thread_count(_opium_terms(7), np.empty(5_000_000, complex)) == 0


class TestTheGateThroughMtimesItself:
    """The products the gate turns away run the serial loop, and the module's lock is free after every product."""

    def test_a_product_below_the_threshold_takes_the_serial_loop(self, monkeypatch):
        polyadic, matrix = _random_polyadic(5)
        with monkeypatch.context() as patch:
            _core_machine(patch, 8)
            spy = _CoreTermsSpy(patch)
            mtimes(polyadic, matrix)
        assert spy.calls == 0

    def test_a_one_term_product_takes_the_serial_loop(self, monkeypatch):
        polyadic = Polyadic([[_gaussian_integers(2, 2, 3), sps.csc_matrix(_gaussian_integers(3, 3, 9))]])
        matrix = _gaussian_integers(6, 2, 18)

        product, spy = _gated_product(monkeypatch, polyadic, matrix, n_cpus=8)

        assert spy.calls == 0
        assert np.array_equal(product, _dense(polyadic) @ matrix)

    def test_a_nested_polyadic_takes_the_serial_loop(self, monkeypatch):
        """No threaded product is reached from inside another: the nested one would run in a worker. Its single
        term cannot take the threads itself, so any threaded call here is the outer product's."""
        inner = Polyadic([[_gaussian_integers(2, 2, 3)]])
        polyadic = Polyadic([[inner, _gaussian_integers(3, 3, 11)], [Opium(2, 1), _gaussian_integers(3, 3, 20)]])
        matrix = _gaussian_integers(6, 2, 29)
        reference = _serial_product(monkeypatch, polyadic, matrix)

        product, spy = _gated_product(monkeypatch, polyadic, matrix, n_cpus=8)

        assert spy.calls == 0
        _assert_same_bytes(product, reference)

    def test_a_product_finding_the_lock_held_takes_the_serial_loop(self, monkeypatch, core_lock_released):
        polyadic, matrix = _random_polyadic(3)
        reference = _serial_product(monkeypatch, polyadic, matrix)

        assert core_lock_released.acquire(blocking=False)
        try:
            product, spy = _gated_product(monkeypatch, polyadic, matrix, n_cpus=8)
            assert core_lock_released.locked()
        finally:
            core_lock_released.release()

        assert spy.calls == 0
        _assert_same_bytes(product, reference)

    def test_the_lock_is_free_after_a_threaded_product(self, monkeypatch, core_lock_released):
        polyadic, matrix = _random_polyadic(3)

        _, spy = _gated_product(monkeypatch, polyadic, matrix, n_cpus=8)

        assert spy.calls == 1
        assert not core_lock_released.locked()

    def test_an_error_in_a_term_reaches_the_caller_and_frees_the_lock(self, monkeypatch, core_lock_released):
        """A term that raises stops the product with its error, and the next product can take the threads again."""
        polyadic = Polyadic([[Opium(6, 1)], [Opium(6, 2)], [_FailingOpium(6, 3)], [Opium(6, 4)]])
        matrix = np.ones((6, 2))
        threads_before = threading.active_count()

        with pytest.raises(ValueError, match='a planted failure in one core term'):
            _gated_product(monkeypatch, polyadic, matrix, n_cpus=8)

        assert not core_lock_released.locked()
        assert threading.active_count() <= threads_before
        _, spy = _gated_product(monkeypatch, Polyadic(_opium_terms(4)), matrix, n_cpus=8)
        assert spy.calls == 1

    def test_no_thread_outlives_the_call(self, monkeypatch):
        polyadic, matrix = _random_polyadic(7)
        threads_before = threading.active_count()

        _, spy = _gated_product(monkeypatch, polyadic, matrix, n_cpus=8)

        assert spy.calls == 1
        assert threading.active_count() <= threads_before


@pytest.fixture
def device_backend(monkeypatch):
    """The device stand-in as the active backend."""
    return install_device_backend(monkeypatch)


@pytest.fixture
def no_device_kronm(monkeypatch):
    """A kronm that refuses a device operand, to prove that none reaches the dense branch."""
    import spintropy.kernel.utilities.kronm as kronm_module

    host_kronm = kronm_module.kronm

    def refusing_kronm(*operands):
        if any(isinstance(operand, DeviceArray) for operand in operands):
            raise AssertionError('a device operand reached kronm')
        return host_kronm(*operands)

    monkeypatch.setattr(kronm_module, 'kronm', refusing_kronm)


class TestADeviceOperand:
    """`step()` uploads the state, so a polyadic generator meets a gpuArray, and MATLAB's `mtimes.m` multiplies it
    there. There is no device polyadic here, so mtimes multiplies on the host and returns an array product to the
    device, and a product that is still a polyadic stays one. On Gaussian integers every product is exact, so the
    device answer must equal both the host answer and the dense Kronecker product exactly."""

    def test_a_polyadic_times_a_device_column(self, device_backend, no_device_kronm, two_term_polyadic):
        column = _gaussian_integers(two_term_polyadic.shape[1], 1, 7)
        answer = mtimes(two_term_polyadic, DeviceArray(column))
        assert isinstance(answer, DeviceArray)
        np.testing.assert_array_equal(answer.array, mtimes(two_term_polyadic, column))
        np.testing.assert_array_equal(answer.array, _dense(two_term_polyadic) @ column)

    def test_a_device_row_times_a_polyadic(self, device_backend, no_device_kronm, two_term_polyadic):
        row = _gaussian_integers(1, two_term_polyadic.shape[0], 11)
        answer = mtimes(DeviceArray(row), two_term_polyadic)
        assert isinstance(answer, DeviceArray)
        np.testing.assert_array_equal(answer.array, mtimes(row, two_term_polyadic))
        np.testing.assert_array_equal(answer.array, row @ _dense(two_term_polyadic))

    def test_a_device_scalar_gives_a_polyadic(self, device_backend, two_term_polyadic):
        answer = mtimes(two_term_polyadic, DeviceArray(np.array(2.0 - 1j)))
        assert isinstance(answer, Polyadic)
        np.testing.assert_array_equal(_dense(answer), _dense(mtimes(two_term_polyadic, np.array(2.0 - 1j))))

    def test_the_infix_form_reaches_the_same_branch(self, device_backend, two_term_polyadic):
        column = _gaussian_integers(two_term_polyadic.shape[1], 1, 13)
        answer = two_term_polyadic @ DeviceArray(column)
        assert isinstance(answer, DeviceArray)
        np.testing.assert_array_equal(answer.array, _dense(two_term_polyadic) @ column)


class TestOnCuPy:
    """The same products with CuPy arrays. Skipped where CuPy or a device is absent."""

    def test_a_polyadic_times_a_cupy_column_and_a_cupy_row(self, monkeypatch, two_term_polyadic):
        cupy = install_cupy_backend(monkeypatch)
        column = _gaussian_integers(two_term_polyadic.shape[1], 1, 7)
        row = _gaussian_integers(1, two_term_polyadic.shape[0], 11)
        right = mtimes(two_term_polyadic, cupy.asarray(column))
        left = mtimes(cupy.asarray(row), two_term_polyadic)
        assert isinstance(right, cupy.ndarray) and isinstance(left, cupy.ndarray)
        np.testing.assert_array_equal(cupy.asnumpy(right), _dense(two_term_polyadic) @ column)
        np.testing.assert_array_equal(cupy.asnumpy(left), row @ _dense(two_term_polyadic))


def _eight_cpus_and_one_worker_asked_for(monkeypatch):
    """Eight CPUs, as os.sched_getaffinity reports them, and a create() given sys['parallel'] = ['processes', 1]
    while no pool runs, outside a worker and with parallel runs allowed."""
    import os

    from spintropy import create

    monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
    monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(8)))
    parallel_module._shutdown_pool()
    create(
        {'magnet': 5.9, 'isotopes': ['1H', '1H'], 'output': 'hush', 'parallel': ['processes', 1]},
        {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[None, 10.0], [None, None]]}},
    )


def test_one_worker_asked_for_narrows_the_pool_and_not_the_core_term_threads(monkeypatch):
    """create.m sets the head process to maxNumCompThreads(feature('numcores')) whatever sys.parallel asks for: the
    pool is one worker wide, and the core terms in this process still take the full window of four threads."""
    from spintropy import poolsize

    _eight_cpus_and_one_worker_asked_for(monkeypatch)

    assert poolsize() == 1
    assert mtimes_module._core_thread_count(_opium_terms(7), np.empty(5_000_000, complex)) == 4


# --------------------------------------------------------------------------
# Implicit cores
# --------------------------------------------------------------------------

A23 = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])
C22 = np.array([[1, 1j], [2, 0]])
D23 = np.array([[1, 0, 2], [0, 3j, 1]])
IMPLICIT_REFERENCE = np.kron(A23, A2) + np.kron(C22, D23)
X62 = np.arange(1, 13).reshape(6, 2, order='F') + 1j * np.sin(np.arange(1, 13)).reshape(6, 2, order='F')
Y42 = np.arange(1, 9).reshape(4, 2, order='F') - 1j * np.cos(np.arange(1, 9)).reshape(4, 2, order='F')


def _implicit(matrix=A23):
    """An implicit core description that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def _implicit_polyadic():
    """kron(A23,A2) + kron(C22,D23), a 4x6 matrix whose first core is implicit."""
    return Polyadic([[_implicit(), A2], [C22, D23]])


def _small():
    """The polyadic of one implicit core."""
    return Polyadic([[_implicit()]])


class TestImplicitCores:
    """A core given as an action is applied through `kronm`, with the dimensions the constructor stored. Every
    expected product is a dense NumPy product of the matrix behind the action."""

    def test_a_polyadic_with_an_implicit_core_times_a_full_matrix(self):
        product = mtimes(_implicit_polyadic(), X62)

        assert product.shape == (4, 2)
        np.testing.assert_allclose(product, IMPLICIT_REFERENCE @ X62, rtol=1e-14, atol=0)

    def test_a_flat_state_comes_back_flat(self):
        product = mtimes(_implicit_polyadic(), X62[:, 0].copy())

        assert product.shape == (4,)
        np.testing.assert_allclose(product, IMPLICIT_REFERENCE @ X62[:, 0], rtol=1e-14, atol=0)

    def test_a_real_product_comes_back_real(self):
        real_matrix = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]])

        product = mtimes(Polyadic([[_implicit(real_matrix), A2]]), np.ones((6, 1)))

        assert product.dtype == np.float64
        assert np.array_equal(product, np.kron(real_matrix, A2) @ np.ones((6, 1)))

    def test_a_full_matrix_on_the_left_takes_the_adjoint_route(self):
        """`Y.'*p` and `ones(1,4)*p`: the `.m` computes them as `(p'*Y')'`, through the stored adjoint."""
        np.testing.assert_allclose(mtimes(Y42.T, _implicit_polyadic()), Y42.T @ IMPLICIT_REFERENCE, rtol=1e-14, atol=0)
        np.testing.assert_allclose(
            mtimes(np.ones((1, 4)), _implicit_polyadic()), np.ones((1, 4)) @ IMPLICIT_REFERENCE, rtol=1e-14, atol=0
        )

    def test_the_implicit_core_in_the_last_place(self):
        product = mtimes(Polyadic([[A2, _implicit()]]), X62)

        np.testing.assert_allclose(product, np.kron(A2, A23) @ X62, rtol=1e-14, atol=0)

    def test_sparse_affixes_are_attached_and_then_applied(self):
        """`P*L*P` with sparse masks on both sides of an implicit polyadic stays a polyadic, and acts as the product."""
        left = sps.diags([1.0, 0.0, 1.0, 1.0]).tocsc()
        right = sps.diags([1.0, 1.0, 0.0, 1.0, 0.0, 1.0]).tocsc()

        masked = mtimes(mtimes(left, _implicit_polyadic()), right)

        assert isinstance(masked, Polyadic)
        assert len(masked.prefix) == 1 and len(masked.suffix) == 1
        reference = left.toarray() @ IMPLICIT_REFERENCE @ right.toarray()
        np.testing.assert_allclose(mtimes(masked, X62), reference @ X62, rtol=1e-14, atol=0)

    def test_two_polyadics_with_implicit_cores_are_chained_and_not_merged(self):
        """`(p'*p)*X`: MATLAB keeps `p` as one suffix of `p'`, because an action cannot be multiplied core by core."""
        from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose

        polyadic = _implicit_polyadic()

        composed = mtimes(ctranspose(polyadic), polyadic)

        assert isinstance(composed, Polyadic)
        assert len(composed.suffix) == 1
        assert composed.shape == (6, 6)
        np.testing.assert_allclose(
            mtimes(composed, X62), IMPLICIT_REFERENCE.conj().T @ IMPLICIT_REFERENCE @ X62, rtol=1e-13, atol=0
        )

    @pytest.mark.parametrize('implicit_side', ['left', 'right'])
    def test_one_implicit_core_is_enough_to_stop_the_merge(self, implicit_side):
        """Two single-term polyadics of conforming small cores would merge core by core; an action on either side
        chains them instead."""
        square = np.array([[1.0, 2.0], [0.0, 1.0]])
        explicit = Polyadic([[square, A2]])
        implicit = Polyadic([[_implicit(square), A2]])
        first, second = (implicit, explicit) if implicit_side == 'left' else (explicit, implicit)

        composed = mtimes(first, second)

        assert len(composed.suffix) == 1
        reference = np.kron(square, A2) @ np.kron(square, A2)
        np.testing.assert_allclose(mtimes(composed, np.ones((4, 1))), reference @ np.ones((4, 1)), rtol=1e-14, atol=0)

    def test_an_action_beside_a_one_row_core_is_chained_and_not_multiplied(self):
        """A callable has no shape of its own, so beside a core of one row or one column the dimension test alone
        would let the merge through: a column action times a row matrix, and a column matrix times a row action."""
        column = np.array([[1], [2j]])
        row = np.array([[1 + 2j, 3 - 4j]])
        column_core = {'action': lambda x: column @ x, 'adjoint': lambda x: column.conj().T @ x, 'dims': [2, 1]}
        row_core = {'action': lambda x: row @ x, 'adjoint': lambda x: row.conj().T @ x, 'dims': [1, 2]}
        block = np.array([[1.0, 3.0], [2.0, 4.0]])

        action_first = mtimes(Polyadic([[column_core]]), Polyadic([[np.array([[1.0, 2.0]])]]))
        action_second = mtimes(Polyadic([[column]]), Polyadic([[row_core]]))

        for composed in (action_first, action_second):
            assert isinstance(composed, Polyadic)
            assert len(composed.suffix) == 1
            assert composed.shape == (2, 2)
        assert np.array_equal(mtimes(action_first, block), column @ np.array([[1.0, 2.0]]) @ block)
        assert np.array_equal(mtimes(action_second, block), column @ row @ block)

    def test_a_scalar_lands_in_a_matrix_core_and_not_in_the_action(self):
        """`2i*polyadic({{core,opium(2,1)}})`: the opium takes the scalar, and no core is added."""
        scaled = mtimes(2j, Polyadic([[_implicit(), Opium(2, 1)]]))

        assert len(scaled.cores[0]) == 2
        assert callable(scaled.cores[0][0])
        assert isinstance(scaled.cores[0][1], Opium) and scaled.cores[0][1].coeff == 2j
        np.testing.assert_allclose(mtimes(scaled, X62), 2j * np.kron(A23, np.eye(2)) @ X62, rtol=1e-14, atol=0)

    def test_a_scalar_beside_actions_alone_becomes_a_core_of_its_own(self):
        """`3i*small`: MATLAB's term is the function handle and a 1x1 double, 3i, with no stored dimensions."""
        scaled = mtimes(3j, _small())

        assert len(scaled.cores[0]) == 2
        assert callable(scaled.cores[0][0])
        assert isinstance(scaled.cores[0][1], np.ndarray) and scaled.cores[0][1].shape == (1, 1)
        assert scaled.cores[0][1][0, 0] == 3j
        assert scaled.core_dims == [[[2, 3], None]]
        assert scaled.core_adj[0][1] is None
        assert scaled.shape == (2, 3)
        np.testing.assert_allclose(mtimes(scaled, np.ones((3, 2))), 3j * A23 @ np.ones((3, 2)), rtol=1e-14, atol=0)

    def test_a_second_scalar_lands_in_the_core_the_first_one_made(self):
        """`2*(3i*small)`: still two cores in MATLAB, the second now 6i."""
        scaled = mtimes(2, mtimes(3j, _small()))

        assert len(scaled.cores[0]) == 2
        assert scaled.cores[0][1][0, 0] == 6j
        np.testing.assert_allclose(mtimes(scaled, np.ones((3, 2))), 6j * A23 @ np.ones((3, 2)), rtol=1e-14, atol=0)

    def test_a_unit_scalar_becomes_a_unit_opium_beside_the_action(self):
        """`1*small`: MATLAB's term is the function handle and an opium."""
        scaled = mtimes(1, _small())

        assert callable(scaled.cores[0][0])
        assert isinstance(scaled.cores[0][1], Opium) and scaled.cores[0][1].dim == 1

    def test_a_scalar_on_the_right_reuses_the_left_scalar_branch(self):
        """`small*2`: three columns, so the scalar scales; MATLAB's term is the function handle and a double."""
        scaled = mtimes(_small(), 2)

        assert isinstance(scaled, Polyadic)
        assert callable(scaled.cores[0][0]) and scaled.cores[0][1][0, 0] == 2
        np.testing.assert_allclose(mtimes(scaled, np.ones((3, 1))), 2 * A23 @ np.ones((3, 1)), rtol=1e-14, atol=0)

    def test_a_zero_scalar_gives_a_zero_matrix_of_the_stored_size(self):
        """`0*small` is a 2x3 sparse zero in MATLAB: the term and its metadata go together."""
        zero = mtimes(0, _small())

        assert sps.issparse(zero) and zero.shape == (2, 3) and zero.nnz == 0

    def test_scaling_then_conjugate_transposing_a_singleton(self):
        """`(polyadic({{core}})*2*1i)'*ones(2,1)` is `(A*2i)'*ones(2,1)`."""
        from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose

        scaled = ctranspose(mtimes(mtimes(_small(), 2), 1j))

        np.testing.assert_allclose(
            mtimes(scaled, np.ones((2, 1))), (A23 * 2j).conj().T @ np.ones((2, 1)), rtol=1e-14, atol=0
        )

    def test_a_scalar_implicit_operator_acts_on_a_scalar_state(self):
        """`scalar_poly*1` and `scalar_poly*sparse(1)` are 2i in MATLAB: a 1x1 block the action is applied to,
        not a coefficient that scales the object."""
        scalar_polyadic = Polyadic([[{'action': lambda x: 2j * x, 'adjoint': lambda x: -2j * x, 'dims': [1, 1]}]])

        for state in (1, np.array([[1.0]]), sps.csr_matrix([[1.0]])):
            product = mtimes(scalar_polyadic, state)
            assert isinstance(product, np.ndarray) and product.shape == (1, 1)
            assert product[0, 0] == 2j

    def test_scalar_implicit_operators_compose_as_actions(self):
        """`(scalar_poly*scalar_poly)*ones(1,2)` is -4, and a column operator after a scalar one is `2i*column`."""
        scalar_polyadic = Polyadic([[{'action': lambda x: 2j * x, 'adjoint': lambda x: -2j * x, 'dims': [1, 1]}]])
        column = np.array([[1], [2j]])
        column_polyadic = Polyadic(
            [[{'action': lambda x: column @ x, 'adjoint': lambda x: column.conj().T @ x, 'dims': [2, 1]}]]
        )

        squared = mtimes(mtimes(scalar_polyadic, scalar_polyadic), np.ones((1, 2)))
        chained = mtimes(mtimes(column_polyadic, scalar_polyadic), np.ones((1, 2)))

        assert np.array_equal(squared, -4 * np.ones((1, 2)))
        assert np.array_equal(chained, 2j * column @ np.ones((1, 2)))
        assert np.array_equal(mtimes(column_polyadic, sps.csr_matrix([[2.0]])), 2 * column)

    def test_an_implicit_term_keeps_the_product_out_of_the_threads(self, monkeypatch):
        """With eight CPUs and no work threshold, matrix terms go to the threads and a term with an action does not."""
        matrix_product, matrix_spy = _gated_product(monkeypatch, Polyadic([[A23, A2], [C22, D23]]), X62, 8)
        implicit_product, implicit_spy = _gated_product(monkeypatch, _implicit_polyadic(), X62, 8)

        assert matrix_spy.calls == 1
        assert implicit_spy.calls == 0
        np.testing.assert_allclose(implicit_product, matrix_product, rtol=1e-14, atol=0)

    def test_the_callers_polyadic_keeps_its_action(self):
        """MATLAB passes by value: a product leaves the stored callable, dimensions and adjoint as they were."""
        polyadic = _implicit_polyadic()
        action, adjoint = polyadic.cores[0][0], polyadic.core_adj[0][0]

        mtimes(polyadic, X62)
        mtimes(2j, polyadic)
        mtimes(Y42.T, polyadic)

        assert polyadic.cores[0][0] is action and polyadic.core_adj[0][0] is adjoint
        assert polyadic.core_dims == [[[2, 3], None], [None, None]]


def test_a_scalar_lands_in_an_opium_before_a_matrix():
    """`2*polyadic({{[1 2;3 4],opium(3,1)}})`, MATLAB R2025b: the matrix is unchanged and the opium's coefficient
    is 2, because an opium counts as one element."""
    scaled = mtimes(2, Polyadic([[A2, Opium(3, 1)]]))

    assert np.array_equal(scaled.cores[0][0], A2)
    assert isinstance(scaled.cores[0][1], Opium) and scaled.cores[0][1].coeff == 2


# --------------------------------------------------------------------------
# Single precision
# --------------------------------------------------------------------------

# The operands of the single-precision products that MATLAB R2025b was run on: integers, so every product is exact
S_A1 = np.array([[1.0, 2.0], [3.0, 4.0]])
S_A2 = np.array([[0.0, 1.0j], [-1.0j, 2.0]])
S_B = np.arange(1.0, 9.0).reshape(4, 2, order='F')
S_BC = S_B + 1j * np.flipud(S_B)
S_RHS = np.arange(1.0, 13.0).reshape(6, 2, order='F')

# MATLAB's `polyadic({{A1,A2},{A2,A1}})*single(B)`, `polyadic({{A1,A2}})*single(Bc)`, `single(B')*polyadic({{A1,A2}})`,
# `(polyadic({{single(A1),A2}})*polyadic({{A1,A2}}))*B` and the implicit product of upstream's own check, each of
# class single, column by column
MATLAB_TWO_TERMS = np.array([0, 20, 22, 94, 0, 44, 46, 206]) + 1j * np.array([21, 18, 17, -26, 45, 34, 33, -82])
MATLAB_COMPLEX_BLOCK = np.array([-5, 28, -13, 64, -17, 64, -41, 148]) + 1j * np.array([10, 3, 22, 11, 22, 15, 50, 39])
MATLAB_ON_THE_LEFT = np.array([0, 0, 28, 60, 0, 0, 40, 88]) + 1j * np.array([-14, -30, 10, 26, -20, -44, 14, 38])
MATLAB_MERGED = np.array([37, 270, 81, 590, 105, 610, 229, 1330]) + 1j * np.array(
    [108, -74, 236, -162, 244, -210, 532, -458]
)
MATLAB_IMPLICIT = np.array([22, 28, 34, 44, 58, 64, 94, 104]) + 1j * np.array([-1, 0, 5, 8, 5, 6, 23, 26])

# MATLAB's `(2*polyadic({{single(A1),A2}}))*B`, of class single, row by row
MATLAB_DOUBLE_NUMBER_SINGLE_CORE = np.array([[0, 0], [40, 88], [0, 0], [88, 200]]) + 1j * np.array(
    [[20, 44], [-14, -38], [44, 100], [-30, -86]]
)

# MATLAB's `(2*polyadic({{single(A1),A2},{A1,single(A2)}}))*B`, of class single, row by row
MATLAB_DOUBLE_NUMBER_TWO_TERMS = np.array([[0, 0], [80, 176], [0, 0], [176, 400]]) + 1j * np.array(
    [[40, 88], [-28, -76], [88, 200], [-60, -172]]
)


def _single(array):
    """An array in single precision, real or complex as it was."""
    return array.astype(np.complex64 if np.iscomplexobj(array) else np.float32)


def _s_action(x):
    return S_A1 @ x


def _s_adjoint(x):
    return S_A1.conj().T @ x


def _s_polyadic():
    """kron(S_A1, S_A2), in double precision."""
    return Polyadic([[S_A1, S_A2]])


def _s_implicit():
    """kron(S_A1, eye(2)), its first core an action."""
    return Polyadic([[{'action': _s_action, 'adjoint': _s_adjoint, 'dims': [2, 2]}, Opium(2, 1)]])


def _s_column():
    """kron([1;2],[3;4]), a polyadic of one column."""
    return Polyadic([[np.array([[1.0], [2.0]]), np.array([[3.0], [4.0]])]])


S_KRON = np.kron(S_A1, S_A2)
S_EYE = np.kron(S_A1, np.eye(2))

# Each product MATLAB R2025b returned as class single, with whether MATLAB's answer was real, the product as the
# port spells it, and the double-precision matrix it must equal exactly
SINGLE_PRODUCTS = {
    'a single block': (False, lambda: mtimes(_s_polyadic(), _single(S_B)), S_KRON @ S_B),
    'a single complex block': (False, lambda: mtimes(_s_polyadic(), _single(S_BC)), S_KRON @ S_BC),
    'sparse cores and a single block': (
        False,
        lambda: mtimes(Polyadic([[sps.csc_matrix(S_A1), sps.csc_matrix(S_A2)]]), _single(S_B)),
        S_KRON @ S_B,
    ),
    'two terms and a single block': (
        False,
        lambda: mtimes(Polyadic([[S_A1, S_A2], [S_A2, S_A1]]), _single(S_B)),
        (S_KRON + np.kron(S_A2, S_A1)) @ S_B,
    ),
    'an opium core and a single block': (
        True,
        lambda: mtimes(Polyadic([[S_A1, Opium(2, 1)]]), _single(S_B)),
        S_EYE @ S_B,
    ),
    'an implicit core and a single block': (True, lambda: mtimes(_s_implicit(), _single(S_B)), S_EYE @ S_B),
    'an implicit core and a single complex block': (
        False,
        lambda: mtimes(_s_implicit(), _single(S_BC)),
        S_EYE @ S_BC,
    ),
    'a single block on the left': (False, lambda: mtimes(_single(S_B.T), _s_polyadic()), S_B.T @ S_KRON),
    'a single block on the left of an implicit core': (
        True,
        lambda: mtimes(_single(S_B.T), _s_implicit()),
        S_B.T @ S_EYE,
    ),
    'one single core and a double block': (
        False,
        lambda: mtimes(Polyadic([[_single(S_A1), S_A2]]), S_B),
        S_KRON @ S_B,
    ),
    'single cores and a double block': (
        False,
        lambda: mtimes(Polyadic([[_single(S_A1), _single(S_A2)]]), S_B),
        S_KRON @ S_B,
    ),
    'a single prefix and a double block': (
        False,
        lambda: mtimes(prefix(_single(2 * np.eye(4)), _s_polyadic()), S_B),
        2 * S_KRON @ S_B,
    ),
    'a single suffix and a double block': (
        False,
        lambda: mtimes(suffix(_s_polyadic(), _single(2 * np.eye(4))), S_B),
        2 * S_KRON @ S_B,
    ),
    'a single opium coefficient and a double block': (
        True,
        lambda: mtimes(Polyadic([[S_A1, Opium(2, np.float32(2))]]), S_B),
        2 * S_EYE @ S_B,
    ),
    'a single unit opium and a double block': (
        True,
        lambda: mtimes(Polyadic([[S_A1, Opium(2, np.float32(1))]]), S_B),
        S_EYE @ S_B,
    ),
    'a single number on the left, then a double block': (
        False,
        lambda: mtimes(mtimes(np.float32(2), _s_polyadic()), S_B),
        2 * S_KRON @ S_B,
    ),
    'a single number on the right, then a double block': (
        False,
        lambda: mtimes(mtimes(_s_polyadic(), np.float32(2)), S_B),
        2 * S_KRON @ S_B,
    ),
    'a single number times sparse cores, then a double block': (
        False,
        lambda: mtimes(mtimes(np.float32(2), Polyadic([[sps.csc_matrix(S_A1), sps.csc_matrix(S_A2)]])), S_B),
        2 * S_KRON @ S_B,
    ),
    'a single number times an opium core, then a double block': (
        True,
        lambda: mtimes(mtimes(np.float32(2), Polyadic([[S_A1, Opium(2, 1)]])), S_B),
        2 * S_EYE @ S_B,
    ),
    'a single number times an implicit core, then a double block': (
        True,
        lambda: mtimes(mtimes(np.float32(2), _s_implicit()), S_B),
        2 * S_EYE @ S_B,
    ),
    'a single core merged with a double one, then a double block': (
        False,
        lambda: mtimes(mtimes(Polyadic([[_single(S_A1), S_A2]]), _s_polyadic()), S_B),
        S_KRON @ S_KRON @ S_B,
    ),
    'one column times a single number': (
        True,
        lambda: mtimes(_s_column(), np.float32(2)),
        np.array([[6.0], [8.0], [12.0], [16.0]]),
    ),
    'a single column': (False, lambda: mtimes(_s_polyadic(), _single(S_B[:, [0]])), S_KRON @ S_B[:, [0]]),
    'one element times a single number': (
        True,
        lambda: mtimes(Polyadic([[np.array([[3.0]])]]), np.float32(2)),
        np.array([[6.0]]),
    ),
    'a nested single core and a double block': (
        False,
        lambda: mtimes(Polyadic([[Polyadic([[_single(S_A1)]]), S_A2]]), S_B),
        S_KRON @ S_B,
    ),
    'an imaginary part that cancels': (
        True,
        lambda: mtimes(Polyadic([[1j * np.eye(2), 1j * np.eye(2)]]), _single(S_B)),
        -S_B,
    ),
    'a single sparse suffix and a double block': (
        False,
        lambda: mtimes(mtimes(_s_polyadic(), sps.csc_matrix(_single(2 * np.eye(4)))), S_B),
        2 * S_KRON @ S_B,
    ),
    'a single sparse prefix and a double block': (
        False,
        lambda: mtimes(mtimes(sps.csc_matrix(_single(2 * np.eye(4))), _s_polyadic()), S_B),
        2 * S_KRON @ S_B,
    ),
    'a one-element single sparse state': (
        True,
        lambda: mtimes(_s_column(), sps.csc_matrix(np.array([[2.0]], dtype=np.float32))),
        np.array([[6.0], [8.0], [12.0], [16.0]]),
    ),
    'single cores and a single complex block': (
        False,
        lambda: mtimes(Polyadic([[_single(S_A1), _single(S_A2)]]), _single(S_BC)),
        S_KRON @ S_BC,
    ),
}


class TestSinglePrecision:
    """A product with a single-precision operand is single precision, as MATLAB's is.

    MATLAB R2025b returned class single for every product of SINGLE_PRODUCTS, and real or complex as the table
    says. NumPy promotes a single beside a double to double, so each of these was float64 or complex128 before the
    product followed the precision of its operands.
    """

    @pytest.mark.parametrize('name', sorted(SINGLE_PRODUCTS))
    def test_the_product_is_single_and_real_or_complex_as_matlabs_is(self, name):
        matlab_is_real, product, reference = SINGLE_PRODUCTS[name]
        answer = product()

        assert answer.dtype == (np.float32 if matlab_is_real else np.complex64)
        assert answer.shape == reference.shape
        assert np.array_equal(answer, reference)

    @pytest.mark.parametrize(
        ('name', 'matlab'),
        [
            ('two terms and a single block', MATLAB_TWO_TERMS.reshape(4, 2, order='F')),
            ('a single complex block', MATLAB_COMPLEX_BLOCK.reshape(4, 2, order='F')),
            ('a single block on the left', MATLAB_ON_THE_LEFT.reshape(2, 4, order='F')),
            ('a single core merged with a double one, then a double block', MATLAB_MERGED.reshape(4, 2, order='F')),
        ],
    )
    def test_the_values_are_the_ones_matlab_returned(self, name, matlab):
        answer = SINGLE_PRODUCTS[name][1]()

        assert answer.dtype == np.complex64
        assert np.array_equal(answer, matlab)

    def test_the_implicit_product_of_the_upstream_check_is_single(self):
        """`implicit*single(rhs)` with the 2x3 action of the upstream test: class single, and the explicit product."""
        implicit = Polyadic([[_implicit(), Opium(2, 1)]])
        answer = mtimes(implicit, _single(S_RHS))

        assert answer.dtype == np.complex64
        assert np.array_equal(answer, MATLAB_IMPLICIT.reshape(4, 2, order='F'))
        assert np.array_equal(answer, np.kron(A23, np.eye(2)) @ S_RHS)

    def test_a_double_product_stays_double(self):
        assert mtimes(_s_polyadic(), S_B).dtype == np.complex128
        assert mtimes(Polyadic([[S_A1, Opium(2, 1)]]), S_B).dtype == np.float64
        assert mtimes(S_B.T, _s_polyadic()).dtype == np.complex128
        assert mtimes(_s_implicit(), S_BC).dtype == np.complex128

    def test_a_single_number_leaves_the_core_it_lands_in_single(self):
        """MATLAB's cores after `single(2)*P`: single beside double; sparse single; and an opium with a single
        coefficient where an opium is the smallest core."""
        dense = mtimes(np.float32(2), _s_polyadic())
        on_the_right = mtimes(_s_polyadic(), np.float32(2))
        sparse = mtimes(np.float32(2), Polyadic([[sps.csc_matrix(S_A1), sps.csc_matrix(S_A2)]]))
        opium = mtimes(np.float32(2), Polyadic([[S_A1, Opium(2, 1)]]))
        implicit = mtimes(np.float32(2), _s_implicit())

        assert [core.dtype for core in dense.cores[0]] == [np.float32, np.complex128]
        assert [core.dtype for core in on_the_right.cores[0]] == [np.float32, np.complex128]
        assert np.array_equal(dense.cores[0][0], 2 * S_A1) and np.array_equal(dense.cores[0][1], S_A2)
        assert sps.issparse(sparse.cores[0][0]) and sparse.cores[0][0].dtype == np.float32
        assert sps.issparse(sparse.cores[0][1]) and sparse.cores[0][1].dtype == np.complex128
        assert opium.cores[0][0].dtype == np.float64
        assert isinstance(opium.cores[0][1].coeff, np.float32) and opium.cores[0][1].coeff == 2
        assert callable(implicit.cores[0][0])
        assert isinstance(implicit.cores[0][1].coeff, np.float32) and implicit.cores[0][1].coeff == 2

    def test_a_single_one_element_array_scales_as_the_single_number_does(self):
        scaled = mtimes(np.array([[2.0]], dtype=np.float32), _s_polyadic())

        assert [core.dtype for core in scaled.cores[0]] == [np.float32, np.complex128]
        assert mtimes(scaled, S_B).dtype == np.complex64

    def test_a_complex_single_number_leaves_a_complex_single_core(self):
        scaled = mtimes(np.complex64(2j), Polyadic([[S_A1, np.arange(1.0, 10.0).reshape(3, 3)]]))

        assert scaled.cores[0][0].dtype == np.complex64
        assert np.array_equal(scaled.cores[0][0], 2j * S_A1)
        assert scaled.cores[0][1].dtype == np.float64

    def test_a_double_number_leaves_every_core_double(self):
        scaled = mtimes(np.float64(2), _s_polyadic())

        assert [core.dtype for core in scaled.cores[0]] == [np.float64, np.complex128]

    @pytest.mark.parametrize(
        'number', [np.float64(2.0), 2.0, np.array([[2.0]])], ids=['numpy double', 'python double', '1x1 double']
    )
    @pytest.mark.parametrize('side', ['left', 'right'])
    def test_a_double_number_leaves_a_single_core_single(self, number, side):
        """`2*polyadic({{single(A1),A2}})` and `polyadic({{single(A1),A2}})*2`, MATLAB R2025b: the cores are single
        and double, and the product with a double block is complex single, the numbers below.

        NumPy 2 promotes a float32 array beside a NumPy float64 to float64, and beside a Python float it does not.
        """
        single_cored = Polyadic([[_single(S_A1), S_A2]])
        scaled = mtimes(number, single_cored) if side == 'left' else mtimes(single_cored, number)
        product = mtimes(scaled, S_B)

        assert [core.dtype for core in scaled.cores[0]] == [np.float32, np.complex128]
        assert np.array_equal(scaled.cores[0][0], 2 * S_A1) and np.array_equal(scaled.cores[0][1], S_A2)
        assert product.dtype == np.complex64
        assert np.array_equal(product, MATLAB_DOUBLE_NUMBER_SINGLE_CORE)

    def test_a_double_number_leaves_a_single_opium_coefficient_single(self):
        """`2*polyadic({{A1,opium(2,single(1))}})`, MATLAB R2025b: the opium's coefficient is single, and the product
        with a double block is the real single `[14 38;20 44;30 86;44 100]`."""
        scaled = mtimes(np.float64(2), Polyadic([[S_A1, Opium(2, np.float32(1))]]))
        product = mtimes(scaled, S_B)

        assert np.array_equal(scaled.cores[0][0], S_A1) and scaled.cores[0][0].dtype == np.float64
        assert isinstance(scaled.cores[0][1].coeff, np.float32) and scaled.cores[0][1].coeff == 2
        assert product.dtype == np.float32
        assert np.array_equal(product, np.array([[14.0, 38.0], [20.0, 44.0], [30.0, 86.0], [44.0, 100.0]]))

    def test_a_complex_double_number_leaves_a_complex_single_core(self):
        """`2i*polyadic({{single(A1),A2}})`, MATLAB R2025b: the scaled core is complex single, the other is double,
        and the product with a double block is single."""
        scaled = mtimes(np.complex128(2j), Polyadic([[_single(S_A1), S_A2]]))

        assert [core.dtype for core in scaled.cores[0]] == [np.complex64, np.complex128]
        assert np.array_equal(scaled.cores[0][0], 2j * S_A1)
        assert mtimes(scaled, S_B).dtype == np.complex64

    def test_a_double_number_leaves_a_sparse_single_core_sparse_and_single(self):
        """`2*polyadic({{sparse(single(A1)),A2}})`, MATLAB R2025b: the scaled core is a sparse single, and the
        product with a double block is single."""
        scaled = mtimes(np.float64(2), Polyadic([[sps.csc_matrix(_single(S_A1)), S_A2]]))

        assert sps.issparse(scaled.cores[0][0]) and scaled.cores[0][0].dtype == np.float32
        assert np.array_equal(scaled.cores[0][0].toarray(), 2 * S_A1)
        assert mtimes(scaled, S_B).dtype == np.complex64

    @pytest.mark.parametrize(
        'scale',
        [
            lambda p: np.float64(2.0) * p,
            lambda p: p * np.float64(2.0),
            lambda p: mtimes(np.float64(2.0), p),
            lambda p: mtimes(p, np.float64(2.0)),
        ],
        ids=['2*P', 'P*2', 'mtimes(2,P)', 'mtimes(P,2)'],
    )
    def test_a_double_number_keeps_each_terms_smallest_core_in_its_own_precision(self, scale):
        """`2*polyadic({{single(A1),A2},{A1,single(A2)}})` and the same polyadic `*2`, MATLAB R2025b: the cores are
        single, double, double and single, and the product with a double block is single,
        `MATLAB_DOUBLE_NUMBER_TWO_TERMS`.

        `mtimes.m` multiplies the smallest core of each term, the first of two of four elements, and MATLAB's double
        times single is single while its double times double is double: the first term's scaled core stays single
        and the second term's stays double, whatever the rest of the polyadic holds. The product is the sum of the
        two terms, `4*kron(A1,A2)*B`.
        """
        two_terms = Polyadic([[_single(S_A1), S_A2], [S_A1, _single(S_A2)]])

        scaled = scale(two_terms)
        product = mtimes(scaled, S_B)

        assert [[core.dtype for core in term] for term in scaled.cores] == [
            [np.float32, np.complex128],
            [np.float64, np.complex64],
        ]
        assert all(np.array_equal(term[0], 2 * S_A1) and np.array_equal(term[1], S_A2) for term in scaled.cores)
        assert product.dtype == np.complex64
        assert np.array_equal(product, MATLAB_DOUBLE_NUMBER_TWO_TERMS)
        assert np.array_equal(MATLAB_DOUBLE_NUMBER_TWO_TERMS, 4 * S_KRON @ S_B)

    def test_a_single_core_merged_with_a_double_one_is_single(self):
        """MATLAB's cores after `polyadic({{single(A1),A2}})*polyadic({{A1,A2}})`: single, then double."""
        merged = mtimes(Polyadic([[_single(S_A1), S_A2]]), _s_polyadic())

        assert [core.dtype for core in merged.cores[0]] == [np.float32, np.complex128]
        assert np.array_equal(merged.cores[0][0], S_A1 @ S_A1)

    def test_a_single_opium_beside_a_polyadic_is_a_single_matrix(self):
        answer = mtimes(Opium(4, np.float32(2)), _s_polyadic())

        assert answer.dtype == np.complex64
        assert np.array_equal(answer, 2 * S_KRON)
        assert mtimes(Opium(4, 2), _s_polyadic()).dtype == np.complex128

    def test_the_product_is_the_double_product_rounded_once(self):
        """The cores and the block are multiplied in double precision and the result is rounded to single."""
        core = np.array([[1.0 / 3.0, 0.1], [0.7, 1.0 / 7.0]])
        block = _single(np.array([[1.0, 0.3], [0.2, 0.9], [1.5, 0.6], [0.4, 1.1]]))
        answer = mtimes(Polyadic([[core, core]]), block)
        in_double = np.kron(core, core) @ block.astype(np.float64)

        assert answer.dtype == np.float32
        np.testing.assert_allclose(answer, in_double, rtol=1e-6, atol=0)
        assert np.array_equal(answer, mtimes(Polyadic([[core, core]]), block.astype(np.float64)).astype(np.float32))

    def test_the_operands_keep_their_precision(self):
        polyadic, block = _s_polyadic(), _single(S_B)
        single_cored = Polyadic([[_single(S_A1), S_A2]])

        mtimes(polyadic, block)
        mtimes(np.float32(2), polyadic)
        mtimes(single_cored, S_B)

        assert [core.dtype for core in polyadic.cores[0]] == [np.float64, np.complex128]
        assert block.dtype == np.float32
        assert [core.dtype for core in single_cored.cores[0]] == [np.float32, np.complex128]

    def test_the_infix_form_is_single_too(self):
        assert (_s_polyadic() @ _single(S_B)).dtype == np.complex64
        assert (_single(S_B.T) @ _s_polyadic()).dtype == np.complex64


class TestTwoChainedPolyadicsLeaveTheRightOneAlone:
    """Two polyadics that cannot merge are chained, and simplifying the chain must not reach the caller's operand.

    MATLAB passes by value. The right operand goes into the chain as a copy (`KEEP: 2c2762a1ea906617c03d44`):
    handed over as it was, its own terms were simplified in place, so the caller's polyadic lost cores, and one
    whose terms all vanish was left with no term at all and no size.
    """

    @staticmethod
    def _two_opium_terms():
        return Polyadic([[S_A1, Opium(4, 2.0)], [Opium(2, 3.0), Opium(4, 0.5)]])

    def test_the_right_operand_keeps_its_cores(self):
        left, right = (
            Polyadic([[S_A1, np.arange(1.0, 17.0).reshape(4, 4)], [S_A1, np.eye(4)[::-1]]]),
            self._two_opium_terms(),
        )
        mtimes(left, right)

        assert [len(term) for term in right.cores] == [2, 2]
        assert [core.dim for core in right.cores[1]] == [2, 4]
        assert right.core_dims == [[None, None], [None, None]]

    def test_the_same_product_twice_is_the_same_matrix(self):
        left, right = (
            Polyadic([[S_A1, np.arange(1.0, 17.0).reshape(4, 4)], [S_A1, np.eye(4)[::-1]]]),
            self._two_opium_terms(),
        )
        block = np.arange(1.0, 17.0).reshape(8, 2, order='F')
        first = mtimes(mtimes(left, right), block)
        second = mtimes(mtimes(left, right), block)

        assert np.array_equal(first, second)
        assert np.array_equal(first, _dense(left) @ (_dense(self._two_opium_terms()) @ block))

    def test_a_right_operand_whose_terms_vanish_keeps_its_size(self):
        left = Polyadic([[np.array([[2.0]])], [np.array([[3.0]])]])
        right = Polyadic([[np.array([[0.5]])], [sps.csc_matrix((1, 1))], [Opium(1, 2.0)]])
        mtimes(left, right)

        assert len(right.cores) == 3
        assert right.shape == (1, 1)
        assert np.array_equal(mtimes(mtimes(left, right), np.array([[1.0]])), np.array([[12.5]]))
