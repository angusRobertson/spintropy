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


def test_a_0d_array_scales_a_polyadic_of_one_column_or_one_row():
    """A 0-d array has no full-matrix branch to fall back on, at any size of polyadic."""
    column = Polyadic([[np.array([[1.0], [2.0]]), np.array([[1.0], [0.0]])]])
    row = Polyadic([[np.array([[1.0, 2.0]]), np.array([[1.0, 0.0]])]])

    assert np.array_equal(_dense(mtimes(column, np.array(2.0))), np.array([[2.0], [0.0], [4.0], [0.0]]))
    assert np.array_equal(_dense(mtimes(np.array(2.0), row)), np.array([[2.0, 0.0, 4.0, 0.0]]))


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

    # The sparse branch, which attaches the multiplier
    assert len(mtimes(column, sps.csr_matrix([[2.0]])).suffix) == 1
    assert len(mtimes(sps.csr_matrix([[2.0]]), row).prefix) == 1
    assert np.array_equal(_dense(mtimes(column, sps.csr_matrix([[2.0]]))), column_matrix)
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
    assert float(answer.cores[0][0]) == float(from_the_number.cores[0][0]) == 4.0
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
