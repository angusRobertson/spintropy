"""Tests for kernel/overloads/polyadic/polyadic.py.

SCOPE31-PARTIAL: pins operator dispatch with a NumPy array on the left and the
`isnumeric` / `ismatrix` predicates that grumblers dispatch to.

Target: src/spintropy/kernel/overloads/polyadic/polyadic.py

MATLAB sends `A*P`, `A+P` and `A-P`, with `A` a double matrix, to the
`@polyadic` methods, because a classdef object outranks a built-in class. In
Python the left operand's operator runs first, and `np.ndarray`'s runs a ufunc
over whatever it is handed. Without `__array_ufunc__` or `__array_priority__`
on `Polyadic`, NumPy coerces it to a 0-d object array: `M @ P` raises NumPy's
gufunc error before `Polyadic.__rmatmul__` is reached, and `M + P` / `M - P`
return a 4x4 `dtype=object` array holding sixteen polyadics, without error.

Ground truth from MATLAB R2026a, with only the `@polyadic` and `@opium`
overloads on the path, no `create()`:

    P=polyadic({{A2,B2}}); M=reshape(1:16,4,4);
    R1=M*P;  class(R1)  ->  double     norm(full(R1)-M*kron(A2,B2),1)     ->  0
    R2=M+P;  class(R2)  ->  polyadic   norm(full(R2)-(M+kron(A2,B2)),1)   ->  0
    R3=M-P;  class(R3)  ->  polyadic   norm(full(R3)-(M-kron(A2,B2)),1)   ->  0
    M.*P                ->  error: Invalid data type. Argument must be
                                   numeric, char, or logical.

The *value* of `M @ P` is asserted in `test_mtimes.py`. What this file owns is
that the call gets there, with MATLAB's operand order.

**A NumPy scalar on the left must still give a polyadic.** With the deferral,
`__radd__` / `__rsub__` receive the NumPy scalar itself, not the Python number
NumPy's object ufunc would hand them, so `plus` must take it as a scalar or
`np.int64(2) + P` raises `IndexError`. MATLAB R2026a gives a
polyadic for `2+P` and `single(2)+P`, and errors for `int64` and `logical`
scalars.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.overloads.polyadic.mtimes as mtimes_module
from spintropy import Polyadic
from spintropy.kernel.overloads.polyadic.full import full

A2 = np.array([[1.0, 2.0], [3.0, 4.0]])
B2 = np.array([[0.0, 1.0], [1.0, 0.0]])
M4 = np.arange(1.0, 17.0).reshape(4, 4, order='F')


@pytest.fixture
def poly():
    """kron(A2, B2) as a one-term polyadic."""
    return Polyadic([[A2, B2]])


def test_the_constructor_stores_cores_and_empty_affixes(poly):
    """The `.m`'s constructor, with `prefix={}` and `suffix={}` defaults."""
    assert len(poly.cores) == 1
    assert len(poly.cores[0]) == 2
    assert np.array_equal(poly.cores[0][0], A2)
    assert np.array_equal(poly.cores[0][1], B2)
    assert poly.prefix == []
    assert poly.suffix == []
    assert poly.shape == (4, 4)


def test_the_constructor_rejects_cores_that_are_not_lists():
    """The `.m`'s grumble on the cores."""
    not_a_list: Any = (A2, B2)
    not_lists: Any = [(A2, B2)]

    with pytest.raises(ValueError, match='cores must be a list'):
        Polyadic(not_a_list)
    with pytest.raises(ValueError, match='elements of cores must also be lists'):
        Polyadic(not_lists)


def test_polyadics_report_themselves_numeric_matrices(poly):
    """The `.m`'s `isnumeric` and `ismatrix`: both predicates are always true, and grumblers rely on it."""
    assert poly.isnumeric() is True
    assert poly.ismatrix() is True
    assert poly.isfloat() is True
    assert poly.iseye() is False


def test_ndarray_plus_polyadic_is_one_polyadic(poly):
    """MATLAB: `M+P` is a polyadic whose full form is M + kron(A2,B2)."""
    c = M4 + poly

    assert isinstance(c, Polyadic)
    np.testing.assert_allclose(full(c), M4 + np.kron(A2, B2), rtol=0, atol=1e-13)


def test_ndarray_minus_polyadic_is_one_polyadic(poly):
    """MATLAB: `M-P` is a polyadic whose full form is M - kron(A2,B2)."""
    c = M4 - poly

    assert isinstance(c, Polyadic)
    np.testing.assert_allclose(full(c), M4 - np.kron(A2, B2), rtol=0, atol=1e-13)


def test_ndarray_matmul_polyadic_reaches_polyadic_mtimes_in_matlab_order(poly, monkeypatch):
    """MATLAB dispatches `M*P` to `@polyadic/mtimes(M,P)`; NumPy must not intercept it."""
    calls = []

    def recording_mtimes(a, b):
        calls.append((a, b))
        return 'reached'

    monkeypatch.setattr(mtimes_module, 'mtimes', recording_mtimes)

    result = M4 @ poly

    assert result == 'reached'
    assert len(calls) == 1
    assert calls[0][0] is M4
    assert calls[0][1] is poly


def test_ndarray_elementwise_times_polyadic_raises(poly):
    """MATLAB has no `@polyadic/times`, so `M.*P` errors; it must not become an object array."""
    with pytest.raises(TypeError):
        M4 * poly


def test_numpy_ufuncs_refuse_a_polyadic(poly):
    """A polyadic does not take part in ufuncs; the reflected operators are its only route."""
    with pytest.raises(TypeError):
        np.add(M4, poly)


@pytest.mark.parametrize(
    'scalar', [2, 2.0, 2.0j, np.float64(2.0), np.complex128(2.0j), np.int64(2), np.array(2.0), np.array(2.0j)]
)
def test_scalar_times_polyadic_is_still_a_polyadic(poly, scalar):
    """Python and NumPy scalars, and numeric 0-d arrays, on either side reach `mtimes`' scalar branch.

    `mtimes.m`'s first branch takes any `isnumeric(A)&&isscalar(A)` as a scalar, and a 0-d
    array is how NumPy spells a MATLAB scalar.
    """
    left = scalar * poly
    right = poly * scalar

    assert isinstance(left, Polyadic)
    assert isinstance(right, Polyadic)
    np.testing.assert_allclose(full(left), scalar * np.kron(A2, B2), rtol=0, atol=1e-13)
    np.testing.assert_allclose(full(right), scalar * np.kron(A2, B2), rtol=0, atol=1e-13)


def test_sparse_plus_polyadic_is_one_polyadic(poly):
    """SciPy already deferred to `__radd__`; the NumPy fix must not change that."""
    c = sps.csc_matrix(M4) + poly

    assert isinstance(c, Polyadic)
    np.testing.assert_allclose(full(c), M4 + np.kron(A2, B2), rtol=0, atol=1e-13)


NUMPY_SCALARS = [
    np.int64(2),
    np.int32(2),
    np.float32(2.0),
    np.complex64(2.0 + 1.0j),
    np.bool_(True),
    np.float64(2.0),
    np.complex128(2.0 + 1.0j),
]


@pytest.mark.parametrize('scalar', NUMPY_SCALARS, ids=lambda s: type(s).__name__)
def test_numpy_scalar_plus_polyadic_reaches_plus_as_a_scalar(poly, scalar):
    """`s + P` with a NumPy scalar on the left reaches `plus(s, P)`, which takes it as a scalar.

    With `__array_ufunc__ = None`, `__radd__` receives the NumPy scalar itself,
    not the Python number NumPy's object ufunc would make of it, and `plus` must
    take it as MATLAB's `isscalar` does: past its grumble and its shortcuts, to the
    validation of the combined buffer, which refuses a 1x1 term beside a 4x4 one.
    MATLAB R2025b refuses `2+P` with this message.
    """
    with pytest.raises(ValueError, match='terms in the buffered sum have different dimensions'):
        scalar + poly


@pytest.mark.parametrize('scalar', NUMPY_SCALARS, ids=lambda s: type(s).__name__)
def test_numpy_scalar_minus_polyadic_reaches_minus_and_so_plus(poly, scalar):
    """`s - P` with a NumPy scalar on the left reaches `minus(s, P)`, and so `plus` and its validation."""
    with pytest.raises(ValueError, match='terms in the buffered sum have different dimensions'):
        scalar - poly


@pytest.mark.parametrize('scalar', NUMPY_SCALARS, ids=lambda s: type(s).__name__)
def test_numpy_scalar_plus_a_one_by_one_polyadic_is_one_polyadic(scalar):
    """Beside a 1x1 polyadic the scalar term has the polyadic's dimensions, and the sum is a polyadic."""
    c = scalar + Polyadic([[np.array([[5.0]])]])

    assert isinstance(c, Polyadic)
    np.testing.assert_allclose(full(c), [[complex(scalar) + 5.0]], rtol=0, atol=1e-13)


A23 = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def _forward(x):
    """The action of A23 on the columns of a block."""
    return A23 @ x


def _adjoint(x):
    """The action of the conjugate transpose of A23 on the columns of a block."""
    return A23.conj().T @ x


def test_an_implicit_core_is_unpacked_into_its_action_and_metadata():
    """`polyadic({{core,B}})`: the stored core is the action itself, and the dimensions and adjoint sit beside it."""
    p = Polyadic([[{'action': _forward, 'adjoint': _adjoint, 'dims': [2, 3]}, B2]])

    assert p.cores[0][0] is _forward
    assert p.cores[0][1] is B2
    assert p.core_dims == [[[2, 3], None]]
    assert p.core_adj[0][0] is _adjoint and p.core_adj[0][1] is None
    assert p.shape == (4, 6)


@pytest.mark.parametrize(
    'number',
    [3, 3.0, 3.0 + 0.0j, np.float64(3.0), np.float32(3.0), np.int64(3), np.array(3.0)],
    ids=['int', 'float', 'complex', 'numpy float', 'numpy single', 'numpy int', '0-d'],
)
def test_a_number_core_is_stored_as_a_1x1_matrix_of_its_type(number):
    """`polyadic({{3}})`, MATLAB R2025b: the core is a 1x1 double, and `*1` and `*[1 2]` are 3 and [3 6]; MATLAB's
    `1` is the 1x1 matrix `[1]`. A number has no shape for a Kronecker product to read, so it is stored as the 1x1
    matrix it is in MATLAB, in its own data type."""
    from spintropy.kernel.overloads.polyadic.mtimes import mtimes

    p = Polyadic([[number]])

    assert isinstance(p.cores[0][0], np.ndarray)
    assert p.cores[0][0].shape == (1, 1) and p.cores[0][0].dtype == np.asarray(number).dtype
    assert p.shape == (1, 1)
    assert np.array_equal(mtimes(p, 1), [[3.0]])
    assert np.array_equal(mtimes(p, np.array([[1.0]])), [[3.0]])
    assert np.array_equal(mtimes(p, np.array([[1.0, 2.0]])), [[3.0, 6.0]])


def test_a_number_core_beside_a_matrix_core_multiplies():
    """`kron(3, B2)` as a polyadic of a number core and a matrix core, applied to a block."""
    from spintropy.kernel.overloads.polyadic.mtimes import mtimes

    block = np.arange(1.0, 5.0).reshape(2, 2, order='F')

    assert np.array_equal(mtimes(Polyadic([[3.0, B2]]), block), 3.0 * B2 @ block)


def test_a_0d_array_core_is_a_copy():
    """MATLAB copies on assignment: the 1x1 core made from a 0-d array is not a view of the caller's array."""
    number = np.array(3.0)

    p = Polyadic([[number]])
    number[...] = 4.0

    assert p.cores[0][0][0, 0] == 3.0


COMPLEX_CORE = np.array([[0.0, 1.0j], [-1.0j, 2.0]])
BLOCK = np.arange(1.0, 9.0).reshape(4, 2, order='F')

# MATLAB's `polyadic({{A1,2,A2}})*B`, with A1 this file's A2 and A2 the complex core above, row by row
MATLAB_NUMBER_CORE_PRODUCT = np.array([[0, 0], [40, 88], [0, 0], [88, 200]]) + 1j * np.array(
    [[20, 44], [-14, -38], [44, 100], [-30, -86]]
)


@pytest.mark.parametrize('position', [0, 1, 2], ids=['first', 'middle', 'last'])
@pytest.mark.parametrize('number', [2, 2.0, np.float64(2.0), np.array(2.0)], ids=['int', 'float', 'numpy float', '0-d'])
def test_a_number_core_anywhere_in_a_term_scales_its_kronecker_product(position, number):
    """`polyadic({{2,A1,A2}})*B`, `polyadic({{A1,2,A2}})*B` and `polyadic({{A1,A2,2}})*B`, MATLAB R2025b: each is
    `2*kron(A1,A2)*B` to a 1-norm error of 0, the middle one `MATLAB_NUMBER_CORE_PRODUCT`, and its number core a 1x1
    double.

    A number is the 1x1 matrix `c`, and `kron(X,c,Y)` is `c*kron(X,Y)` wherever `c` stands."""
    from spintropy.kernel.overloads.polyadic.mtimes import mtimes

    cores = [A2, COMPLEX_CORE]
    cores.insert(position, number)

    product = mtimes(Polyadic([cores]), BLOCK)

    assert product.dtype == np.complex128
    assert np.array_equal(product, MATLAB_NUMBER_CORE_PRODUCT)
    assert np.array_equal(MATLAB_NUMBER_CORE_PRODUCT, 2 * np.kron(A2, COMPLEX_CORE) @ BLOCK)


def test_a_single_number_core_is_a_single_1x1_matrix_whose_products_are_single():
    """`polyadic({{A1,single(2),A2}})`, MATLAB R2025b: the number core is single, and the product with a double block
    is single, with the numbers of the double number core's product."""
    from spintropy.kernel.overloads.polyadic.mtimes import mtimes

    p = Polyadic([[A2, np.float32(2.0), COMPLEX_CORE]])
    product = mtimes(p, BLOCK)

    assert isinstance(p.cores[0][1], np.ndarray)
    assert p.cores[0][1].shape == (1, 1) and p.cores[0][1].dtype == np.float32
    assert product.dtype == np.complex64
    assert np.array_equal(product, MATLAB_NUMBER_CORE_PRODUCT)


def test_matrix_cores_carry_no_metadata():
    """Every matrix core has an empty entry in both lists, term by term."""
    p = Polyadic([[A2, B2], [M4]])

    assert p.core_dims == [[None, None], [None]]
    assert p.core_adj == [[None, None], [None]]


def test_the_default_polyadic_has_metadata_for_its_one_core():
    """`Polyadic()` holds one 1x1 core, and reports its size."""
    p = Polyadic()

    assert p.core_dims == [[None]] and p.core_adj == [[None]]
    assert p.shape == (1, 1)


def test_the_callers_lists_keep_their_implicit_core_descriptions():
    """MATLAB copies the cell array, so unpacking a description never reaches the caller's lists."""
    description = {'action': _forward, 'adjoint': _adjoint, 'dims': [2, 3]}
    cores = [[description, B2]]

    p = Polyadic(cores)

    assert cores[0][0] is description
    assert p.cores is not cores and p.cores[0] is not cores[0]


@pytest.mark.parametrize('dims', [[2, 3], (2, 3), np.array([2, 3]), np.array([[2, 3]]), [2.0, 3.0]], ids=repr)
def test_the_dimensions_are_stored_as_a_list_of_two_integers(dims):
    """A row of two whole numbers, in any spelling of a row."""
    p = Polyadic([[{'action': _forward, 'adjoint': _adjoint, 'dims': dims}]])

    assert p.core_dims[0][0] == [2, 3]
    assert all(type(value) is int for value in p.core_dims[0][0])


@pytest.mark.parametrize('missing', ['action', 'adjoint', 'dims'])
def test_an_implicit_core_needs_all_three_fields(missing):
    """`polyadic({{struct('action',f,'dims',[2 2])}})`, as MATLAB refused it."""
    description = {'action': _forward, 'adjoint': _adjoint, 'dims': [2, 3]}
    del description[missing]

    with pytest.raises(ValueError, match='implicit cores need action, adjoint, and dims fields'):
        Polyadic([[description]])


@pytest.mark.parametrize('field', ['action', 'adjoint'])
def test_the_actions_must_be_callable(field):
    """A number where a function handle belongs, as MATLAB refused it."""
    description = {'action': _forward, 'adjoint': _adjoint, 'dims': [2, 3]}
    description[field] = 1

    with pytest.raises(ValueError, match='implicit core actions must be function handles'):
        Polyadic([[description]])


@pytest.mark.parametrize(
    'dims',
    [2, [2], [2, 3, 4], np.array([[2], [3]]), [2, 2.5], [0, 2], [-1, 2], [np.inf, 2], [np.nan, 2],
     np.array([2 + 0j, 3]), [True, True], 'ab', None],
    ids=repr,
)  # fmt: skip
def test_the_dimensions_must_be_a_row_of_two_positive_integers(dims):
    """A scalar, a column, a fraction, a zero, a complex or a logical pair: MATLAB refused the column, the
    complex pair and the logical pair with this message."""
    with pytest.raises(ValueError, match='implicit core dims must be a row of two positive integers'):
        Polyadic([[{'action': _forward, 'adjoint': _adjoint, 'dims': dims}]])


def test_a_bare_callable_is_not_a_core():
    """`polyadic({{@(x)x}})`, as MATLAB refused it: the dimensions and the adjoint are missing."""
    with pytest.raises(ValueError, match='function handle cores need action, adjoint, and dims fields'):
        Polyadic([[_forward]])


def test_the_stored_dimensions_enter_the_validation():
    """`polyadic({{core},{eye(2)}})`, as MATLAB refused it: a 2x3 implicit term beside a 2x2 one."""
    with pytest.raises(ValueError, match='terms in the buffered sum have different dimensions'):
        Polyadic([[{'action': _forward, 'adjoint': _adjoint, 'dims': [2, 3]}], [np.eye(2)]])


def test_numel_reads_the_stored_dimensions():
    """`numel(small)` is 6 in MATLAB."""
    assert Polyadic([[{'action': _forward, 'adjoint': _adjoint, 'dims': [2, 3]}]]).numel() == 6


def test_conj_conjugates_an_implicit_core_through_its_action():
    """`conj(A)*x` is `conj(A*conj(x))`, for the action and for its adjoint."""
    from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose
    from spintropy.kernel.overloads.polyadic.mtimes import mtimes

    p = Polyadic([[{'action': _forward, 'adjoint': _adjoint, 'dims': [2, 3]}, B2 + 1j]])
    reference = np.kron(A23, B2 + 1j)
    x = np.arange(1.0, 13).reshape(6, 2, order='F') + 1j * np.sin(np.arange(1.0, 13)).reshape(6, 2, order='F')
    y = np.arange(1.0, 9).reshape(4, 2, order='F') - 1j * np.cos(np.arange(1.0, 9)).reshape(4, 2, order='F')

    conjugate = p.conj()

    assert conjugate.core_dims == [[[2, 3], None]]
    np.testing.assert_allclose(mtimes(conjugate, x), reference.conj() @ x, rtol=1e-14, atol=0)
    np.testing.assert_allclose(mtimes(ctranspose(conjugate), y), reference.T @ y, rtol=1e-14, atol=0)
    assert p.cores[0][0] is _forward
