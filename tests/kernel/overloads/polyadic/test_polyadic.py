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
def test_numpy_scalar_plus_polyadic_is_one_polyadic(poly, scalar):
    """`s + P` with a NumPy scalar on the left reaches `plus(s, P)` and returns one polyadic.

    With `__array_ufunc__ = None`, `__radd__` receives the NumPy scalar itself,
    not the Python number NumPy's object ufunc would make of it, and `plus` must
    take it as MATLAB's `isscalar` does.
    """
    c = scalar + poly

    assert isinstance(c, Polyadic)
    np.testing.assert_allclose(full(c), complex(scalar) + np.kron(A2, B2), rtol=0, atol=1e-13)


@pytest.mark.parametrize('scalar', NUMPY_SCALARS, ids=lambda s: type(s).__name__)
def test_numpy_scalar_minus_polyadic_is_one_polyadic(poly, scalar):
    """`s - P` with a NumPy scalar on the left reaches `minus(s, P)`, and so `plus`."""
    c = scalar - poly

    assert isinstance(c, Polyadic)
    np.testing.assert_allclose(full(c), complex(scalar) - np.kron(A2, B2), rtol=0, atol=1e-13)
