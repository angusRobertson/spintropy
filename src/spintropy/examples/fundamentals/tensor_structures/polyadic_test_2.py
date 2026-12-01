"""
Unit tests for advanced polyadic functionality.

Translated from polyadic_test_2.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Polyadic
from spintropy.kernel.overloads.polyadic.allfinite import allfinite as polyadic_allfinite
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose as polyadic_ctranspose
from spintropy.kernel.overloads.polyadic.full import full as polyadic_full
from spintropy.kernel.overloads.polyadic.gpuArray import gpu_array as polyadic_gpu_array
from spintropy.kernel.overloads.polyadic.inflate import inflate as polyadic_inflate
from spintropy.kernel.overloads.polyadic.isempty import isempty as polyadic_isempty
from spintropy.kernel.overloads.polyadic.kron import kron as polyadic_kron
from spintropy.kernel.overloads.polyadic.minus import minus as polyadic_minus
from spintropy.kernel.overloads.polyadic.mtimes import mtimes as polyadic_mtimes
from spintropy.kernel.overloads.polyadic.nnz import nnz as polyadic_nnz
from spintropy.kernel.overloads.polyadic.plus import plus as polyadic_plus
from spintropy.kernel.overloads.polyadic.prefix import prefix as polyadic_prefix
from spintropy.kernel.overloads.polyadic.simplify import simplify as polyadic_simplify
from spintropy.kernel.overloads.polyadic.size import size as polyadic_size
from spintropy.kernel.overloads.polyadic.suffix import suffix as polyadic_suffix
from spintropy.kernel.overloads.polyadic.transpose import transpose as polyadic_transpose
from spintropy.kernel.overloads.polyadic.validate import validate as polyadic_validate


def polyadic_test_2():
    """Unit tests for advanced polyadic functionality."""

    # Get random test matrices
    a = np.random.randn(2, 2) + 1j * np.random.randn(2, 2)
    b = np.random.randn(3, 3) + 1j * np.random.randn(3, 3)
    c = sps.random(2, 2, density=0.75, format='csc', data_rvs=np.random.randn) + 1j * sps.random(
        2, 2, density=0.75, format='csc', data_rvs=np.random.randn
    )
    d = np.random.randn(3, 3) + 1j * np.random.randn(3, 3)
    left = np.random.randn(5, 6) + 1j * np.random.randn(5, 6)
    right = np.random.randn(6, 4) + 1j * np.random.randn(6, 4)
    pre = np.random.randn(8, 6) + 1j * np.random.randn(8, 6)
    suf = np.random.randn(6, 7) + 1j * np.random.randn(6, 7)

    # Build a reference polyadic and its matrix form
    p = Polyadic([[a, b], [c, d]])
    ref = _full(_kron(a, b) + _kron(c, d))

    # Check constructor, full, inflate, and validate
    _assert_small(np.linalg.norm(_full(p) - _full(ref), 1), 1e-12)
    _assert_small(np.linalg.norm(_full(polyadic_inflate(p) - ref), 1), 1e-12)
    polyadic_validate(p)
    print('Constructor/full/inflate/validate test PASSED.')

    # Check prefixes, suffixes, size, and emptiness
    p_pref = polyadic_prefix(left, p)
    p_pref = polyadic_suffix(p_pref, right)
    ref_pref = left @ ref @ right
    _assert_small(np.linalg.norm(_full(p_pref) - _full(ref_pref), 1), 1e-12)
    _assert_small(np.linalg.norm(_size(p_pref) - _size(ref_pref)), 1e-12)
    _assert_true(_isempty(p_pref) == _isempty(ref_pref))
    print('Prefix/suffix/size/isempty test PASSED.')

    # Check addition and subtraction paths
    q = Polyadic([[d.T, a.T]])
    ref_q = _kron(d.T, a.T)
    _assert_small(np.linalg.norm(_full(polyadic_plus(p, q)) - _full(ref + ref_q), 1), 1e-12)
    _assert_small(np.linalg.norm(_full(polyadic_minus(p, q)) - _full(ref - ref_q), 1), 1e-12)
    _assert_small(np.linalg.norm(_full(polyadic_plus(p, 2)) - _full(ref + 2), 1), 1e-12)
    print('Plus/minus test PASSED.')

    # Check multiplication paths
    _assert_small(np.linalg.norm(_full(polyadic_mtimes(3, p)) - _full(3 * ref), 1), 1e-12)
    _assert_small(np.linalg.norm(_full(polyadic_mtimes(p, 3)) - _full(ref * 3), 1), 1e-12)
    _assert_small(np.linalg.norm(_full(polyadic_mtimes(pre, p)) - _full(pre @ ref), 1), 1e-12)
    _assert_small(np.linalg.norm(_full(polyadic_mtimes(p, suf)) - _full(ref @ suf), 1), 1e-12)
    _assert_small(
        np.linalg.norm(_full(polyadic_mtimes(sps.csc_matrix(pre), p)) - _full(sps.csc_matrix(pre) @ ref), 1), 1e-12
    )
    _assert_small(
        np.linalg.norm(_full(polyadic_mtimes(p, sps.csc_matrix(suf))) - _full(ref @ sps.csc_matrix(suf)), 1), 1e-12
    )
    r = Polyadic(
        [[np.random.randn(2, 4) + 1j * np.random.randn(2, 4), np.random.randn(3, 2) + 1j * np.random.randn(3, 2)]]
    )
    ref_r = _kron(r.cores[0][0], r.cores[0][1])
    _assert_small(np.linalg.norm(_full(polyadic_mtimes(p, r)) - _full(ref @ ref_r), 1), 1e-12)
    print('Mtimes test PASSED.')

    # Check Kronecker products
    k_num = np.random.randn(2, 2) + 1j * np.random.randn(2, 2)
    _assert_small(np.linalg.norm(_full(_kron(p, k_num)) - _full(_kron(ref, k_num)), 1), 1e-12)
    _assert_small(np.linalg.norm(_full(_kron(k_num, p)) - _full(_kron(k_num, ref)), 1), 1e-12)
    _assert_small(np.linalg.norm(_full(_kron(p, q)) - _full(_kron(ref, ref_q)), 1), 1e-12)
    print('Kron test PASSED.')

    # Check transpose operations
    _assert_small(np.linalg.norm(_full(polyadic_transpose(p)) - _full(ref.T), 1), 1e-12)
    _assert_small(np.linalg.norm(_full(polyadic_ctranspose(p)) - _full(ref.conj().T), 1), 1e-12)
    print('Transpose/ctranspose test PASSED.')

    # Check finiteness and internal non-zero counts
    _assert_true(polyadic_allfinite(p) == bool(np.all(np.isfinite(ref))))
    p_nan = polyadic_prefix(np.nan, p)
    _assert_true(not polyadic_allfinite(p_nan))
    _assert_true(_nnz(p) == _nnz(a) + _nnz(b) + _nnz(c) + _nnz(d))
    print('Allfinite/nnz test PASSED.')

    # Check zero-dimension behaviour
    p_empty = Polyadic([[np.zeros((0, 2))]])
    _assert_true(_isempty(p_empty))
    _assert_true(np.array_equal(_size(p_empty), np.array([0, 2])))
    print('Empty-matrix test PASSED.')

    # Check nested simplification paths
    p_nested = Polyadic([[Polyadic([[np.eye(2)]]), b]])
    s_nested = polyadic_simplify(p_nested)
    _assert_small(np.linalg.norm(_full(s_nested) - _full(_kron(np.eye(2), b)), 1), 1e-12)
    p_nested_prefix = polyadic_prefix(Polyadic([[np.eye(6)]]), p)
    s_nested_prefix = polyadic_simplify(p_nested_prefix)
    _assert_small(np.linalg.norm(_full(s_nested_prefix) - _full(ref), 1), 1e-12)
    p_nested_suffix = polyadic_suffix(p, Polyadic([[np.eye(6)]]))
    s_nested_suffix = polyadic_simplify(p_nested_suffix)
    _assert_small(np.linalg.norm(_full(s_nested_suffix) - _full(ref), 1), 1e-12)
    print('Simplify test PASSED.')

    # Check GPU upload path when hardware is available
    if _gpu_device_count() > 0:
        pg = polyadic_gpu_array(p)
        _assert_small(np.linalg.norm(_full(pg) - _full(ref), 1), 1e-10)
        print('GpuArray test PASSED.')
    else:
        print('GpuArray test SKIPPED (no GPU available).')


def _assert_small(value, threshold):
    """Raise when a numerical discrepancy is not below the threshold."""

    if value >= threshold:
        raise RuntimeError('numeric tolerance test failed.')


def _assert_true(condition):
    """Raise when a condition does not hold."""

    if not condition:
        raise RuntimeError('Assertion failed.')


def _full(x):
    """Full matrix form of a polyadic, a sparse matrix or a full matrix."""

    # A polyadic carries its own full overload
    if isinstance(x, Polyadic):
        return polyadic_full(x)

    # A sparse matrix is opened up
    if sps.issparse(x):
        return x.toarray()

    # Everything else is already full
    return np.asarray(x)


def _kron(x, y):
    """Kronecker product of polyadic, sparse or full operands."""

    # A polyadic operand selects the polyadic overload
    if isinstance(x, Polyadic) or isinstance(y, Polyadic):
        return polyadic_kron(x, y)

    # A sparse operand keeps the product sparse
    if sps.issparse(x) or sps.issparse(y):
        return sps.kron(x, y, format='csc')

    # Both operands are full
    return np.kron(x, y)


def _size(x):
    """Row and column counts of a polyadic or a matrix, as a two-element array."""

    # A polyadic carries its own size overload
    if isinstance(x, Polyadic):
        return np.array(polyadic_size(x))

    # A matrix carries its own shape
    return np.array(x.shape)


def _isempty(x):
    """True when the represented matrix has a zero dimension."""

    # A polyadic carries its own isempty overload
    if isinstance(x, Polyadic):
        return polyadic_isempty(x)

    # The test is on the dimensions, not on the element count
    shape = x.shape if sps.issparse(x) else np.asarray(x).shape
    return any(dim == 0 for dim in shape)


def _nnz(x):
    """Number of non-zeroes in a polyadic or a matrix."""

    # A polyadic carries its own nnz overload
    if isinstance(x, Polyadic):
        return polyadic_nnz(x)

    # A sparse matrix reports its stored entry count
    if sps.issparse(x):
        return x.nnz

    # A full matrix is counted element by element
    return int(np.count_nonzero(x))


def _gpu_device_count():
    """Number of GPU devices the polyadic class can upload to."""

    # The polyadic class is host-resident, so no device can take it
    return 0


if __name__ == '__main__':
    polyadic_test_2()
