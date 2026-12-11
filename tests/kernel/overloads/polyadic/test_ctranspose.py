"""Tests for kernel/overloads/polyadic/ctranspose.py.

Target: src/spintropy/kernel/overloads/polyadic/ctranspose.py

`ctranspose.m` conjugate-transposes every core where it stands, and swaps the
prefix and suffix lists, each reversed and conjugate-transposed. An implicit
core has no matrix to transpose: its action and its adjoint change places, and
its stored dimensions are flipped. Every expected product below is a dense
product of NumPy matrices, built without the polyadic class.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose
from spintropy.kernel.overloads.polyadic.mtimes import mtimes
from spintropy.kernel.overloads.polyadic.size import size

A = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])
B = np.array([[1.0, 2.0], [3.0, 4.0]])
C = np.array([[1, 1j], [2, 0]])
D = np.array([[1, 0, 2], [0, 3j, 1]])
Y = np.arange(1, 9).reshape(4, 2, order='F') - 1j * np.cos(np.arange(1, 9)).reshape(4, 2, order='F')


def _core(matrix):
    """An implicit core that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def test_matrix_cores_are_conjugate_transposed_in_place():
    """`kron(A,B)'` is `kron(A',B')`: the cores keep their order."""
    result = ctranspose(Polyadic([[A, sps.csr_matrix(B)], [C, D]]))

    assert np.array_equal(result.cores[0][0], A.conj().T)
    assert np.array_equal(result.cores[0][1].toarray(), B.T)
    assert np.array_equal(result.cores[1][1], D.conj().T)
    reference = np.kron(A, B) + np.kron(C, D)
    np.testing.assert_allclose(mtimes(result, Y), reference.conj().T @ Y, rtol=1e-14, atol=0)


def test_prefixes_and_suffixes_change_places():
    """`(pre*K*suf)'` is `suf'*K'*pre'`."""
    polyadic = Polyadic([[A, B]])
    pre = np.arange(12.0).reshape(3, 4) + 1j
    suf = (np.arange(12.0).reshape(6, 2) - 2j) / 3
    polyadic.prefix = [pre]
    polyadic.suffix = [suf, Opium(2, 2j)]

    result = ctranspose(polyadic)

    assert len(result.prefix) == 2 and len(result.suffix) == 1
    assert isinstance(result.prefix[0], Opium) and result.prefix[0].coeff == -2j
    assert np.array_equal(result.prefix[1], suf.conj().T)
    assert np.array_equal(result.suffix[0], pre.conj().T)
    assert size(result) == [2, 3]


def test_an_implicit_core_swaps_its_action_and_its_adjoint():
    """The stored callables change places, and the stored dimensions are flipped."""
    polyadic = Polyadic([[_core(A), B]])
    action, adjoint = polyadic.cores[0][0], polyadic.core_adj[0][0]

    result = ctranspose(polyadic)

    assert result.cores[0][0] is adjoint
    assert result.core_adj[0][0] is action
    assert result.core_dims[0][0] == [3, 2]
    assert result.core_dims[0][1] is None and result.core_adj[0][1] is None
    assert size(result) == [6, 4]


def test_the_adjoint_product_is_the_dense_one():
    """`p'*Y` of MATLAB's two-term example, against the conjugate transpose of the opened matrix."""
    polyadic = Polyadic([[_core(A), B], [C, D]])
    reference = np.kron(A, B) + np.kron(C, D)

    np.testing.assert_allclose(mtimes(ctranspose(polyadic), Y), reference.conj().T @ Y, rtol=1e-14, atol=0)


def test_twice_is_the_polyadic_it_started_from():
    """The callables return to their places."""
    polyadic = Polyadic([[_core(A), B]])

    result = ctranspose(ctranspose(polyadic))

    assert result.cores[0][0] is polyadic.cores[0][0]
    assert result.core_adj[0][0] is polyadic.core_adj[0][0]
    assert result.core_dims[0][0] == [2, 3]


def test_the_callers_polyadic_is_left_as_it_was():
    """MATLAB passes by value."""
    polyadic = Polyadic([[_core(A), B.copy()]])
    action = polyadic.cores[0][0]

    ctranspose(polyadic)

    assert polyadic.cores[0][0] is action
    assert polyadic.core_dims[0][0] == [2, 3]
    assert np.array_equal(polyadic.cores[0][1], B)
