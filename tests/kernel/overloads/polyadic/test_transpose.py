"""Tests for kernel/overloads/polyadic/transpose.py.

Target: src/spintropy/kernel/overloads/polyadic/transpose.py

`transpose.m` transposes every core where it stands, without conjugating, and
swaps the prefix and suffix lists, each reversed and transposed. An implicit
core has no matrix to transpose. With `adj` the action of the conjugate
transpose, the transpose acts as `x -> conj(adj(conj(x)))`, and its own adjoint
as `x -> conj(action(conj(x)))`. Every expected product below is a dense product
of NumPy matrices with complex entries, so a conjugation too many or too few
changes it.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose
from spintropy.kernel.overloads.polyadic.mtimes import mtimes
from spintropy.kernel.overloads.polyadic.size import size
from spintropy.kernel.overloads.polyadic.transpose import transpose

A = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])
B = np.array([[1.0, 2.0], [3.0, 4.0]])
C = np.array([[1, 1j], [2, 0]])
D = np.array([[1, 0, 2], [0, 3j, 1]])
X = np.arange(1, 13).reshape(6, 2, order='F') + 1j * np.sin(np.arange(1, 13)).reshape(6, 2, order='F')
Y = np.arange(1, 9).reshape(4, 2, order='F') - 1j * np.cos(np.arange(1, 9)).reshape(4, 2, order='F')


def _core(matrix):
    """An implicit core that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def test_matrix_cores_are_transposed_and_not_conjugated():
    """`kron(A,B).'` is `kron(A.',B.')`."""
    result = transpose(Polyadic([[A, sps.csr_matrix(B)], [C, D]]))

    assert np.array_equal(result.cores[0][0], A.T)
    assert np.array_equal(result.cores[1][1], D.T)
    reference = np.kron(A, B) + np.kron(C, D)
    np.testing.assert_allclose(mtimes(result, Y), reference.T @ Y, rtol=1e-14, atol=0)


def test_prefixes_and_suffixes_change_places_unconjugated():
    """`(pre*K*suf).'` is `suf.'*K.'*pre.'`."""
    polyadic = Polyadic([[A, B]])
    pre = np.arange(12.0).reshape(3, 4) + 1j
    polyadic.prefix = [pre]
    polyadic.suffix = [Opium(6, 2j)]

    result = transpose(polyadic)

    assert isinstance(result.prefix[0], Opium) and result.prefix[0].coeff == 2j
    assert np.array_equal(result.suffix[0], pre.T)
    assert size(result) == [6, 3]


def test_an_implicit_core_flips_its_dimensions():
    """The stored dimensions are flipped, and the matrix cores keep no metadata."""
    result = transpose(Polyadic([[_core(A), B]]))

    assert callable(result.cores[0][0]) and callable(result.core_adj[0][0])
    assert result.core_dims[0][0] == [3, 2]
    assert result.core_dims[0][1] is None and result.core_adj[0][1] is None
    assert size(result) == [6, 4]


def test_the_transposed_product_is_the_dense_one():
    """`p.'*Y` of MATLAB's two-term example: the transpose does not conjugate complex entries."""
    polyadic = Polyadic([[_core(A), B], [C, D]])
    reference = np.kron(A, B) + np.kron(C, D)

    product = mtimes(transpose(polyadic), Y)

    np.testing.assert_allclose(product, reference.T @ Y, rtol=1e-14, atol=0)
    assert not np.allclose(product, reference.conj().T @ Y)


def test_the_adjoint_of_the_transpose_is_the_conjugate():
    """`(p.')'` is `conj(p)`, which reaches the second callable the transpose builds."""
    polyadic = Polyadic([[_core(A), B], [C, D]])
    reference = np.kron(A, B) + np.kron(C, D)

    np.testing.assert_allclose(mtimes(ctranspose(transpose(polyadic)), X), reference.conj() @ X, rtol=1e-14, atol=0)


def test_twice_restores_the_action():
    """`(p.').'*X` is `p*X`."""
    polyadic = Polyadic([[_core(A), B], [C, D]])
    reference = np.kron(A, B) + np.kron(C, D)

    result = transpose(transpose(polyadic))

    assert result.core_dims[0][0] == [2, 3]
    np.testing.assert_allclose(mtimes(result, X), reference @ X, rtol=1e-14, atol=0)


def test_the_property_reaches_it():
    """`P.T` is the transpose, and `P.conj().T` the conjugate transpose."""
    polyadic = Polyadic([[_core(A), B], [C, D]])
    reference = np.kron(A, B) + np.kron(C, D)

    np.testing.assert_allclose(mtimes(polyadic.T, Y), reference.T @ Y, rtol=1e-14, atol=0)
    np.testing.assert_allclose(mtimes(polyadic.conj().T, Y), reference.conj().T @ Y, rtol=1e-14, atol=0)
    np.testing.assert_allclose(mtimes(polyadic.conj(), X), reference.conj() @ X, rtol=1e-14, atol=0)


def test_the_callers_polyadic_is_left_as_it_was():
    """MATLAB passes by value."""
    polyadic = Polyadic([[_core(A), B.copy()]])
    action = polyadic.cores[0][0]

    transpose(polyadic)

    assert polyadic.cores[0][0] is action
    assert polyadic.core_dims[0][0] == [2, 3]


def test_a_transposed_implicit_polyadic_can_still_be_pickled():
    """A polyadic of actions that pickle is sent to pool workers by pickle; its transpose and its conjugate hold
    wrapped actions, and must travel the same way."""
    import functools
    import pickle

    scale = np.array([[2j], [1 - 1j]])
    polyadic = Polyadic(
        [
            [
                {
                    'action': functools.partial(np.multiply, scale),
                    'adjoint': functools.partial(np.multiply, scale.conj()),
                    'dims': [2, 2],
                },
                B,
            ]
        ]
    )
    reference = np.kron(np.diag(scale.ravel()), B)

    for wrapped, opened in ((transpose(polyadic), reference.T), (polyadic.conj(), reference.conj())):
        restored = pickle.loads(pickle.dumps(wrapped))
        np.testing.assert_allclose(mtimes(restored, Y), opened @ Y, rtol=1e-14, atol=0)
        np.testing.assert_allclose(mtimes(ctranspose(restored), Y), opened.conj().T @ Y, rtol=1e-14, atol=0)
