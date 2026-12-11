"""Tests for kernel/overloads/polyadic/full.py.

SCOPE31-PARTIAL: pins the accumulator sizing and the dense opening of cores,
prefixes and suffixes. The final cast to real is not pinned here; it is a
recorded divergence.

Target: src/spintropy/kernel/overloads/polyadic/full.py

`@polyadic/full.m` sums the Kronecker terms into an accumulator sized from the
**core** dimensions,

    nrows=prod(cellfun(@(x)size(x,1),p.cores{1}));
    ncols=prod(cellfun(@(x)size(x,2),p.cores{1}));

and only then multiplies by the prefixes and suffixes. An accumulator sized
with `@polyadic/size`, which reports the **outer** dimensions, would raise a
broadcast `ValueError` on `answer + term` for any polyadic whose prefix or
suffix changes the outer shape, and `polyadic_test_2` reaches that case on
every run.

Ground truth from MATLAB R2026a, with only the `@polyadic` and `@opium`
overloads on the path, no `create()`:

    p=polyadic({{a,b}}); pp=suffix(prefix(left,p),right); F=full(pp);
    size(F)                                   ->  5 4
    norm(F-left*kron(a,b)*right,1)            ->  0
    F(1,:)  ->  155.68571428571428 390.5428571428572
                625.39999999999998 860.25714285714287

    c3=polyadic({{A2,B2}})+opium(4,3);
    norm(full(c3)-(kron(A2,B2)+3*eye(4)),1)   ->  0
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.full import full
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix
import pytest

A2 = np.array([[1.0, 2.0], [3.0, 4.0]])
B2 = np.array([[0.0, 1.0], [1.0, 0.0]])

# The MATLAB probe's operands, built in column-major order as reshape() does
CORE_A = np.array([[1.0, 2.0], [3.0, 4.0]])
CORE_B = np.array([[2.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 3.0]])
LEFT = np.arange(1, 31, dtype=float).reshape(5, 6, order='F') / 7
RIGHT = np.arange(1, 25, dtype=float).reshape(6, 4, order='F') / 5

# MATLAB R2026a, full(pp)(1,:) for the operands above
MATLAB_ROW_1 = np.array([155.68571428571428, 390.5428571428572, 625.39999999999998, 860.25714285714287])


def test_full_opens_a_sum_of_kronecker_products():
    """The basic contract: every term opened and summed."""
    p = Polyadic([[A2, B2], [B2, A2]])

    answer = full(p)

    np.testing.assert_allclose(answer, np.kron(A2, B2) + np.kron(B2, A2), rtol=0, atol=1e-14)


def test_full_sizes_the_sum_from_the_cores_not_from_the_affixes():
    """A 5x6 prefix and a 6x4 suffix on a 6x6 polyadic give MATLAB's 5x4 answer."""
    p = suffix(prefix(LEFT, Polyadic([[CORE_A, CORE_B]])), RIGHT)

    answer = full(p)

    assert answer.shape == (5, 4)
    np.testing.assert_allclose(answer, LEFT @ np.kron(CORE_A, CORE_B) @ RIGHT, rtol=1e-14, atol=0)
    np.testing.assert_allclose(answer[0, :], MATLAB_ROW_1, rtol=1e-14, atol=0)


def test_full_applies_sparse_affixes_that_change_the_outer_shape():
    """The `sparse(pre)*p` / `p*sparse(suf)` shape of polyadic_test_2, as affixes."""
    pre = sps.csc_matrix(np.arange(1, 49, dtype=float).reshape(8, 6))
    suf = sps.csc_matrix(np.arange(1, 43, dtype=float).reshape(6, 7))
    p = Polyadic([[CORE_A, CORE_B]])
    p.prefix = [pre]
    p.suffix = [suf]

    answer = full(p)

    assert answer.shape == (8, 7)
    np.testing.assert_allclose(answer, pre.toarray() @ np.kron(CORE_A, CORE_B) @ suf.toarray(), rtol=1e-14, atol=0)


def test_full_opens_nested_polyadic_cores():
    """A polyadic core is opened before the Kronecker product, as full.m does."""
    inner = Polyadic([[A2, B2]])
    p = Polyadic([[inner, A2]])

    answer = full(p)

    np.testing.assert_allclose(answer, np.kron(np.kron(A2, B2), A2), rtol=0, atol=1e-13)


def test_full_opens_a_leading_opium_core_with_its_coefficient():
    """`@opium/full.m` returns `M.coeff*eye(M.dim)`."""
    p = Polyadic([[A2, B2], [Opium(4, 3)]])

    answer = full(p)

    np.testing.assert_allclose(answer, np.kron(A2, B2) + 3 * np.eye(4), rtol=0, atol=1e-14)


def test_full_leaves_its_argument_untouched():
    """MATLAB passes `p` by value; densifying a nested core must not reach the caller."""
    inner = Polyadic([[A2, B2]])
    p = Polyadic([[inner, A2]])

    full(p)

    assert p.cores[0][0] is inner


A23 = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def _implicit(matrix=A23):
    """An implicit core description that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def test_an_implicit_core_cannot_be_materialised():
    """`full(small)`, as MATLAB refused it."""
    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        full(Polyadic([[_implicit()]]))


def test_an_implicit_core_in_a_later_term_is_refused_too():
    """Every term is looked at before any product is opened."""
    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        full(Polyadic([[A23], [_implicit()]]))


def test_a_nested_implicit_core_is_refused():
    """A nested polyadic is opened by the same function, as a core and as an affix."""
    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        full(Polyadic([[A2, Polyadic([[_implicit()]])]]))

    outer = Polyadic([[np.eye(3)]])
    outer.prefix = [Polyadic([[_implicit()]])]
    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        full(outer)


def test_a_scalar_affix_is_opened_as_a_scaled_identity():
    """`full(prefix(2,polyadic({{[1 2;3 4]}})))` is `[2 4;6 8]` in MATLAB, and an opium suffix of
    coefficient 3 gives three times the matrix."""
    from spintropy.kernel.overloads.polyadic.prefix import prefix
    from spintropy.kernel.overloads.polyadic.suffix import suffix

    assert np.array_equal(full(prefix(2, Polyadic([[A2]]))), 2 * A2)
    assert np.array_equal(full(suffix(Polyadic([[A2]]), Opium(2, 3))), 3 * A2)
