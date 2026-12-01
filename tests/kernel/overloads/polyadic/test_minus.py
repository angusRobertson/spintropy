"""Tests for kernel/overloads/polyadic/minus.py.

Target: src/spintropy/kernel/overloads/polyadic/minus.py

`@polyadic/minus.m` is `a=plus(a,(-1)*b)`, and `(-1)*b` dispatches on b's class:
the builtin product for a matrix or a number, `@opium/mtimes` for an opium, and
`@polyadic/mtimes` only for a polyadic. The polyadic `mtimes` reads `.cores`,
so calling it for every operand would make everything but a polyadic raise
AttributeError. MATLAB R2025b, one probe, with `P=polyadic({{eye(2),[0 1;1 0]}})`
and `M=reshape(1:16,4,4)`:

    P-speye(4)      -> polyadic, 2 terms, full = ref-eye(4)
    P-M             -> polyadic, 2 terms, full = ref-M
    P-2             -> polyadic, 2 terms, second core -2, full = MATLAB_P_MINUS_2 below
    P-opium(4,2)    -> polyadic, 2 terms, second core opium with coefficient -2
    P-0             -> polyadic, 1 term, full = ref
    P-speye(4)*0    -> polyadic, 1 term
    M-P             -> polyadic, 2 terms, full = M-ref
    P-eye(3)        -> error 'operands must represent matrices of the same dimension.'
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.full import full
from spintropy.kernel.overloads.polyadic.minus import minus

SWAP = np.array([[0.0, 1.0], [1.0, 0.0]])
REF = np.kron(np.eye(2), SWAP)
M = np.arange(1.0, 17.0).reshape(4, 4, order='F')
MATLAB_P_MINUS_2 = np.array(
    [
        [-2.0, -1.0, -2.0, -2.0],
        [-1.0, -2.0, -2.0, -2.0],
        [-2.0, -2.0, -2.0, -1.0],
        [-2.0, -2.0, -1.0, -2.0],
    ]
)


def _polyadic():
    """A fresh polyadic of one term, 4 x 4."""

    return Polyadic([[np.eye(2), SWAP]])


@pytest.mark.parametrize('operand', [sps.eye(4, format='csr'), np.eye(4)], ids=['sparse', 'dense'])
def test_a_unit_matrix_on_the_right(operand):
    """`P-speye(4)` and its dense twin."""

    answer = minus(_polyadic(), operand)
    assert isinstance(answer, Polyadic)
    assert len(answer.cores) == 2
    assert np.array_equal(full(answer), REF - np.eye(4))


def test_a_dense_matrix_on_the_right():
    """`P-M`: the matrix is negated and kept as a term."""

    answer = minus(_polyadic(), M)
    assert isinstance(answer, Polyadic)
    assert len(answer.cores) == 2
    assert np.array_equal(full(answer), REF - M)


def test_a_number_on_the_right():
    """`P-2`: a term that holds -2, which `full` adds to every element, as plus.m's `P+2` does."""

    answer = minus(_polyadic(), 2)
    assert isinstance(answer, Polyadic)
    assert len(answer.cores) == 2
    assert answer.cores[1][0] == -2
    assert np.array_equal(full(answer), MATLAB_P_MINUS_2)


def test_an_opium_on_the_right():
    """`P-opium(4,2)`: an opium's negative is an opium."""

    answer = minus(_polyadic(), Opium(4, 2))
    assert isinstance(answer, Polyadic)
    assert len(answer.cores) == 2
    assert isinstance(answer.cores[1][0], Opium) and answer.cores[1][0].coeff == -2
    assert np.array_equal(full(answer), REF - 2 * np.eye(4))


@pytest.mark.parametrize('operand', [0, sps.csr_matrix((4, 4))], ids=['number', 'sparse'])
def test_a_zero_on_the_right_takes_the_shortcut(operand):
    """`P-0` and `P-speye(4)*0` run plus.m's `nnz(b)==0` shortcut."""

    answer = minus(_polyadic(), operand)
    assert isinstance(answer, Polyadic)
    assert len(answer.cores) == 1
    assert np.array_equal(full(answer), REF)


def test_the_operator_reaches_it():
    """`Polyadic.__sub__` routes `P - x` here, for a dense matrix, a sparse matrix and a number."""

    assert np.array_equal(full(_polyadic() - np.eye(4)), REF - np.eye(4))
    assert np.array_equal(full(_polyadic() - sps.eye(4, format='csr')), REF - np.eye(4))
    assert np.array_equal(full(_polyadic() - 2), MATLAB_P_MINUS_2)


def test_the_callers_operands_are_left_as_they_were():
    """MATLAB passes both by value."""

    P, operand = _polyadic(), M.copy()
    minus(P, operand)
    assert np.array_equal(operand, M)
    assert len(P.cores) == 1
    assert np.array_equal(full(P), REF)


def test_a_polyadic_on_the_right_is_what_it_was():
    """A working input: two polyadics concatenate their terms, and the second is negated."""

    other = Polyadic([[SWAP, np.eye(2)]])
    answer = minus(_polyadic(), other)
    assert isinstance(answer, Polyadic)
    assert len(answer.cores) == 2
    assert np.array_equal(full(answer), REF - np.kron(SWAP, np.eye(2)))


def test_a_matrix_on_the_left_is_what_it_was():
    """A working input: `M-P`, and the operator that reaches it."""

    answer = minus(M, _polyadic())
    assert isinstance(answer, Polyadic)
    assert len(answer.cores) == 2
    assert np.array_equal(full(answer), M - REF)
    assert np.array_equal(full(M - _polyadic()), M - REF)


def test_a_matrix_of_the_wrong_size_is_refused():
    """`P-eye(3)`: plus.m's grumble, with its message."""

    with pytest.raises(ValueError, match='operands must represent matrices of the same dimension'):
        minus(_polyadic(), np.eye(3))
