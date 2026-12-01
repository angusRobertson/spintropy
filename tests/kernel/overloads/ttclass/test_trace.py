"""Tests for kernel/overloads/ttclass/trace.py.

The reference answers are @ttclass/trace.m's own, printed by MATLAB R2025b. It
takes MATLAB's trace of each core, which refuses a non-square matrix with "Matrix
must be square."; numpy's trace sums the diagonal of any rectangle, so the check
has to be asked for. trace(kron(A,B)) = trace(A)*trace(B) holds only for square A
and B: the rectangular train below is a square 2x2 matrix of trace 11, whose
core-wise product would read 3.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.pack import pack
from spintropy.kernel.overloads.ttclass.trace import trace


@pytest.mark.parametrize(
    'cores',
    [
        [[np.array([[1.0, 2.0]])], [np.array([[3.0], [4.0]])]],
        [[np.array([[3.0], [4.0]])]],
    ],
    ids=['rectangular-cores-of-a-square-matrix', 'one-column-core'],
)
def test_a_non_square_core_is_refused(cores):
    """trace(ttclass(1,{[1 2];[3;4]},0)) and trace(ttclass(1,{[3;4]},0)) both error in the .m."""
    with pytest.raises(ValueError, match='Matrix must be square'):
        trace(TtClass(np.array([1.0]), cores, np.array([0.0])))


def test_a_rectangular_core_past_a_square_one_is_refused():
    """The check holds at every core, not only the first."""
    cores = [[np.eye(2)], [np.array([[1.0, 2.0]])]]
    with pytest.raises(ValueError, match='Matrix must be square'):
        trace(TtClass(np.array([1.0]), cores, np.array([0.0])))


def test_square_cores_multiply_their_traces():
    """trace(ttclass(1,{[1 2;3 4];[5 6;7 8]},0)) is 65, which is 5 times 13."""
    cores = [[np.array([[1.0, 2.0], [3.0, 4.0]])], [np.array([[5.0, 6.0], [7.0, 8.0]])]]
    assert trace(TtClass(np.array([1.0]), cores, np.array([0.0]))) == pytest.approx(65.0)


def test_a_buffer_of_two_trains_adds_their_traces():
    """The dense identity: the trace of the coefficient-weighted sum of two krons."""
    first_a, first_b = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0], [7.0, 8.0]])
    second_a, second_b = np.array([[0.0, 1.0], [1.0, 2.0]]), np.array([[2.0, 0.0], [0.0, 3.0]])
    train = TtClass(np.array([2.0, -3.0]), [[first_a, second_a], [first_b, second_b]], np.array([0.0, 0.0]))
    dense = 2.0 * np.kron(first_a, first_b) - 3.0 * np.kron(second_a, second_b)
    assert trace(train) == pytest.approx(np.trace(dense))


def test_the_answer_is_a_scalar():
    """A 1x1 double is a scalar in MATLAB, and trace() returns one."""
    answer = trace(TtClass(np.array([2.0]), [[np.eye(3)]], np.array([0.0])))
    assert np.ndim(answer) == 0
    assert answer == pytest.approx(6.0)


def test_a_packed_buffer_of_rectangular_trains_is_refused():
    """trace(pack(ttclass(1,{[1 2];[3;4]},0)+ttclass(2,{[0 1];[1;1]},0))) errors: its bond ranks exceed one."""
    first = TtClass(np.array([1.0]), [[np.array([[1.0, 2.0]])], [np.array([[3.0], [4.0]])]], np.array([0.0]))
    second = TtClass(np.array([2.0]), [[np.array([[0.0, 1.0]])], [np.array([[1.0], [1.0]])]], np.array([0.0]))
    with pytest.raises(ValueError, match='Matrix must be square'):
        trace(pack(first + second))


def test_packing_a_square_buffer_leaves_its_trace():
    """ttclass(1,{[1 2;3 4];[5 6;7 8]},0)+ttclass(2,{eye(2);[0 1;1 2]},0): 73 summed and 73 packed, in MATLAB R2025b."""
    first = TtClass(
        np.array([1.0]), [[np.array([[1.0, 2.0], [3.0, 4.0]])], [np.array([[5.0, 6.0], [7.0, 8.0]])]], np.array([0.0])
    )
    second = TtClass(np.array([2.0]), [[np.eye(2)], [np.array([[0.0, 1.0], [1.0, 2.0]])]], np.array([0.0]))
    assert trace(first + second) == pytest.approx(73.0)
    assert trace(pack(first + second)) == pytest.approx(73.0)
