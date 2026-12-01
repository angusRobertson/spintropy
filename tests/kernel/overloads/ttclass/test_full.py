"""Tests for kernel/overloads/ttclass/full.py: the answer is real unless some
data is complex.

MATLAB preallocates a real `zeros` and accumulates `coeff(n)*next_term`, and its
arithmetic keeps no imaginary part that is all zero. numpy keeps whatever dtype
it was given, so the expected values and storage classes below were measured in
MATLAB on the same inputs.
"""

from __future__ import annotations

import numpy as np

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.full import full
from spintropy.kernel.overloads.ttclass.shrink import shrink
from spintropy.kernel.overloads.ttclass.trace import trace
from spintropy.kernel.overloads.ttclass.unit_like import unit_like

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.0, 1.0], [1.0, 0.0]])
G = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
H = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


def test_a_real_one_core_train_opens_to_a_real_matrix():
    """`full(ttclass(2,{A},0))` is `[2 4;6 8]` with `isreal` true."""
    answer = full(TtClass([2.0], [[A]], [0.0]))
    assert np.isrealobj(answer)
    assert np.array_equal(answer, [[2.0, 4.0], [6.0, 8.0]])


def test_a_real_two_train_two_core_buffer_opens_to_a_real_matrix():
    """The MATLAB value of `full(ttclass([1 -2],{A,B;B,A},[0 0]))`, element for element."""
    answer = full(TtClass([1.0, -2.0], [[A, B], [B, A]], [0.0, 0.0]))
    assert np.isrealobj(answer)
    expected = [[0, 1, -2, -2], [1, 0, -4, -8], [-2, -1, 0, 4], [-3, -8, 4, 0]]
    assert np.array_equal(answer, expected)


def test_a_complex_coefficient_keeps_its_imaginary_part():
    """Real preallocation must not lose a complex summand: the MATLAB value again."""
    answer = full(TtClass([1j, -2.0], [[A, B], [B, A]], [0.0, 0.0]))
    assert np.iscomplexobj(answer)
    expected = [
        [0, 1j, -2, -4 + 2j],
        [1j, 0, -6 + 2j, -8],
        [-2, -4 + 3j, 0, 4j],
        [-6 + 3j, -8, 4j, 0],
    ]
    assert np.array_equal(answer, expected)


def test_a_complex_core_keeps_its_imaginary_part():
    """A real coefficient on a complex core is complex, with the core's values."""
    answer = full(TtClass([2.0], [[1j * A]], [0.0]))
    assert np.iscomplexobj(answer)
    assert np.array_equal(answer, 2j * A)


def test_imaginary_parts_that_cancel_leave_a_real_matrix():
    """`full(ttclass([1i -1i],{A,A},[0 0]))` has `isreal` true in MATLAB."""
    answer = full(TtClass([1j, -1j], [[A, A]], [0.0, 0.0]))
    assert np.isrealobj(answer)
    assert np.array_equal(answer, np.zeros((2, 2)))


def test_a_complex_typed_coefficient_with_no_imaginary_part_gives_a_real_matrix():
    """`unit_like` stores `1+0j`, where MATLAB's number is simply real."""
    train = TtClass([1.0, -2.0], [[A, B], [B, A]], [0.0, 0.0])
    answer = full(unit_like(train))
    assert np.isrealobj(answer)
    assert np.array_equal(answer, np.eye(4))


def test_trace_of_a_real_train_inherits_the_real_answer():
    """`trace` returns `full` of its contraction, and MATLAB's `trace(V)` is a real 0."""
    answer = trace(TtClass([1.0, -2.0], [[A, B], [B, A]], [0.0, 0.0]))
    assert np.isrealobj(answer)
    assert answer == 0.0


def test_a_real_train_of_rectangular_factors_is_its_kronecker_sum():
    """The sum of Kronecker products, written out, in a real array."""
    answer = full(TtClass([1.0, -1.0], [[G, H.T], [H, G.T]], [0.0, 0.0]))
    assert np.isrealobj(answer)
    assert np.array_equal(answer, np.kron(G, H) - np.kron(H.T, G.T))


def test_a_complex_train_of_rectangular_factors_is_its_kronecker_sum():
    """The sum of Kronecker products, written out, with the imaginary part kept."""
    answer = full(TtClass([1.0, 1j], [[G, G], [H, H]], [0.0, 0.0]))
    assert np.iscomplexobj(answer)
    assert np.array_equal(answer, (1 + 1j) * np.kron(G, H))


def test_only_an_exactly_zero_imaginary_part_narrows():
    """MATLAB, for `full(ttclass(1+1e-30i,{A},0))`: `isreal` false, imaginary part 1e-30."""
    answer = full(TtClass([1 + 1e-30j], [[A]], [0.0]))
    assert np.iscomplexobj(answer)
    assert answer[0, 0].imag == 1e-30


def test_the_scalar_conversion_in_shrink_is_real():
    """MATLAB, for `shrink(ttclass([2 3],{1,1;1,1},[0 0]))`: a double, `isreal` true, value 5."""
    one = np.array([[1.0]])
    answer = shrink(TtClass([2.0, 3.0], [[one, one], [one, one]], [0.0, 0.0]))
    assert np.isrealobj(answer)
    assert np.allclose(answer, [[5.0]], rtol=1e-14, atol=0.0)
