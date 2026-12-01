"""Tests for kernel/overloads/ttclass/pack.py: a core is complex only if its data is.

MATLAB preallocates real `zeros`, and each core is promoted on its own, only when
a complex block lands in it. The expected values and storage classes below were
measured in MATLAB on the same inputs. In particular a complex
coefficient makes the first core complex and leaves the second one real, which a
single dtype taken over all the cores would get wrong.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.full import full
from spintropy.kernel.overloads.ttclass.pack import pack

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.0, 1.0], [1.0, 0.0]])
C = np.array([[2.0, 0.0], [1.0, 5.0]])


def _two_site_buffer(coeff=(1.0, -2.0)):
    """The two-train, two-core buffer of the MATLAB measurement."""
    return TtClass(list(coeff), [[A, B], [B, A]], [0.0, 0.0])


def test_a_real_one_site_sum_packs_to_a_real_core_with_a_unit_coefficient():
    """`pack(ttclass(2,{A},0)+ttclass(-3,{B},0))`: the core is `[2 1;3 8]`, the coefficient 1."""
    packed = pack(TtClass([2.0], [[A]], [0.0]) + TtClass([-3.0], [[B]], [0.0]))
    assert np.isrealobj(packed.cores[0][0])
    assert np.array_equal(packed.cores[0][0][0, :, :, 0], [[2.0, 1.0], [3.0, 8.0]])
    assert np.array_equal(packed.coeff, [1.0])


def test_a_real_two_site_buffer_packs_to_real_cores_with_the_same_matrix():
    """Both cores stay real, and the packed train opens to the buffer's matrix."""
    train = _two_site_buffer()
    packed = pack(train)
    assert np.isrealobj(packed.cores[0][0])
    assert np.isrealobj(packed.cores[1][0])
    expected = [[0, 1, -2, -2], [1, 0, -4, -8], [-2, -1, 0, 4], [-3, -8, 4, 0]]
    assert np.array_equal(full(packed), expected)


def test_the_block_layout_is_unchanged():
    """The block-diagonal bond structure holds the coefficient-weighted first cores."""
    packed = pack(_two_site_buffer())
    assert packed.cores[0][0].shape == (1, 2, 2, 2)
    assert packed.cores[1][0].shape == (2, 2, 2, 1)
    assert np.array_equal(packed.cores[0][0][0, :, :, 0], A)
    assert np.array_equal(packed.cores[0][0][0, :, :, 1], -2.0 * B)
    assert np.array_equal(packed.cores[1][0][0, :, :, 0], B)
    assert np.array_equal(packed.cores[1][0][1, :, :, 0], A)


def test_a_complex_coefficient_makes_only_the_first_core_complex():
    """MATLAB: `core1real=0 core2real=1`, and the imaginary part survives."""
    train = _two_site_buffer((1j, -2.0))
    packed = pack(train)
    assert np.iscomplexobj(packed.cores[0][0])
    assert np.isrealobj(packed.cores[1][0])
    assert np.array_equal(full(packed), full(train))
    assert np.array_equal(packed.cores[0][0][0, :, :, 0], 1j * A)
    expected = [
        [0, 1j, -2, -4 + 2j],
        [1j, 0, -6 + 2j, -8],
        [-2, -4 + 3j, 0, 4j],
        [-6 + 3j, -8, 4j, 0],
    ]
    assert np.array_equal(full(packed), expected)


def test_a_complex_first_core_leaves_the_second_real():
    """MATLAB, for `ttclass([1 -2],{1i*A,B;B,A},[0 0])`: `core1real=0 core2real=1`."""
    train = TtClass([1.0, -2.0], [[1j * A, B], [B, A]], [0.0, 0.0])
    packed = pack(train)
    assert np.iscomplexobj(packed.cores[0][0])
    assert np.isrealobj(packed.cores[1][0])
    assert np.array_equal(full(packed), full(train))


def test_a_complex_second_core_stays_complex():
    """A complex block in a later core must survive, whatever the first core holds."""
    train = TtClass([1.0, -2.0], [[A, B], [1j * B, A]], [0.0, 0.0])
    packed = pack(train)
    assert np.isrealobj(packed.cores[0][0])
    assert np.iscomplexobj(packed.cores[1][0])
    assert np.array_equal(full(packed), full(train))


def test_a_complex_coefficient_on_a_zero_block_leaves_the_core_real():
    """MATLAB, for `ttclass([1i 1],{zeros(2),A;B,B},[0 0])`: `core1real=1 core2real=1`."""
    packed = pack(TtClass([1j, 1.0], [[np.zeros((2, 2)), A], [B, B]], [0.0, 0.0]))
    assert np.isrealobj(packed.cores[0][0])
    assert np.isrealobj(packed.cores[1][0])


def test_one_site_imaginary_parts_that_cancel_leave_a_real_core():
    """MATLAB, for `ttclass([1i -1i],{A,A},[0 0])`: `core1real=1`, all zeros."""
    packed = pack(TtClass([1j, -1j], [[A, A]], [0.0, 0.0]))
    assert np.isrealobj(packed.cores[0][0])
    assert np.array_equal(packed.cores[0][0], np.zeros((1, 2, 2, 1)))


def test_the_fast_return_of_one_train_keeps_what_it_was_given():
    """`if N==1, ttout=tt`: the coefficient and the core are not rewritten."""
    train = TtClass([1j], [[A]], [0.25])
    packed = pack(train)
    assert packed.coeff[0] == 1j
    assert np.array_equal(packed.cores[0][0], train.cores[0][0])
    assert np.isrealobj(packed.cores[0][0])
    assert packed.tolerance[0] == 0.25


def test_the_tolerances_sum_into_one():
    """`ttout.tolerance=abs(sum(tt.tolerance))`."""
    packed = pack(TtClass([1.0, 2.0], [[A, B]], [0.25, 0.5]))
    assert np.array_equal(packed.tolerance, [0.75])


@pytest.mark.parametrize(
    ('coeff', 'cores', 'real_flags'),
    [
        ((1.0, -2.0), [[A, B], [B, A], [C, C]], [True, True, True]),
        ((1.0, -2.0), [[A, B], [1j * B, A], [C, C]], [True, False, True]),
        ((1.0, -2.0), [[A, B], [B, A], [C, 1j * C]], [True, True, False]),
        ((1j, -1j), [[A, A], [B, B]], [False, True]),
    ],
    ids=['all_real', 'complex_middle_core', 'complex_last_core', 'coefficients_in_separate_bond_blocks'],
)
def test_each_core_has_its_measured_class_and_the_train_is_its_kronecker_sum(coeff, cores, real_flags):
    """The flags were measured in MATLAB on these inputs; the value is the sum of Kronecker products, written out."""
    packed = pack(TtClass(list(coeff), cores, [0.0, 0.0]))
    assert [np.isrealobj(packed.cores[k][0]) for k in range(len(cores))] == real_flags
    expected = sum(coeff[n] * functools.reduce(np.kron, [core_row[n] for core_row in cores]) for n in range(2))
    assert np.array_equal(full(packed), expected)


def test_only_an_exactly_zero_imaginary_part_narrows():
    """MATLAB, for `pack(ttclass([1+1e-30i -2],{A,B;B,A},[0 0]))`: `core1real=0 core2real=1`, imaginary part 1e-30."""
    packed = pack(TtClass([1 + 1e-30j, -2.0], [[A, B], [B, A]], [0.0, 0.0]))
    assert np.iscomplexobj(packed.cores[0][0])
    assert np.isrealobj(packed.cores[1][0])
    assert packed.cores[0][0][0, 0, 0, 0].imag == 1e-30
