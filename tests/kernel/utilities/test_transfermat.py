"""Contract of `transfermat`, whose `.m` is one line: `T=amp_outs/amp_inps`.

MATLAB's `/` is backslash on the conjugate transposed system: LU for a square matrix, whose zero pivot gives NaN, and
QR with column pivoting for a rectangular one, whose basic solution has a column of exact zeros when the inputs are
rank deficient. A pseudoinverse returns the minimum-norm point instead, and truncates a small singular value that QR
keeps. Every expected matrix below is what `transfermat.m` returned on R2025b.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy import transfermat


def test_a_rank_one_stack_gets_the_basic_solution():
    """MATLAB: [2 0;0 0], with `Rank deficient, rank = 1, tol = 1.153778e-15`. A pseudoinverse gives [1 1;0 0]."""

    amp_inps = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    amp_outs = np.array([[2.0, 2.0, 2.0], [0.0, 0.0, 0.0]])

    with pytest.warns(UserWarning, match=r'Rank deficient, rank = 1, tol = 1\.153778e-15\.'):
        T = transfermat(amp_inps, amp_outs)

    np.testing.assert_array_equal(T, [[2.0, 0.0], [0.0, 0.0]])


def test_the_pivot_order_decides_which_column_is_zero():
    """MATLAB dropped the first input row, the shorter of the two parallel ones."""

    amp_inps = np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 6.0, 8.0, 10.0], [1.0, 0.0, 1.0, 0.0, 1.0]])
    amp_outs = np.array([[1.0, 1.0, 2.0, 3.0, 5.0], [8.0, 13.0, 21.0, 34.0, 55.0], [1.0, -1.0, 1.0, -1.0, 1.0]])

    with pytest.warns(UserWarning, match=r'Rank deficient, rank = 2, tol = 1\.646727e-14\.'):
        T = transfermat(amp_inps, amp_outs)

    # fmt: off
    expected = np.array([[0.0, 0.39285714285714279, 0.30952380952380965],
                         [0.0, 4.5714285714285712,  0.57142857142857173],
                         [0.0, -0.10714285714285718, 1.6428571428571435]])
    # fmt: on
    np.testing.assert_array_equal(T[:, 0], np.zeros(3))
    np.testing.assert_allclose(T, expected, rtol=1e-13, atol=0)


def test_a_badly_conditioned_stack_is_not_truncated():
    """Rank 2 for QR, so MATLAB gives no warning and an answer near 4.5e14, where a pseudoinverse drops the small value.

    The digits of that answer are the round-off of a pivot close to the tolerance, so only the size is asserted.
    """

    amp_inps = np.array([[1.0, 1.0, 1.0], [1.0, 1.0 + 1e-15, 1.0 - 1e-15]])
    amp_outs = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        T = transfermat(amp_inps, amp_outs)

    # fmt: off
    expected = np.array([[450359962737051.19, -450359962737049.25],
                         [450359962737054.0,  -450359962737049.06]])
    # fmt: on
    np.testing.assert_allclose(T, expected, rtol=0.2, atol=0)


def test_a_square_singular_stack_comes_back_nan():
    """MATLAB: NaN everywhere, with `Matrix is singular to working precision`."""

    with pytest.warns(sla.LinAlgWarning):
        T = transfermat(np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([[2.0, 2.0], [0.0, 0.0]]))

    assert np.all(np.isnan(T))


def test_a_zero_stack_gets_zeros():
    """MATLAB: zeros, with `Rank deficient, rank = 0, tol = 0.000000e+00`."""

    with pytest.warns(UserWarning, match=r'Rank deficient, rank = 0, tol = 0\.000000e\+00\.'):
        T = transfermat(np.zeros((2, 3)), np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    np.testing.assert_array_equal(T, np.zeros((2, 2)))


def test_a_complex_stack_is_conjugated_as_the_slash_conjugates_it():
    """The rank-1 complex stack MATLAB read, with `tol = 1.153778e-14`, which pins the rank and the conjugation."""

    amp_inps = np.array([[1.0, 1j, 1.0], [1j, -1.0, 1j]])
    amp_outs = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    with pytest.warns(UserWarning, match='Rank deficient, rank = 1'):
        T = transfermat(amp_inps, amp_outs)

    # fmt: off
    expected = np.array([[1.3333333333333335 - 0.66666666666666674j, 0.0],
                         [3.3333333333333339 - 1.6666666666666667j,  0.0]])
    # fmt: on
    np.testing.assert_allclose(T, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    ('amp_inps', 'amp_outs', 'expected'),
    [
        pytest.param(
            np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 3.0]]),
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            np.array([[0.59183673469387743, 1.0408163265306123], [2.1836734693877555, 2.0816326530612241]]),
            id='rectangular',
        ),
        pytest.param(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.array([[5.0, 6.0], [7.0, 8.0]]),
            np.array([[-1.0000000000000002, 2.0], [-2.0000000000000004, 3.0]]),
            id='square',
        ),
    ],
)
def test_a_full_rank_stack_gets_matlabs_answer_without_a_warning(amp_inps, amp_outs, expected):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        T = transfermat(amp_inps, amp_outs)

    np.testing.assert_allclose(T, expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize('use_complex', [False, True], ids=['real', 'complex'])
@pytest.mark.parametrize('seed', [1, 2, 3, 4])
def test_the_answer_solves_the_normal_equations_on_rank_many_columns(seed, use_complex):
    """Identity, independent of any reading of MATLAB: a least squares solution with rank-many nonzero columns.

    The third input row is a combination of the other two, so the rank is 2 and one column of T is exactly zero.
    The normal equations hold for any least squares solution, and the zero column is what makes it a basic one.
    """

    rng = np.random.default_rng(seed)
    independent = rng.integers(-5, 6, (2, 7)).astype(float)
    amp_outs = rng.integers(-5, 6, (3, 7)).astype(float)
    if use_complex:
        independent = independent + 1j * rng.integers(-5, 6, (2, 7))
    amp_inps = np.vstack([independent, independent[0] + 2.0 * independent[1]])

    with pytest.warns(UserWarning, match='Rank deficient, rank = 2'):
        T = transfermat(amp_inps, amp_outs)

    residual = T @ amp_inps - amp_outs
    np.testing.assert_allclose(residual @ amp_inps.conj().T, np.zeros((3, 3)), rtol=0, atol=1e-11)
    assert np.sum(np.all(T == 0, axis=0)) == 1


def test_ties_among_the_pivots_fall_where_matlabs_fall():
    """Two tied input rows of equal norm: MATLAB dropped the first, and warned with `tol = 2.482534e-15`."""

    amp_inps = np.array([[1.0, 0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
    amp_outs = np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0], [1.0, 1.0, 2.0, 2.0, 3.0]])

    with pytest.warns(UserWarning, match=r'Rank deficient, rank = 2, tol = 2\.482534e-15\.'):
        T = transfermat(amp_inps, amp_outs)

    expected = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 8.0], [0.0, -0.5, 2.0]])
    np.testing.assert_array_equal(T[:, 0], np.zeros(3))
    np.testing.assert_allclose(T, expected, rtol=0, atol=1e-13)


def test_a_conditioned_stack_keeps_every_input_row():
    """Far above the rank tolerance, where rounding cannot change the rank: MATLAB read about 5.006e12, no warning."""

    amp_inps = np.array([[1.0, 1.0, 1.0], [1.0, 1.0 + 1e-13, 1.0 - 1e-13]])
    amp_outs = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        T = transfermat(amp_inps, amp_outs)

    # fmt: off
    expected = np.array([[5006029341620.25, -5006029341618.25],
                         [5006029341623.25, -5006029341618.25]])
    # fmt: on
    np.testing.assert_allclose(T, expected, rtol=0.01, atol=0)


def test_a_wide_stack_of_full_rank():
    """Four vectors of two elements, read on R2025b, with no warning."""

    amp_inps = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 9.0]])
    amp_outs = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 2.0]])

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        T = transfermat(amp_inps, amp_outs)

    # fmt: off
    expected = np.array([[-0.4881889763779525, 0.25196850393700776],
                         [ 0.5275590551181103, -0.078740157480315001]])
    # fmt: on
    np.testing.assert_allclose(T, expected, rtol=1e-13, atol=0)


def test_a_complex_rank_deficient_stack_with_two_pivots():
    """Rank 2 of 3 from an explicit combination of two rows, with MATLAB's zero column and its values."""

    first_row = np.array([1.0, 1j, 2.0, -1j, 3.0, 1.0])
    second_row = np.array([0.0, 1.0, 1j, 2.0, -1.0, 1j])
    amp_inps = np.vstack([first_row, second_row, first_row + 2j * second_row])
    amp_outs = np.array([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1], [1j, 0, 1, 0, 1j, 1]])

    with pytest.warns(UserWarning, match='Rank deficient, rank = 2'):
        T = transfermat(amp_inps, amp_outs)

    # fmt: off
    expected = np.array([[1.9864864864864875 + 0.44594594594594616j, 0.0, -0.15765765765765785 - 0.72522522522522537j],
                         [1.6081081081081088 + 0.40540540540540565j, 0.0, -0.031531531531531723 - 1.0090090090090091j],
                         [0.22972972972972985 + 0.17567567567567574j, 0.0,
                          -0.12162162162162164 + 0.031531531531531452j]])
    # fmt: on
    np.testing.assert_allclose(T, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize('delta', [2e-15, 4e-15, 8e-15])
def test_a_complex_stack_is_read_at_matlabs_complex_rank_tolerance(delta):
    """MATLAB's tolerance for a complex matrix is ten times its tolerance for a real one of the same size.

    R2025b printed `tol = 1.153778e-14` here, and 1.153778e-15 for the real stack of the same size and first pivot.
    The second pivot lies between the two, so MATLAB reads rank 1: one zero column, entries of about 3, and the
    warning. A real tolerance reads rank 2 and returns entries of about 1e15 with no warning.
    """

    amp_inps = np.array([[1.0, 1j, 1.0], [1j, -1.0 - delta, 1j * (1.0 - delta)]])
    amp_outs = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        T = transfermat(amp_inps, amp_outs)

    assert any('Rank deficient, rank = 1, tol = 1.153778e-14' in str(item.message) for item in caught)
    assert np.sum(np.all(T == 0, axis=0)) == 1
    assert np.max(np.abs(T)) < 10.0


def test_the_complex_tolerance_holds_at_other_sizes():
    """Two more complex stacks, with their ranks and the tolerances R2025b printed for them."""

    first_row = np.array([1, 1j, 2, -1j, 3, 1, 2, 1j])
    second_row = np.array([0, 1, 1j, 2, -1, 1j, 3, 1])
    third_row = np.array([2, 0, 1, 1j, -1, 1, 1j, 4])
    amp_outs = np.vstack([np.arange(1.0, 9.0), np.arange(8.0, 0.0, -1.0), np.ones(8), 2.0 * np.ones(8)])

    with pytest.warns(UserWarning, match=r'Rank deficient, rank = 2, tol = 1\.608560e-13\.'):
        transfermat(np.vstack([first_row, second_row, first_row + 2j * second_row]), amp_outs[:3])

    with pytest.warns(UserWarning, match=r'Rank deficient, rank = 3, tol = 1\.517720e-13\.'):
        transfermat(np.vstack([first_row, second_row, third_row, first_row + second_row - 1j * third_row]), amp_outs)


def test_a_complex_array_with_no_imaginary_part_has_the_real_tolerance():
    """MATLAB's arithmetic narrows such an array to real, and R2025b then printed the real stack's tolerance."""

    amp_inps = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=complex)
    amp_outs = np.array([[2.0, 2.0, 2.0], [0.0, 0.0, 0.0]])

    with pytest.warns(UserWarning, match=r'Rank deficient, rank = 1, tol = 1\.153778e-15\.'):
        T = transfermat(amp_inps, amp_outs)

    np.testing.assert_array_equal(T, [[2.0, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize(
    ('amp_inps', 'amp_outs', 'message'),
    [
        (np.zeros((3, 2)), np.zeros((2, 3)), 'amp_inps must be a stack of column vectors'),
        (np.zeros((2, 3)), np.zeros((3, 2)), 'amp_outs must be a stack of column vectors'),
        (np.zeros((2, 3)), np.zeros((2, 4)), 'the number of vectors in amp_inps and amp_outs'),
    ],
    ids=['inputs-tall', 'outputs-tall', 'counts-differ'],
)
def test_what_the_grumble_refuses(amp_inps, amp_outs, message):
    with pytest.raises(ValueError, match=message):
        transfermat(amp_inps, amp_outs)
