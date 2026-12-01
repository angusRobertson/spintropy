"""Tests for src/spintropy/matlab/spy.py, against MATLAB R2025b's spy.

Every expectation below is what MATLAB R2025b's spy(S) drew when it was given the same matrix, measured on 2026-11-16
by reading back the axes it made: the marks' XData and YData, the limits and the directions of the axes, the plot box
aspect ratio, the x label and the marker size. The drawn size of a '.' marker was read off figures saved at 150 dpi:
a dot a third of its MarkerSize across, to within 0.4% from MarkerSize 13 to 40 and 1.3% at 10, and about 0.2 pt
wider than that at 4 and 6, which the dots here do not follow. MathWorks' documentation of spy says
only that nonzero values are coloured, that the plot displays nz = nnz(S), that the default marker size depends on
the size of the matrix alone, and that the aspect ratio of the plot has a 1-to-10 limit.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import sparse

from spintropy.matlab.spy import spy


@pytest.fixture(autouse=True)
def _close_figures():
    """Start and finish each test with no open figure."""
    plt.close('all')
    yield
    plt.close('all')


def _drawn(matrix):
    """Draw the matrix's pattern into a figure of its own, and return the axes and their one line."""
    plt.figure()
    spy(matrix)
    axes = plt.gca()
    (line,) = axes.get_lines()
    return axes, line


def _probe_matrix(n_rows, n_cols):
    """The matrix the probe gave spy for a shape: sparse(1,1,1,m,n), one nonzero first, or zeros(m,n) when empty."""
    if n_rows * n_cols == 0:
        return np.zeros((n_rows, n_cols))
    return sparse.coo_array(([1.0], ([0], [0])), shape=(n_rows, n_cols))


# sparse([1 3],[2 1],[5 7],3,4) and full() of it: MATLAB drew XData 1 2 and YData 3 1
ASYMMETRIC = sparse.coo_array(([5.0, 7.0], ([0, 2], [1, 0])), shape=(3, 4))


@pytest.mark.parametrize(
    'matrix',
    [ASYMMETRIC, ASYMMETRIC.tocsr(), sparse.csc_matrix(ASYMMETRIC), ASYMMETRIC.toarray()],
    ids=['sparse-coo-array', 'sparse-csr-array', 'sparse-csc-matrix', 'dense'],
)
def test_the_marks_are_at_matlabs_columns_and_rows_counted_from_one(matrix):
    """The element in row i and column j is drawn at x = j and y = i, from one, in MATLAB's column-major order."""
    _, line = _drawn(matrix)
    np.testing.assert_array_equal(line.get_xdata(), [1, 2])
    np.testing.assert_array_equal(line.get_ydata(), [3, 1])
    assert line.get_linestyle() == 'None'
    assert line.get_marker() == '.'


# Rows, columns, and MATLAB's XLim and YLim, with YDir reverse throughout
# fmt: off
MATLAB_LIMITS = [
    (16, 16, (0, 17), (0, 17)),
    (64, 64, (0, 65), (0, 65)),
    (4096, 4096, (0, 4097), (0, 4097)),
    (3, 4, (0, 5), (0, 4)),
    (0, 0, (0, 1), (0, 1)),
    (0, 4, (0, 5), (0, 1)),
    (4, 0, (0, 1), (0, 5)),
]
# fmt: on


@pytest.mark.parametrize('n_rows, n_cols, matlab_xlim, matlab_ylim', MATLAB_LIMITS)
def test_the_axes_run_from_zero_to_one_past_the_last_column_and_row(n_rows, n_cols, matlab_xlim, matlab_ylim):
    """XLim [0 n+1] and YLim [0 m+1], row one at the top, the x axis in its normal direction."""
    axes, _ = _drawn(_probe_matrix(n_rows, n_cols))
    assert axes.get_xlim() == matlab_xlim
    assert axes.get_ylim() == matlab_ylim[::-1]
    assert axes.yaxis_inverted()
    assert not axes.xaxis_inverted()


# Rows, columns, and MATLAB's PlotBoxAspectRatio, its width before its height
# fmt: off
MATLAB_PLOT_BOXES = [
    (16, 16, (17, 17)), (1, 1, (2, 2)), (3, 7, (8, 4)), (7, 3, (4, 8)), (1, 10, (11, 2)), (10, 1, (2, 11)),
    (10, 100, (101, 11)), (100, 10, (11, 101)), (9, 99, (100, 10)), (9, 100, (100, 10)), (9, 101, (100, 10)),
    (100, 9, (10, 100)), (20, 200, (201, 21)), (20, 250, (210, 21)), (250, 20, (21, 210)), (10, 1000, (110, 11)),
    (64, 700, (650, 65)), (16, 4096, (170, 17)), (4096, 16, (17, 170)), (2, 30, (30, 3)), (30, 2, (3, 30)),
    (0, 0, (1, 1)), (0, 4, (5, 1)), (4, 0, (1, 5)),
]
# fmt: on


@pytest.mark.parametrize('n_rows, n_cols, matlab_box', MATLAB_PLOT_BOXES)
def test_the_plot_box_is_in_the_proportion_of_the_ranges_up_to_ten_to_one(n_rows, n_cols, matlab_box):
    """The box's height over its width is MATLAB's PlotBoxAspectRatio, which stops at ten to one either way."""
    axes, _ = _drawn(_probe_matrix(n_rows, n_cols))
    box_width, box_height = matlab_box
    assert axes.get_box_aspect() == pytest.approx(box_height / box_width, rel=1e-12)


# What MATLAB wrote under the x axis for each matrix
# fmt: off
MATLAB_LABELS = [
    (sparse.identity(16, format='csr'), 'nz = 16'),
    (ASYMMETRIC, 'nz = 2'),
    (sparse.identity(123456, format='csr'), 'nz = 123456'),
    (sparse.coo_array((3, 3)), 'nz = 0'),
    (np.zeros((0, 0)), 'nz = 0'),
]
# fmt: on


@pytest.mark.parametrize(
    'matrix, matlab_label', MATLAB_LABELS, ids=['eye16', 'asymmetric', 'eye123456', 'zero', 'empty']
)
def test_the_x_axis_is_labelled_with_the_count_of_nonzeros(matrix, matlab_label):
    """nz = nnz(S), as MATLAB writes it, with no separator in a large count, and the x ticks below the box."""
    axes, _ = _drawn(matrix)
    assert axes.get_xlabel() == matlab_label
    assert axes.get_ylabel() == ''
    assert axes.xaxis.get_ticks_position() == 'bottom'


# Rows, columns, and the MarkerSize MATLAB gave the marks: where it changes along the square sizes from 1 to 3000,
# and for oblong and empty matrices
# fmt: off
MATLAB_MARKER_SIZES = [
    (1, 1, 14), (50, 50, 14), (51, 51, 13), (67, 67, 13), (68, 68, 12), (90, 90, 12), (91, 91, 11), (120, 120, 11),
    (121, 121, 10), (161, 161, 10), (162, 162, 9), (215, 215, 9), (216, 216, 8), (287, 287, 8), (288, 288, 7),
    (383, 383, 7), (384, 384, 6), (512, 512, 6), (513, 513, 5), (683, 683, 5), (684, 684, 4), (4096, 4096, 4),
    (1000000, 1000000, 4), (10, 100, 11), (100, 10, 11), (9, 99, 11), (20, 199, 9), (20, 250, 8), (250, 20, 8),
    (10, 1000, 4), (50, 500, 6), (64, 640, 5), (64, 700, 4), (16, 4096, 4), (2, 30, 14), (0, 0, 14),
]
# fmt: on


@pytest.mark.parametrize('n_rows, n_cols, matlab_size', MATLAB_MARKER_SIZES)
def test_each_dot_is_a_third_of_matlabs_marker_size_across(n_rows, n_cols, matlab_size):
    """The size follows the larger dimension alone, and a point marker is drawn a third of its size across."""
    _, line = _drawn(_probe_matrix(n_rows, n_cols))

    # matplotlib draws a point marker of size s as a disc s/2 across, inside an edge of the edge width
    diameter = line.get_markersize() / 2 + line.get_markeredgewidth()
    assert diameter == pytest.approx(matlab_size / 3, rel=1e-12)


# Matrices whose nonzeros are not plain numbers, and the marks MATLAB drew for them, as (x, y) pairs in its order
# fmt: off
MATLAB_UNUSUAL_MARKS = [
    (np.array([[np.nan, 1.0], [0.0, 0.0]]), [(1, 1), (2, 1)]),
    (sparse.csr_array(np.array([[np.nan, 1.0], [0.0, 0.0]])), [(1, 1), (2, 1)]),
    (np.array([[np.inf, 0.0], [0.0, -np.inf]]), [(1, 1), (2, 2)]),
    (np.array([[0.0, 1.0j], [0.0, 0.0]]), [(2, 1)]),
    (sparse.csr_array(np.array([[0.0, 1.0j], [2.0, 0.0]])), [(1, 2), (2, 1)]),
    (sparse.coo_array(([1.0, -1.0, 3.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2)), [(2, 2)]),
    (np.array([[0, 2], [3, 0]], dtype=np.float32), [(1, 2), (2, 1)]),
    (np.array([[0, 2], [3, 0]], dtype=np.int8), [(1, 2), (2, 1)]),
    (np.eye(16, dtype=bool), [(k, k) for k in range(1, 17)]),
]
# fmt: on


@pytest.mark.parametrize(
    'matrix, matlab_marks',
    MATLAB_UNUSUAL_MARKS,
    ids=['nan', 'nan-sparse', 'inf', 'imaginary', 'complex-sparse', 'cancelled', 'single', 'int8', 'logical'],
)
def test_nan_inf_and_either_part_of_a_complex_number_count_as_nonzero(matrix, matlab_marks):
    """A NaN, an Inf and a complex number with a nonzero part are marked; a sum that cancels to zero is not."""
    axes, line = _drawn(matrix)
    assert list(zip(line.get_xdata(), line.get_ydata())) == matlab_marks
    assert axes.get_xlabel() == f'nz = {len(matlab_marks)}'


@pytest.mark.parametrize(
    'matrix',
    [sparse.coo_array((3, 3)), np.zeros((3, 3)), np.zeros((0, 0)), np.zeros((0, 4)), np.zeros((4, 0))],
    ids=['sparse-zero', 'dense-zero', 'empty', 'empty-rows', 'empty-columns'],
)
def test_an_all_zero_or_an_empty_matrix_draws_no_mark(matrix):
    """MATLAB's line holds one NaN point there, which draws nothing; here it holds none."""
    axes, line = _drawn(matrix)
    assert np.size(line.get_xdata()) == 0
    assert axes.get_xlabel() == 'nz = 0'


def test_the_pattern_goes_into_the_current_axes_and_a_figure_is_made_when_there_is_none():
    """spy draws into gca, so a figure appears when none is open and a current subplot takes the pattern."""
    spy(ASYMMETRIC)
    assert len(plt.get_fignums()) == 1

    figure = plt.figure()
    left = plt.subplot(1, 2, 1)
    right = plt.subplot(1, 2, 2)
    spy(ASYMMETRIC)
    assert figure.axes == [left, right]
    assert left.get_lines() == []
    assert len(right.get_lines()) == 1


@pytest.mark.parametrize(
    'matrix, message',
    [
        ([[1.0, 0.0], [0.0, 1.0]], 'numpy array or a scipy sparse'),
        (np.ones(3), 'two dimensions'),
        (np.ones((2, 2, 2)), 'two dimensions'),
        (np.array([['a', 'b'], ['c', 'd']]), 'numeric or logical'),
        (np.array([[None, 1], [2, 3]], dtype=object), 'numeric or logical'),
    ],
    ids=['list', 'vector', 'three-dimensional', 'strings', 'objects'],
)
def test_the_grumble_refuses_what_is_not_a_numeric_or_logical_matrix(matrix, message):
    """A list, an array of one or three dimensions, and text or objects are refused with the grumble's message."""
    with pytest.raises(ValueError, match=message):
        spy(matrix)
