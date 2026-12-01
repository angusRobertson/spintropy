"""Tests for spy: the sparsity plot of an RCV matrix.

The overload hands sparse(A) to MATLAB's spy, so its plot is the one MATLAB R2025b's spy draws: each nonzero marked
at its column and its row counted from one, the axes from 0 to one past the last column and the last row, row one at
the top, and nz = nnz(S) under the x axis, as MATLAB R2025b drew them on 2026-11-16.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.spy import spy


@pytest.fixture(autouse=True)
def _close_figures():
    """Start and finish each test with no open figure."""
    plt.close('all')
    yield
    plt.close('all')


def _marker_positions() -> set[tuple[float, float]]:
    """Return the (x, y) positions of every marker in the current axes."""
    axes = plt.gcf().axes[0]
    positions = set()
    for line in axes.lines:
        for x_value, y_value in zip(line.get_xdata(), line.get_ydata()):
            positions.add((float(x_value), float(y_value)))
    return positions


def test_spy_draws_a_stored_nan_entry():
    """A NaN is not zero, and MATLAB documents `spy` as plotting the nonzero values, so its marker is drawn."""
    spy(Rcv(np.array([[np.nan, 1.0], [0.0, 0.0]])))
    assert _marker_positions() == {(1.0, 1.0), (2.0, 1.0)}


def test_spy_draws_every_finite_entry_at_its_column_and_row_counted_from_one():
    """An input without NaN gets one marker per nonzero entry, at x = column and y = row, both from one."""
    spy(Rcv(np.array([[2.0, 0.0], [0.0, -3.0]])))
    assert _marker_positions() == {(1.0, 1.0), (2.0, 2.0)}


def test_spy_marks_exactly_what_find_finds():
    """MATLAB documents `spy` as plotting the nonzero values: every element that is not zero, NaN and Inf among them."""
    generator = np.random.default_rng(11)
    matrix = generator.choice([0.0, 0.0, 1.5, -2.0, np.nan, np.inf, -np.inf], size=(9, 7))
    spy(Rcv(matrix))
    rows, columns = np.nonzero(matrix)
    assert _marker_positions() == {(float(column + 1), float(row + 1)) for row, column in zip(rows, columns)}


def test_spy_draws_the_axes_and_the_count_as_matlabs_spy_draws_them():
    """A 9 x 7 matrix: x from 0 to 8, y from 0 to 10 with row one at the top, and nz = nnz under the x axis."""
    matrix = np.zeros((9, 7))
    matrix[[0, 4, 8], [6, 3, 0]] = [1.0, -2.0, 3.0]
    spy(Rcv(matrix))
    axes = plt.gcf().axes[0]
    assert axes.get_xlim() == (0.0, 8.0)
    assert axes.get_ylim() == (10.0, 0.0)
    assert axes.get_xlabel() == 'nz = 3'


def test_spy_refuses_a_non_rcv_input():
    """The grumble refuses anything but an RCV matrix."""
    with pytest.raises(ValueError, match='RCV sparse matrix'):
        spy(np.eye(2))
