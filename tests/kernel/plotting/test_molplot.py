"""Contract tests for src/spintropy/kernel/plotting/molplot.py.

molplot.m draws a molecule as sticks with one call,

    plot3(X,Y,Z,'Color',[0.5 0.5 0.5],'LineWidth',1.5)

where X, Y and Z hold, for every nonzero (row, col) of the connectivity matrix
that find() returns, the two atoms' coordinates and a NaN that breaks the line.
A matrix that isempty() calls empty is replaced by conmat(xyz,1.6); an N x N
matrix with no nonzero, sparse or not, is not empty and draws no stick. So the
axes gains one grey line object and no markers. molplot.m sets no axis limits, and the callers draw it
into an axes whose limits volplot.m has fixed, so the sticks leave them alone.

Every test reads what was drawn: the lines and collections on the axes, the
line's 3D data, its colour, width and marker, and the axis limits.

Coverage: SCOPE31-PARTIAL -- the drawn line, the default connectivity, dense
and sparse matrices with and without nonzeros, the limits and the grumbler.
How the sticks are layered with surfaces drawn on the same axes is not pinned
here.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import scipy.sparse as sps  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from spintropy import molplot  # noqa: E402

# The stick colour and width molplot.m passes to plot3
STICK_COLOUR = (0.5, 0.5, 0.5)
STICK_WIDTH = 1.5


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _three_dimensional_axes():
    """A figure with one 3D axes, made current."""
    fig = plt.figure()
    return fig.add_subplot(111, projection='3d')


def _drawn_segments(line):
    """The line's 3D points in threes, (start atom, end atom, break), one three per stick."""
    xs, ys, zs = (np.asarray(values, dtype=float) for values in line.get_data_3d())
    points = np.column_stack([xs, ys, zs])
    assert len(points) % 3 == 0
    return points.reshape(-1, 3, 3)


def test_supplied_connectivity_is_one_grey_line_with_a_nan_after_each_stick():
    """One plot3 line: per nonzero of the matrix, two atoms and a NaN; grey, 1.5 wide, no markers."""
    ax = _three_dimensional_axes()
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
    conmatrix = np.zeros((4, 4), dtype=bool)
    conmatrix[0, 1] = True
    conmatrix[1, 2] = True
    conmatrix[3, 0] = True
    molplot(xyz, conmatrix)

    # One line, nothing else
    assert len(ax.lines) == 1
    assert len(ax.collections) == 0
    line = ax.lines[0]

    # Every third point is the NaN that breaks the line
    triples = _drawn_segments(line)
    assert triples.shape == (3, 3, 3)
    assert np.all(np.isnan(triples[:, 2, :]))

    # The sticks are the nonzeros of the matrix, from the row atom to the column atom
    expected = {(tuple(xyz[r]), tuple(xyz[c])) for r, c in zip(*np.nonzero(conmatrix))}
    drawn = {(tuple(start), tuple(end)) for start, end, _ in triples}
    assert drawn == expected

    # Grey, 1.5 points wide, no markers
    assert to_rgb(line.get_color()) == pytest.approx(STICK_COLOUR)
    assert line.get_linewidth() == pytest.approx(STICK_WIDTH)
    assert line.get_marker() in ('None', None, '')


@pytest.mark.parametrize(
    'empty',
    [[], np.array([]), np.zeros((0, 0)), sps.csc_matrix((0, 0)), None],
    ids=['list', 'array', 'zero_by_zero', 'sparse_zero_by_zero', 'none'],
)
def test_an_empty_matrix_bonds_atoms_closer_than_one_point_six_angstrom(empty):
    """An empty conmatrix is conmat(xyz,1.6): 1.5 apart is a stick, 1.7 apart is not."""
    ax = _three_dimensional_axes()
    xyz = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.7, 0.0]])
    molplot(xyz, empty)

    # conmat is symmetric, so find() gives the one pair in both directions
    triples = _drawn_segments(ax.lines[0])
    drawn = {(tuple(start), tuple(end)) for start, end, _ in triples}
    assert drawn == {(tuple(xyz[0]), tuple(xyz[1])), (tuple(xyz[1]), tuple(xyz[0]))}


@pytest.mark.parametrize(
    'no_bonds',
    [np.zeros((2, 2), dtype=bool), sps.csc_matrix((2, 2), dtype=bool), sps.csr_array((2, 2), dtype=bool)],
    ids=['dense', 'sparse_csc_matrix', 'sparse_csr_array'],
)
def test_a_square_matrix_with_no_nonzeros_draws_no_stick(no_bonds):
    """isempty() is false for an N x N matrix, sparse or not, so nnz()=0 sticks are drawn, not conmat's."""
    ax = _three_dimensional_axes()
    xyz = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    molplot(xyz, no_bonds)

    # plot3 of empty arrays: one line object holding no point
    assert len(ax.lines) == 1
    assert _drawn_segments(ax.lines[0]).shape == (0, 3, 3)


def test_a_sparse_matrix_draws_its_nonzeros():
    """A sparse conmatrix, the type conmat() returns, draws one stick per stored nonzero."""
    ax = _three_dimensional_axes()
    xyz = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 5.0, 0.0]])
    conmatrix = sps.csc_matrix(([True, True], ([0, 2], [1, 1])), shape=(3, 3))
    molplot(xyz, conmatrix)

    # The two nonzeros, from the row atom to the column atom, though the atoms are far apart
    triples = _drawn_segments(ax.lines[0])
    drawn = {(tuple(start), tuple(end)) for start, end, _ in triples}
    assert drawn == {(tuple(xyz[0]), tuple(xyz[1])), (tuple(xyz[2]), tuple(xyz[1]))}


def test_the_sticks_go_on_the_current_axes_and_leave_its_limits_alone():
    """Drawn after volplot's axis([...]), the sticks change neither the axes nor its limits."""
    ax = _three_dimensional_axes()
    ax.set_xlim(-8, 8)
    ax.set_ylim(-6, 6)
    ax.set_zlim(-3, 3)
    xyz = np.array([[-20.0, 0.0, 0.0], [-19.0, 0.0, 0.0], [20.0, 9.0, 5.0], [20.0, 10.0, 5.0]])
    molplot(xyz, [])
    plt.gcf().canvas.draw()

    # The same figure and axes, with the limits as set
    assert plt.get_fignums() == [ax.figure.number]
    assert plt.gca() is ax
    assert ax.get_xlim() == pytest.approx((-8, 8))
    assert ax.get_ylim() == pytest.approx((-6, 6))
    assert ax.get_zlim() == pytest.approx((-3, 3))


def test_an_explicit_axes_is_drawn_on():
    """The ax keyword draws on that axes, whichever is current."""
    target = _three_dimensional_axes()
    other = _three_dimensional_axes()
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    molplot(xyz, [], ax=target)
    assert len(target.lines) == 1
    assert len(other.lines) == 0


@pytest.mark.parametrize(
    'xyz',
    [
        np.zeros((4, 2)),
        np.zeros(3),
        np.zeros((2, 3), dtype=complex),
        [[0.0, 0.0, 0.0]],
    ],
)
def test_the_grumbler_refuses_coordinates_that_are_not_real_n_by_3(xyz):
    """xyz must be an Nx3 real matrix."""
    _three_dimensional_axes()
    with pytest.raises(ValueError, match='xyz must be an Nx3 real matrix'):
        molplot(xyz, [])


def test_the_grumbler_refuses_a_matrix_that_does_not_match_the_atoms():
    """conmatrix must be square, one row per atom."""
    _three_dimensional_axes()
    xyz = np.zeros((3, 3))
    with pytest.raises(ValueError, match='conmatrix must be a logical square matrix'):
        molplot(xyz, np.zeros((2, 2), dtype=bool))
    with pytest.raises(ValueError, match='conmatrix must be a logical square matrix'):
        molplot(xyz, np.zeros((3, 2), dtype=bool))
