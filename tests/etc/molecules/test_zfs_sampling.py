"""Tests for etc/molecules/zfs_sampling.py, against upstream's own figures.

Target: src/spintropy/etc/molecules/zfs_sampling.py

The figures are upstream's. Spinach commit ecacc508 moved the Gd-DOTA
soft-pulse example from `zfs_sampling(30,5,1e-2)` to `1e-4`, and its message
quotes this function's output. At `1e-2` it kept 34 of 186 quadrature nodes
and 59.18% of the probability mass, `<D^2>` fell from 1.148 to 0.970, and
`max|D|` fell from 1.99 to 1.43. At `1e-4`, 172 nodes keep 99.95% of the mass
and `<D^2>` is 1.147. These are upstream's numbers, not this package's. Each is
compared at half a unit in the last digit quoted: 5e-4 for `<D^2>`, 5e-3 for
`max|D|` and 5e-5 for the mass. `<D^2>` is `sum(W*D**2)` over the kept,
renormalised weights, and the mass is the full-grid weight on the kept nodes.
The two nearest the edge of their band are both at `1e-2`: `<D^2>` is 0.9695337
against 0.970, and the mass 0.5918461 against 0.5918.

The `.m` deletes the nodes whose weight is below `tol`, so a weight exactly at
`tol` is kept. At these tolerances `W > tol` and `W >= tol` select the same
nodes, because no full-grid weight lies within 4.5% of either tolerance: the
nearest is 4.59% away at `1e-2` and 9.40% at `1e-4`. So this file cannot tell
the two comparisons apart.

Everything else is checked against something that holds whatever the function does:

- The `.m` renormalises the weights it keeps, so they sum to 1, and they are the
  full-grid weights of the same nodes, rescaled.
- The grid is Gauss-Legendre: 31 nodes in D/D0 on [-2, 2] and 6 in E/D on
  [0, 1/3], because `gaussleg(a, b, n)` returns n+1 nodes, with D/D0 the outer
  index and E/D the inner one. It is checked against numpy's own `leggauss`, an
  independent rule, at 1e-14; under numpy 2.3.2 the deviations are 4.4e-16 for
  the D/D0 nodes and 2.8e-17 for E/D. The middle D/D0 node is exactly zero, so
  six nodes have D = E = 0 exactly.
- The full-grid weights are the `.m`'s product rule: a double Gaussian of unit
  full width at half maximum, centred on -1 and +1 in D/D0, times the quadratic
  `1/16 - (E/D - 1/4)^2`. Here the rule is evaluated on `leggauss`, with the
  Gaussian density written out. The two agree to 2.3e-13 relative, and the
  check is at 1e-10.
- `_grumble` is checked only where the function and the `.m` agree: the lower
  bound on the two counts, and a negative, infinite or NaN `tol`, each with the
  `.m`'s message. `tol` is the `.m`'s numeric real scalar of any class: a bool, a
  complex value and a vector are refused, and a numpy integer, a 0-d array and a
  size-one array are accepted and give the float's bytes. A float count, which
  the `.m` accepts and the function refuses, is not pinned.
- The figure is checked for what the `.m` asks of it: one new figure, scaled by
  `[1.50 0.75]`, whose two panels carry the titles of the `.m`'s `ktitle` calls,
  and the limits of each panel. `xlim tight` ends x on the curve. y, which the
  `.m` leaves to MATLAB, ends on the outermost ticks around the curve, 0 to 1 and
  0 to 0.07, as MATLAB's automatic limits do.
- The axis labels are drawn by `kxlabel` and `kylabel`, as the `.m` draws them:
  each panel carries the `.m`'s label text, and its tick labels and axis labels
  have the sizes that the two helpers give a panel of their own. Those sizes are
  checked to differ from what matplotlib's own label setters leave, so the test
  can tell the two apart. The titles' and the grid's styling is not checked,
  because the function does not yet draw them through `ktitle` and `kgrid`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator
from typing import Any

import matplotlib
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from spintropy import kfigure, kxlabel, kylabel, zfs_sampling
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES

# The arrays one call returns: D, E and W
Grid = tuple[np.ndarray, np.ndarray, np.ndarray]

# A drawn panel's text sizes: its x tick labels, its y tick labels, its x label and its y label
TextSizes = tuple[set[float | str], set[float | str], float | str, float | str]

# The full grid, and the tolerances of the two upstream Gd-DOTA examples
TOLERANCES = (0.0, 1e-2, 1e-4)

# Upstream's figures, each with half a unit in the last digit it quotes
NODE_COUNTS = {0.0: 186, 1e-2: 34, 1e-4: 172}
SECOND_MOMENTS = {0.0: (1.148, 5e-4), 1e-2: (0.970, 5e-4), 1e-4: (1.147, 5e-4)}
LARGEST_D = {0.0: (1.99, 5e-3), 1e-2: (1.43, 5e-3)}
MASS_KEPT = {1e-2: (0.5918, 5e-5), 1e-4: (0.9995, 5e-5)}

# The text of the .m's kxlabel and kylabel calls, panel by panel
AXIS_LABELS = [('$D/D_0$', 'probability density'), ('$E/D$', 'probability density')]

# matplotlib's own text sizes, whatever an earlier test left in rcParams
MATPLOTLIB_TEXT_SIZES = {
    'font.size': 10.0,
    'xtick.labelsize': 'medium',
    'ytick.labelsize': 'medium',
    'axes.labelsize': 'medium',
}

# The inputs the function and the .m both refuse, with the .m's messages
REFUSALS = [
    pytest.param((4, 5, 0.0), 'npoints_d must be a finite real integer at least 5.', id='npoints_d=4'),
    pytest.param((30, 4, 0.0), 'npoints_e must be a finite real integer at least 5.', id='npoints_e=4'),
    pytest.param((30, 5, -1e-3), 'tol must be a finite non-negative real scalar.', id='tol=-1e-3'),
    pytest.param((30, 5, np.inf), 'tol must be a finite non-negative real scalar.', id='tol=inf'),
    pytest.param((30, 5, np.nan), 'tol must be a finite non-negative real scalar.', id='tol=nan'),
]


def normal_density(points: np.ndarray, centre: float, width: float) -> np.ndarray:
    """The normal probability density, written out rather than taken from scipy."""

    return np.exp(-((points - centre) ** 2) / (2 * width**2)) / (width * math.sqrt(2 * math.pi))


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    """Close every figure a test leaves open, since each call draws one."""

    yield
    plt.close('all')


@pytest.fixture(scope='module')
def grids() -> dict[float, Grid]:
    """`zfs_sampling(30, 5, tol)` at each tolerance, computed once and read-only."""

    computed: dict[float, Grid] = {}
    for tol in TOLERANCES:
        d_values, e_values, weights = zfs_sampling(30, 5, tol)
        for array in (d_values, e_values, weights):
            array.flags.writeable = False
        computed[tol] = (d_values, e_values, weights)
    plt.close('all')
    return computed


@pytest.mark.parametrize('tol', TOLERANCES)
def test_the_node_counts_are_upstreams(grids: dict[float, Grid], tol: float) -> None:
    """186 nodes in the full grid, 34 kept at 1e-2 and 172 at 1e-4, for D, E and W alike."""

    d_values, e_values, weights = grids[tol]
    assert weights.size == NODE_COUNTS[tol]
    assert d_values.shape == e_values.shape == weights.shape


@pytest.mark.parametrize('tol', TOLERANCES)
def test_the_kept_weights_sum_to_one(grids: dict[float, Grid], tol: float) -> None:
    """The `.m` renormalises what it keeps, so the weights sum to 1 whatever `tol` drops."""

    weights = grids[tol][2]
    assert np.isclose(np.sum(weights), 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize('tol', TOLERANCES)
def test_the_second_moment_of_d_is_upstreams(grids: dict[float, Grid], tol: float) -> None:
    """`<D^2>` is 1.148 on the full grid, 0.970 at 1e-2 and 1.147 at 1e-4."""

    d_values, _, weights = grids[tol]
    quoted, half_unit = SECOND_MOMENTS[tol]
    assert np.isclose(np.sum(weights * d_values**2), quoted, rtol=0, atol=half_unit)


@pytest.mark.parametrize('tol', sorted(LARGEST_D))
def test_the_largest_d_is_upstreams(grids: dict[float, Grid], tol: float) -> None:
    """`max|D|` is 1.99 on the full grid and 1.43 at 1e-2."""

    d_values = grids[tol][0]
    quoted, half_unit = LARGEST_D[tol]
    assert np.isclose(np.max(np.abs(d_values)), quoted, rtol=0, atol=half_unit)


@pytest.mark.parametrize('tol', sorted(MASS_KEPT))
def test_the_mass_kept_is_upstreams(grids: dict[float, Grid], tol: float) -> None:
    """The kept nodes carry 59.18% of the full grid's weight at 1e-2 and 99.95% at 1e-4."""

    full_weights = grids[0.0][2]
    quoted, half_unit = MASS_KEPT[tol]
    assert np.isclose(np.sum(full_weights[full_weights >= tol]), quoted, rtol=0, atol=half_unit)


@pytest.mark.parametrize('tol', sorted(MASS_KEPT))
def test_the_kept_nodes_are_the_full_grids_at_or_above_tol(grids: dict[float, Grid], tol: float) -> None:
    """Deleting the nodes with `W < tol` and renormalising leaves the full grid's other nodes, rescaled."""

    full_d, full_e, full_weights = grids[0.0]
    d_values, e_values, weights = grids[tol]
    kept = full_weights >= tol

    # The nodes themselves are untouched by the deletion
    assert np.array_equal(d_values, full_d[kept])
    assert np.array_equal(e_values, full_e[kept])

    # The weights are the full grid's, divided by the mass they carry
    assert np.allclose(weights, full_weights[kept] / np.sum(full_weights[kept]), rtol=1e-12, atol=0)


def test_the_grid_is_gauss_legendre(grids: dict[float, Grid]) -> None:
    """D/D0 is the 31-node rule on [-2, 2] and E/D the 6-node rule on [0, 1/3], D/D0 outer."""

    full_d, full_e, _ = grids[0.0]
    d_nodes, _ = leggauss(31)
    e_nodes, _ = leggauss(6)

    # Each row of six holds one D/D0 node of the rule on [-2, 2]
    d_rows = full_d.reshape(31, 6)
    assert np.allclose(d_rows, np.broadcast_to(2 * d_nodes[:, np.newaxis], (31, 6)), rtol=0, atol=1e-14)

    # E/D runs through the rule on [0, 1/3] within each row
    nonzero = full_d != 0
    expected_ratios = np.tile((1 + e_nodes) / 6, 31)
    assert np.allclose(full_e[nonzero] / full_d[nonzero], expected_ratios[nonzero], rtol=0, atol=1e-14)

    # The middle D/D0 node is zero, so its six nodes have D = E = 0 exactly
    assert np.all(d_rows[15] == 0)
    assert np.all(full_e.reshape(31, 6)[15] == 0)


def test_the_full_grid_weights_are_the_m_product_rule(grids: dict[float, Grid]) -> None:
    """W is the double Gaussian in D/D0 times the quadratic in E/D, on an independent rule."""

    full_weights = grids[0.0][2]
    d_nodes, d_rule_weights = leggauss(31)
    e_nodes, e_rule_weights = leggauss(6)

    # Each Gaussian has unit full width at half maximum
    sigma = 1 / (2 * math.sqrt(2 * math.log(2)))

    # The D/D0 weights: the rule on [-2, 2] times the double Gaussian, normalised
    d_points = 2 * d_nodes
    d_weights = 2 * d_rule_weights * (normal_density(d_points, -1, sigma) + normal_density(d_points, +1, sigma))
    d_weights = d_weights / np.sum(d_weights)

    # The E/D weights: the rule on [0, 1/3] times the quadratic, normalised
    e_points = (1 + e_nodes) / 6
    e_weights = (e_rule_weights / 6) * (1 / 16 - (e_points - 1 / 4) ** 2)
    e_weights = e_weights / np.sum(e_weights)

    # D/D0 is the outer index and E/D the inner one
    expected = np.outer(d_weights, e_weights).ravel()
    assert np.allclose(full_weights, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize(('arguments', 'message'), REFUSALS)
def test_grumble_refuses_with_the_m_messages(arguments: tuple[int, int, float], message: str) -> None:
    """The bounds both sides enforce, refused with the `.m`'s own words."""

    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        zfs_sampling(*arguments)


def test_one_call_draws_one_new_figure_with_the_m_titles() -> None:
    """`kfigure()` opens a new figure, scaled by [1.50 0.75], titled as the `.m`'s `ktitle` calls say."""

    # A figure already open stays untouched, because kfigure() calls figure()
    already_open = plt.figure()
    before = set(plt.get_fignums())
    zfs_sampling(30, 5, 0.0)
    new_numbers = set(plt.get_fignums()) - before
    assert len(new_numbers) == 1
    assert already_open.axes == []

    # The two panels carry the .m's titles, in order
    figure = plt.figure(new_numbers.pop())
    assert [axes.get_title() for axes in figure.axes] == ['$D/D_0$ distribution', '$E/D$ distribution']

    # scale_figure([1.50 0.75]) scales the default figure size
    default_width, default_height = _MATLAB_FIGURE_INCHES
    expected_size = [1.50 * default_width, 0.75 * default_height]
    assert np.allclose(figure.get_size_inches(), expected_size, rtol=1e-12, atol=0)


def drawn_panels() -> list[Any]:
    """The two panels of the figure one call draws, after the figure is drawn once."""

    before = set(plt.get_fignums())
    zfs_sampling(30, 5, 0.0)
    new_numbers = set(plt.get_fignums()) - before
    assert len(new_numbers) == 1
    figure = plt.figure(new_numbers.pop())
    figure.canvas.draw()
    return figure.axes


def test_xlim_tight_ends_each_panel_on_its_curve() -> None:
    """`xlim tight` on both panels: x runs from the curve's first node to its last, with no margin."""

    for axes in drawn_panels():
        assert len(axes.lines) == 1
        nodes = axes.lines[0].get_xdata()
        assert np.allclose(axes.get_xlim(), (np.min(nodes), np.max(nodes)), rtol=0, atol=1e-12)


def test_the_automatic_y_limits_end_on_the_ticks_around_each_curve() -> None:
    """No `ylim` in the `.m`: MATLAB ends y on the ticks around the data, 0 to 1 and 0 to 0.07, with no margin."""

    density_panel, quadratic_panel = drawn_panels()
    assert np.allclose(density_panel.get_ylim(), (0.0, 1.0), rtol=0, atol=1e-12)
    assert np.allclose(quadratic_panel.get_ylim(), (0.0, 0.07), rtol=0, atol=1e-12)


def text_sizes(axes: Axes) -> TextSizes:
    """The sizes, in points, of a drawn panel's x tick labels, its y tick labels, and its two axis labels."""

    return (
        {label.get_fontsize() for label in axes.get_xticklabels()},
        {label.get_fontsize() for label in axes.get_yticklabels()},
        axes.xaxis.label.get_fontsize(),
        axes.yaxis.label.get_fontsize(),
    )


def label_with_the_helpers(axes: Axes) -> None:
    """Labels a panel through `kxlabel` and `kylabel`, as the `.m` labels its panels."""

    kxlabel('x', ax=axes)
    kylabel('y', ax=axes)


def label_with_matplotlib(axes: Axes) -> None:
    """Labels a panel through matplotlib's own setters, which set no size."""

    axes.set_xlabel('x')
    axes.set_ylabel('y')


def labelled_panel(draw_labels: Callable[[Axes], None]) -> Axes:
    """The first of two panels of a new `kfigure()` figure, holding one curve, labelled and drawn once."""

    # One curve, as each of the function's panels holds
    figure = kfigure()
    axes = figure.add_subplot(1, 2, 1)
    axes.plot([0.0, 1.0], [0.0, 1.0], 'r-')

    # The labels, then the one draw that makes the tick labels
    draw_labels(axes)
    figure.canvas.draw()
    return axes


def test_the_axis_labels_are_the_m_kxlabel_and_kylabel_calls() -> None:
    """Each panel carries the `.m`'s label text, at the sizes `kxlabel` and `kylabel` give a panel they label."""

    # The two references and the function's panels, all under matplotlib's own sizes
    with matplotlib.rc_context(MATPLOTLIB_TEXT_SIZES):
        by_the_helpers = text_sizes(labelled_panel(label_with_the_helpers))
        by_matplotlib = text_sizes(labelled_panel(label_with_matplotlib))
        panels = drawn_panels()
        drawn = [text_sizes(axes) for axes in panels]

    # The helpers set sizes of their own, so the two ways of labelling can be told apart
    assert by_the_helpers != by_matplotlib

    # The .m's text, in panel order
    assert [(axes.get_xlabel(), axes.get_ylabel()) for axes in panels] == AXIS_LABELS

    # Both panels are labelled as the helpers label a panel
    assert drawn == [by_the_helpers, by_the_helpers]


@pytest.mark.parametrize('tol', [0.0, 1e-4])
@pytest.mark.parametrize(
    'wrap',
    [np.float64, np.array, lambda value: np.array([value]), lambda value: np.array([[value]])],
    ids=['np.float64', '0-d array', '(1,) array', '(1, 1) array'],
)
def test_a_numpy_scalar_or_size_one_tol_gives_the_python_floats_bytes(
    grids: dict[float, Grid], tol: float, wrap: Callable[[float], Any]
) -> None:
    """The `.m`'s scalar is a 1x1 array of any numeric class, so tol held in numpy gives the float's exact output."""

    wrapped = zfs_sampling(30, 5, wrap(tol))
    for returned, expected in zip(wrapped, grids[tol]):
        assert returned.tobytes() == expected.tobytes()


def test_a_numpy_integer_tol_of_zero_keeps_the_whole_grid() -> None:
    """`zfs_sampling(30,5,int64(0))` keeps all 186 nodes in MATLAB, and so does a numpy integer zero here."""

    d_values, e_values, weights = zfs_sampling(30, 5, np.int64(0))
    assert weights.size == 186
    assert d_values.shape == e_values.shape == weights.shape
    assert np.isclose(np.sum(weights), 1.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    'tol',
    [
        pytest.param(True, id='bool'),
        pytest.param(np.bool_(False), id='numpy bool'),
        pytest.param(np.array([1e-4, 1e-3]), id='two elements'),
        pytest.param(np.array([]), id='empty'),
        pytest.param(1e-4 + 0j, id='complex'),
        pytest.param('1e-4', id='string'),
    ],
)
def test_a_tol_that_is_not_a_numeric_real_scalar_is_refused_with_the_m_message(tol: Any) -> None:
    """`isnumeric`, `isreal` and `isscalar` of the `.m` each refuse these, all with the one message."""

    with pytest.raises(ValueError, match='^tol must be a finite non-negative real scalar[.]$'):
        zfs_sampling(30, 5, tol)
