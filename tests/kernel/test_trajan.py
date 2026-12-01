"""Tests for kernel/trajan.py: the padding of a flat 'level_populations' trajectory.

trajan.m pads a flat 'level_populations' trajectory, where the maximum
and the minimum population coincide, by max(0.05*abs(max_val),1e-6) on each
side, because MATLAB's ylim() refuses equal limits. matplotlib does not refuse
them -- it warns 'Attempting to set identical low and high ylims' and expands
the range by its own rule -- so the observable difference the padding makes in
trajan() is the warning and, at zero, the limits themselves.

System: one 1H spin in sphten-liouv, four states and two Zeeman levels. The
unit state puts 0.5 on each level.

The module's last part draws a one-dimensional trajectory in all five branches:
a 1-D vector stands for the .m's N x 1 column, for which every branch reads
size(traj,2) == 1.

Coverage: SCOPE31-PARTIAL -- the one-dimensional trajectory, and the
level_populations y-axis extents: flat trajectories in the floor regime (at zero, and at +/-1e-7, where the floor
beats a non-zero 5 % pad) and in the 5 % regime, a nearly flat trajectory that
the exact flatness test must not pad, and a non-flat control. And the point axis and
the real norm of a complex trajectory, against what trajan.m drew in MATLAB R2025b.
And the .m's plotting statements: the x axis tight to the data (xlim tight), the legend
at the 'Best' location, the coherence-order legend entries written as LaTeX, and the axis
labels drawn by kxlabel and kylabel, which set the text sizes of the axes.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.linalg

from spintropy import assume, basis, create, hamiltonian, kfigure, kxlabel, kylabel, state, trajan, unit_state


@pytest.fixture(scope='module')
def spin_system():
    """A hushed one-proton system in the formalism trajan requires."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [0.0]}})
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


@pytest.fixture(scope='module')
def unit(spin_system):
    """The unit state as a dense column."""
    rho = unit_state(spin_system)
    return rho.toarray() if hasattr(rho, 'toarray') else np.asarray(rho)


def _plot(spin_system, traj):
    """Draw level populations into a fresh figure; return the axes and every warning raised."""
    plt.figure()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        trajan(spin_system, traj, 'level_populations')
    return plt.gca(), [str(w.message) for w in caught]


def test_zero_flat_trajectory_is_padded_by_the_floor(spin_system):
    """max_val == min_val == 0: the 1e-6 floor sets the limits, not matplotlib's own expansion."""
    try:
        ax, _ = _plot(spin_system, np.zeros((4, 5)))
        assert ax.get_ylim() == pytest.approx((-1e-6, 1e-6), rel=1e-12)
    finally:
        plt.close('all')


# MATLAB R2026a, the .m's two pad lines evaluated at max_val = +/-1e-7 and printed
# with %.17g: sign, MATLAB extents [max_val - pad, max_val + pad]
# fmt: off
SMALL_FLAT_EXTENTS = {
    'positive': (1.0, (-8.9999999999999996e-07, 1.1000000000000001e-06)),
    'negative': (-1.0, (-1.1000000000000001e-06, 8.9999999999999996e-07)),
}
# fmt: on


@pytest.mark.parametrize('case', sorted(SMALL_FLAT_EXTENTS))
def test_small_nonzero_flat_trajectory_is_padded_by_the_floor(spin_system, unit, case):
    """0 < |v| < 2e-5: the 1e-6 floor beats a non-zero 5 % pad, so the floor is a maximum, not a zero guard."""
    sign, matlab_extents = SMALL_FLAT_EXTENTS[case]
    try:
        ax, caught = _plot(spin_system, sign * 2e-7 * np.tile(unit, (1, 5)))

        levels = [line.get_ydata() for line in ax.get_lines()]
        v = levels[0][0]
        assert v == sign * 1e-7
        assert all(np.all(y == v) for y in levels), 'the trajectory should be flat'
        assert ax.get_ylim() == matlab_extents
        assert not any('identical low and high ylims' in m for m in caught), caught
    finally:
        plt.close('all')


@pytest.mark.parametrize('sign', [1.0, -1.0])
def test_nonzero_flat_trajectory_is_padded_by_five_percent(spin_system, unit, sign):
    """The commit's probe, the unit state repeated, and its negative: pad 0.05*|v|, no identical-limits warning."""
    try:
        ax, caught = _plot(spin_system, sign * np.tile(unit, (1, 5)))

        levels = [line.get_ydata() for line in ax.get_lines()]
        v = levels[0][0]
        assert v == pytest.approx(sign * 0.5, rel=1e-15)
        assert all(np.all(y == v) for y in levels), 'the trajectory should be flat'
        assert ax.get_ylim() == pytest.approx((v - 0.05 * abs(v), v + 0.05 * abs(v)), rel=1e-12)
        assert not any('identical low and high ylims' in m for m in caught), caught
    finally:
        plt.close('all')


def test_nearly_flat_trajectory_is_not_treated_as_flat(spin_system, unit):
    """The flat test is exact equality, as in the .m: a 1e-9 spread takes the span margins, not a 0.025 pad."""
    try:
        ax, _ = _plot(spin_system, np.hstack([unit, (1 + 2e-9) * unit]))

        levels = np.concatenate([line.get_ydata() for line in ax.get_lines()])
        max_val, min_val = np.max(levels), np.min(levels)
        assert max_val != min_val and np.isclose(max_val, min_val), 'the trajectory must be nearly, not exactly, flat'
        span = max_val - min_val
        assert ax.get_ylim() == pytest.approx((min_val - 0.05 * span, max_val + 0.05 * span), rel=1e-12)
    finally:
        plt.close('all')


def test_nonflat_trajectory_keeps_the_five_percent_margins(spin_system, unit):
    """max_val != min_val: the extents are min - 0.05 span and max + 0.05 span, as before."""
    try:
        ax, _ = _plot(spin_system, np.hstack([unit, 2 * unit, unit]))
        assert ax.get_ylim() == pytest.approx((0.5 - 0.05 * 0.5, 1.0 + 0.05 * 0.5), rel=1e-12)
    finally:
        plt.close('all')


# --------------------------------------------------------------------------
# a one-dimensional trajectory is the N x 1 column of the .m
# --------------------------------------------------------------------------

ALL_PROPERTIES = ['correlation_order', 'coherence_order', 'total_each_spin', 'local_each_spin', 'level_populations']


def _drawn(spin_system, traj, property, time_axis=None):
    """Everything trajan drew into a fresh figure, in a form that compares with ==."""
    plt.figure()
    try:
        trajan(spin_system, traj, property, time_axis)
        ax = plt.gca()
        legend = ax.get_legend()
        return {
            'x': [line.get_xdata().tolist() for line in ax.get_lines()],
            'y': [line.get_ydata().tolist() for line in ax.get_lines()],
            'ylim': ax.get_ylim(),
            'legend': [text.get_text() for text in legend.get_texts()] if legend is not None else None,
            'ylabel': ax.get_ylabel(),
            'title': ax.get_title(),
        }
    finally:
        plt.close('all')


@pytest.fixture(scope='module')
def single_state(spin_system, unit):
    """The unit state plus a little Lz, as a dense column."""
    return unit + 0.1 * state(spin_system, 'Lz', '1H').toarray()


@pytest.mark.parametrize('property', ALL_PROPERTIES)
def test_a_flat_trajectory_draws_what_its_column_draws(spin_system, single_state, property):
    """A 1-D vector, standing for the .m's N x 1 column, gets size(traj,2) == 1 in every branch."""
    assert single_state.shape == (4, 1)
    from_column = _drawn(spin_system, single_state, property)
    from_flat = _drawn(spin_system, single_state.ravel(), property)
    assert from_flat == from_column


@pytest.mark.parametrize('property', ALL_PROPERTIES)
def test_a_flat_trajectory_takes_its_one_time_point(spin_system, single_state, property):
    """numel(time_axis) == size(trajectory,2) == 1, so one time point is the legal axis."""
    drawn = _drawn(spin_system, single_state.ravel(), property, np.array([3.0]))
    assert drawn == _drawn(spin_system, single_state, property, np.array([3.0]))
    assert all(x == [3.0] for x in drawn['x'])


def test_a_flat_trajectory_plots_the_norm_without_the_unit_state(spin_system, single_state):
    """An identity: the one-spin correlation amplitude of unit + 0.1 Lz is the norm of 0.1 Lz."""
    drawn = _drawn(spin_system, single_state.ravel(), 'correlation_order')
    lz_norm = 0.1 * np.linalg.norm(state(spin_system, 'Lz', '1H').toarray())
    assert len(drawn['y']) == 1
    assert drawn['y'][0] == pytest.approx([lz_norm], rel=1e-14)


def test_a_flat_trajectory_keeps_its_level_populations_at_unit_trace(spin_system, single_state):
    """An identity: Lz is traceless, so the populations of unit + 0.1 Lz sum to those of the unit state."""
    drawn = _drawn(spin_system, single_state.ravel(), 'level_populations')
    assert len(drawn['y']) == 1
    assert len(drawn['y'][0]) == 2
    assert sum(drawn['y'][0]) == pytest.approx(1.0, rel=1e-14)
    assert drawn['y'][0][0] != drawn['y'][0][1]


def test_a_flat_trajectory_of_the_wrong_length_is_still_refused(spin_system):
    with pytest.raises(ValueError, match='trajectory dimension should match basis dimension.'):
        trajan(spin_system, np.zeros(3), 'correlation_order')


@pytest.fixture(scope='module')
def coupled_pair():
    """The system and the trajectory that trajan.m drew in MATLAB R2025b: L+ under J-coupling."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush'}
    coupling = [[None, 10.0], [None, None]]
    inter = {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': coupling}}
    system = basis(create(sys_spec, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    rho = state(system, 'L+', '1H').toarray()
    rho = rho / np.linalg.norm(rho, 2)
    generator, _ = hamiltonian(assume(system, 'nmr'))
    generator = generator.toarray() if hasattr(generator, 'toarray') else generator
    columns = [scipy.linalg.expm(-1j * generator * time) @ rho for time in (0.0, 0.01, 0.02, 0.03)]
    return system, np.hstack(columns)


def test_the_point_axis_counts_trajectory_points_from_one(coupled_pair):
    """plot(result') of a matrix: 2 lines with XData [1 2 3 4], where matplotlib's default counts from 0."""
    system, trajectory = coupled_pair
    drawn = _drawn(system, trajectory, 'correlation_order')
    assert drawn['x'] == [[1, 2, 3, 4], [1, 2, 3, 4]]
    assert drawn['legend'] == ['1-spin', '2-spin']


@pytest.mark.filterwarnings('ignore:Mismatched number of handles and labels')
def test_one_trajectory_point_on_the_point_axis_is_one_line_along_the_properties(coupled_pair):
    """plot(result') of a one-row matrix, in MATLAB: one line, XData [1 2], YData [0.951125 0.308805], one label."""
    system, trajectory = coupled_pair
    plt.figure()
    try:
        trajan(system, trajectory[:, 1:2], 'correlation_order')
        ax = plt.gca()
        lines = ax.get_lines()
        assert len(lines) == 1
        assert lines[0].get_xdata().tolist() == [1, 2]
        assert lines[0].get_ydata() == pytest.approx([0.951125, 0.308805], rel=1e-5)
        assert lines[0].get_color() == pytest.approx([0.75, 0.1875, 0.1875])
        assert ax.get_xlabel() == 'trajectory point'
        assert [text.get_text() for text in ax.get_legend().get_texts()] == ['1-spin']
    finally:
        plt.close('all')


def test_one_trajectory_point_on_a_time_axis_is_still_one_point_per_property(coupled_pair):
    """plot(0.5,result') in MATLAB: 2 lines of one point each at x=0.5, which trajan() draws too."""
    system, trajectory = coupled_pair
    drawn = _drawn(system, trajectory[:, 1:2], 'correlation_order', np.array([0.5]))
    assert drawn['x'] == [[0.5], [0.5]]


@pytest.mark.parametrize('property', ['correlation_order', 'coherence_order', 'total_each_spin', 'local_each_spin'])
def test_a_complex_trajectory_has_a_real_norm(coupled_pair, property):
    """x.*conj(x) is real in MATLAB, measured isreal: the sum stays real, with no complex value to discard."""
    system, trajectory = coupled_pair
    assert np.iscomplexobj(trajectory)
    with warnings.catch_warnings():
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        drawn = _drawn(system, trajectory, property)
    assert all(np.isrealobj(y) for y in drawn['y'])


def test_the_real_norm_is_the_two_norm_of_the_subspace(coupled_pair):
    """An identity: the correlation-order lines sum in quadrature to the norm of the column less its unit part."""
    system, trajectory = coupled_pair
    drawn = _drawn(system, trajectory, 'correlation_order')
    unit = unit_state(system)
    column = trajectory[:, 2:3] - (unit @ unit.conj().T) @ trajectory[:, 2:3]
    quadrature = np.sqrt(sum(y[2] ** 2 for y in drawn['y']))
    assert quadrature == pytest.approx(np.linalg.norm(column), rel=1e-13)


@pytest.mark.filterwarnings('ignore:Mismatched number of handles and labels')
def test_one_trajectory_point_is_one_line_whose_values_hold_the_columns_norm(coupled_pair):
    """plot(result') of a one-row matrix is one line, XData 1:k, and its k amplitudes sum in quadrature to the norm."""
    system, trajectory = coupled_pair
    drawn = _drawn(system, trajectory[:, 2:3], 'correlation_order')
    assert drawn['x'] == [[1, 2]]
    unit = unit_state(system)
    column = trajectory[:, 2:3] - (unit @ unit.conj().T) @ trajectory[:, 2:3]
    assert np.hypot(*drawn['y'][0]) == pytest.approx(np.linalg.norm(column), rel=1e-13)


# --------------------------------------------------------------------------
# xlim tight, and the legend as klegend(gca,legend_text,'Location','Best') draws it
# --------------------------------------------------------------------------

# A time axis whose ends sit between ticks, so that tick-aligned or padded limits miss them
OFF_TICK_TIME_AXIS = np.array([0.013, 0.021, 0.034, 0.047])


@pytest.mark.parametrize('open_figure', [plt.figure, kfigure], ids=['figure', 'kfigure'])
def test_the_time_axis_is_tight_to_the_trajectory(coupled_pair, open_figure):
    """xlim tight: the x axis runs from the first time point to the last, with no margin and no tick rounding."""
    system, trajectory = coupled_pair
    open_figure()
    try:
        trajan(system, trajectory, 'correlation_order', OFF_TICK_TIME_AXIS)
        assert plt.gca().get_xlim() == (0.013, 0.047)
    finally:
        plt.close('all')


@pytest.mark.parametrize('open_figure', [plt.figure, kfigure], ids=['figure', 'kfigure'])
def test_the_point_axis_is_tight_to_the_trajectory(coupled_pair, open_figure):
    """xlim tight on the point axis: from point 1 to point 100, where padding or tick rounding starts at 0 or below."""
    system, trajectory = coupled_pair
    open_figure()
    try:
        trajan(system, np.tile(trajectory, (1, 25)), 'coherence_order')
        assert plt.gca().get_xlim() == (1.0, 100.0)
    finally:
        plt.close('all')


@pytest.mark.parametrize('property', ['correlation_order', 'coherence_order', 'total_each_spin', 'local_each_spin'])
def test_the_legend_is_placed_where_matplotlib_finds_best(coupled_pair, property):
    """klegend(...,'Location','Best',...): the legend takes the best location, not a fixed corner."""
    from matplotlib.legend import Legend

    system, trajectory = coupled_pair
    plt.figure()
    try:
        trajan(system, trajectory, property)
        assert plt.gca().get_legend()._loc == Legend.codes['best']
    finally:
        plt.close('all')


def test_the_coherence_order_legend_is_written_as_latex(coupled_pair):
    """['$' num2str(order) '$'], which klegend's LaTeX interpreter sets as a number with a true minus sign."""
    system, trajectory = coupled_pair
    drawn = _drawn(system, trajectory, 'coherence_order')
    assert drawn['legend'] == ['$-2$', '$-1$', '$0$', '$1$', '$2$']


def test_level_populations_draw_no_legend(spin_system, unit):
    """The .m builds no legend_text in the level_populations branch, so no legend is drawn."""
    drawn = _drawn(spin_system, np.hstack([unit, 2 * unit, unit]), 'level_populations')
    assert drawn['legend'] is None


# --------------------------------------------------------------------------
# the labels, as kxlabel('trajectory point') and kylabel(label_text) draw them
# --------------------------------------------------------------------------

# matplotlib's own text sizes, whatever an earlier test left in rcParams
MATPLOTLIB_TEXT_SIZES = {
    'font.size': 10.0,
    'xtick.labelsize': 'medium',
    'ytick.labelsize': 'medium',
    'axes.labelsize': 'medium',
}


def _text_sizes(axes):
    """The sizes, in points, of a drawn axes' x tick labels, its y tick labels and its two axis labels."""

    axes.figure.canvas.draw()
    return (
        {label.get_fontsize() for label in axes.get_xticklabels()},
        {label.get_fontsize() for label in axes.get_yticklabels()},
        axes.xaxis.label.get_fontsize(),
        axes.yaxis.label.get_fontsize(),
    )


def _labelled_reference(by_the_helpers):
    """The text sizes of a fresh axes holding one line, labelled by kxlabel and kylabel or by matplotlib."""

    # One line on a fresh axes
    figure = plt.figure()
    axes = figure.add_subplot()
    axes.plot([0.0, 1.0], [0.0, 1.0])

    # Its labels, through the helpers or through matplotlib's own setters
    if by_the_helpers:
        kxlabel('x', ax=axes)
        kylabel('y', ax=axes)
    else:
        axes.set_xlabel('x')
        axes.set_ylabel('y')

    # The sizes once drawn
    sizes = _text_sizes(axes)
    plt.close(figure)
    return sizes


@pytest.mark.parametrize(
    'time_axis, x_label',
    [(None, 'trajectory point'), (OFF_TICK_TIME_AXIS, '')],
    ids=['point axis', 'time axis'],
)
def test_the_axes_are_labelled_by_kxlabel_and_kylabel(coupled_pair, time_axis, x_label):
    """kxlabel('trajectory point') on the point axis only, and kylabel(label_text) on both, as trajan.m labels them."""
    system, trajectory = coupled_pair

    # The two ways of labelling, and trajan's axes, all from matplotlib's own sizes
    try:
        with matplotlib.rc_context(MATPLOTLIB_TEXT_SIZES):
            by_the_helpers = _labelled_reference(True)
            by_matplotlib = _labelled_reference(False)
            plt.figure()
            trajan(system, trajectory, 'correlation_order', time_axis)
            axes = plt.gca()
            drawn = _text_sizes(axes)
            labels = (axes.get_xlabel(), axes.get_ylabel())
    finally:
        plt.close('all')

    # The helpers set sizes of their own, so the two ways of labelling can be told apart
    assert by_the_helpers != by_matplotlib

    # The .m's text, and the sizes the helpers give the whole axes
    assert labels == (x_label, 'correlation order amplitude')
    assert drawn == by_the_helpers


@pytest.mark.parametrize('points', [1, 3])
def test_one_property_is_one_line_counted_from_one_at_any_length(points):
    """plot(result') of a one-column matrix, or of a scalar: one line, XData 1:points, on a lone spin's one order."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0]}, 'coupling': {'scalar': [[None]]}}
    system = basis(create(sys_spec, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    column = state(system, 'L+', '1H').toarray()
    trajectory = column @ np.arange(1.0, points + 1.0).reshape(1, -1)
    drawn = _drawn(system, trajectory, 'correlation_order')
    assert drawn['x'] == [list(range(1, points + 1))]
    amplitudes = np.linalg.norm(column) * np.arange(1.0, points + 1.0)
    assert drawn['y'][0] == pytest.approx(amplitudes.tolist(), rel=1e-14)
