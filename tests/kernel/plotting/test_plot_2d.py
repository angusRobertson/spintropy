"""Colorbar-reuse, complex-branch and all-zero tests for kernel/plotting/plot_2d.py.

The colorbar-reuse group pins the axes geometry described below. Two of
the all-zero tests pin exactness: nnz(spectrum) is a test for any non-zero
element, so a 1e-12 spectrum is contoured, and colorbar(gca,'off') runs
whatever sys.disable holds.

glucose_exsy_b.py calls plot_2d from inside a Nelder-Mead error function, so
the same pair of axes is redrawn once per fit iteration. plot_2d.m ends with

    colorbar(gca,'southoutside');

and MATLAB replaces the colorbar an axes already has. matplotlib's
plt.colorbar(cs, ax=ax) instead CREATES one each time and shrinks ax to make
room for it; ax.cla() does not return the space. Without the reuse the axes
height decays geometrically until its transform is singular, and matplotlib's
transform inversion raises numpy.linalg.LinAlgError: Singular matrix.

These tests pin the axes geometry rather than the exception, because the
exception only appears after enough iterations to reach machine zero — the
defect is the shrinkage, and the crash is just its late symptom.

The colour-bar group reads the bar as drawn: a strip of the whole colour map
over the contour levels' range with evenly spaced ticks, as MATLAB's colorbar
shows, not matplotlib's line-per-level bar of a contour set; as long as the
square plot box is wide, with no layout engine and under the tight, the
constrained and kfigure's own layout; and at MATLAB's distance below the x
label and MATLAB's thickness, in a single axes, in a 2 x 2 grid and after the
figure is enlarged, as plot_3d enlarges it. On an axes placed by hand, which
is on no grid, it pins the share of the height the bar's room takes, and that
the removal does not give it back.

The contour lines are 0.5 pt wide at every level, the width MATLAB R2025b gives
a contour line when none is named, for each sign of contour and in both panels
of a complex spectrum. The width tests draw under matplotlib's own default,
which gives a contour line the width of any line, 1.5 pt, and which the
contours must not take.

plot_2d.m labels its axes with kxlabel and kylabel, on the path that contours
and on the all-zero path alike, and so does plot_2d: the label tests compare
the axes it draws with axes that kxlabel and kylabel labelled with the same
text, the labels and every tick label alike.

plot_2d.m draws box on; kgrid; axis square; on both paths, and so does
plot_2d: the grid test reads the colour of every grid line, which is kgrid.m's
[0.85 0.85 0.85] and not matplotlib's default grey, the grid under the data,
and the box, contoured and all-zero.

Coverage: SCOPE31-PARTIAL — this pins the specific behaviour described
above, the complex-spectrum return contract and the figure its panels go
into, the all-zero branch, a spectrum holding a NaN, the width of the
contour lines, the labels of the axes and the grid. It is not full coverage of
src/spintropy/kernel/plotting/plot_2d.py.
"""

from __future__ import annotations

import struct

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgb
from matplotlib.contour import ContourSet

from spintropy import kfigure, kxlabel, kylabel, plot_2d

REDRAWS = 12


@pytest.fixture
def spin_system():
    return {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}}


@pytest.fixture
def spectrum():
    """A 2-D spectrum with both positive and negative lobes."""
    grid = np.linspace(-3, 3, 32)
    f2, f1 = np.meshgrid(grid, grid, indexing='ij')
    return np.exp(-((f1 - 1) ** 2 + (f2 - 1) ** 2)) - np.exp(-((f1 + 1) ** 2 + (f2 + 1) ** 2))


@pytest.fixture
def parameters():
    return {'sweep': [1000.0, 1000.0], 'spins': ['1H', '1H'], 'offset': [0.0, 0.0], 'axis_units': 'Hz'}


def _redraw(spin_system, spectrum, parameters, ax):
    """One fitting-loop iteration, exactly as glucose_exsy_b does it."""
    ax.cla()
    plot_2d(spin_system, spectrum, parameters, 20, [0.01, 0.2, 0.5, 1.0], 2, 256, 6, 'both', ax=ax)


def test_axes_do_not_shrink_when_redrawn(spin_system, spectrum, parameters):
    """Repeated plot_2d calls must leave the axes the size they found it."""
    fig, ax = plt.subplots()
    try:
        _redraw(spin_system, spectrum, parameters, ax)
        first = ax.get_position().height

        for _ in range(REDRAWS - 1):
            _redraw(spin_system, spectrum, parameters, ax)

        assert ax.get_position().height == pytest.approx(first, rel=1e-9), 'the axes lost height to a second colorbar'
    finally:
        plt.close(fig)


def test_only_one_colorbar_is_ever_created(spin_system, spectrum, parameters):
    """One colorbar per axes, as in MATLAB — not one per call."""
    fig, ax = plt.subplots()
    try:
        for _ in range(REDRAWS):
            _redraw(spin_system, spectrum, parameters, ax)

        # the plotting axes plus exactly one colorbar axes
        assert len(fig.axes) == 2, f'expected 2 axes, found {len(fig.axes)} — colorbars are stacking'
    finally:
        plt.close(fig)


def test_axes_transform_stays_invertible(spin_system, spectrum, parameters):
    """The failure glucose_exsy_b actually hit, reached the same way."""
    fig, ax = plt.subplots()
    try:
        for _ in range(REDRAWS):
            _redraw(spin_system, spectrum, parameters, ax)

        # LinAlgError('Singular matrix') here is the crash a shrinking axes ends in
        np.linalg.inv(ax.transAxes.get_matrix())
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_colorbar_can_still_be_disabled(spin_system, spectrum, parameters):
    """sys.disable = ['colorbar'] must keep suppressing it."""
    spin_system['sys']['disable'] = ['colorbar']
    fig, ax = plt.subplots()
    try:
        for _ in range(3):
            _redraw(spin_system, spectrum, parameters, ax)

        assert len(fig.axes) == 1, 'no colorbar axes should have been made'
    finally:
        plt.close(fig)


# --- complex-spectrum branch -----------------------------------------------------


@pytest.fixture
def complex_spectrum():
    """A non-square complex spectrum, so a transpose changes the shape."""
    g1 = np.linspace(-3, 3, 12)
    g2 = np.linspace(-3, 3, 16)
    f1, f2 = np.meshgrid(g1, g2, indexing='ij')
    real_part = np.exp(-((f1 - 1) ** 2 + (f2 - 1) ** 2)) - np.exp(-((f1 + 1) ** 2 + (f2 + 1) ** 2))
    imag_part = np.exp(-((f1 + 1) ** 2 + (f2 - 1) ** 2)) - np.exp(-((f1 - 1) ** 2 + (f2 + 1) ** 2))
    return real_part + 1j * imag_part


@pytest.fixture
def hetero_parameters():
    return {'sweep': [1000.0, 800.0], 'spins': ['1H', '13C'], 'offset': [0.0, 0.0], 'axis_units': 'Hz'}


def test_complex_branch_returns_the_plain_transpose(spin_system, complex_spectrum, hetero_parameters):
    """plot_2d.m ends the complex branch with transpose(spectrum) -- NOT the conjugate transpose."""
    try:
        _, _, returned = plot_2d(
            spin_system, complex_spectrum, hetero_parameters, 4, [0.10, 0.80, 0.10, 0.80], 1, 32, 2, 'both'
        )

        assert returned.shape == complex_spectrum.T.shape
        assert np.array_equal(returned, complex_spectrum.T), 'the complex branch must return the plain transpose'
        assert not np.array_equal(returned, complex_spectrum.conj().T), "MATLAB uses transpose(), not ' "
    finally:
        plt.close('all')


def test_complex_branch_assigns_the_axes(spin_system, complex_spectrum, hetero_parameters):
    """The complex branch assigns [axis_f1,axis_f2] from the real-part recursion."""
    try:
        axis_f1, axis_f2, _ = plot_2d(
            spin_system, complex_spectrum, hetero_parameters, 4, [0.10, 0.80, 0.10, 0.80], 1, 32, 2, 'both'
        )

        assert axis_f1 is not None and axis_f2 is not None
        assert axis_f1.size == complex_spectrum.shape[1]
        assert axis_f2.size == complex_spectrum.shape[0]
    finally:
        plt.close('all')


# --- all-zero spectrum -----------------------------------------------------------

ZERO_ARGS = (4, [0.10, 0.80, 0.10, 0.80], 1, 32, 2, 'both')


def _contour_sets(ax):
    return [c for c in ax.collections if isinstance(c, ContourSet)]


def test_all_zero_spectrum_draws_a_labelled_placeholder(hetero_parameters, capsys):
    """No contour, the words 'all-zero spectrum' centred, the axes ranged and labelled."""
    spin_system = {'sys': {'output': 1, 'disable': []}, 'inter': {'magnet': 14.1}}
    zeros = np.zeros((12, 16))
    fig, ax = plt.subplots()
    try:
        axis_f1, axis_f2, returned = plot_2d(spin_system, zeros, hetero_parameters, *ZERO_ARGS, ax=ax)

        assert len(ax.texts) == 1
        text = ax.texts[0]
        assert text.get_text() == 'all-zero spectrum'
        assert text.get_position() == pytest.approx((np.mean(axis_f2), np.mean(axis_f1)), rel=1e-15)
        assert text.get_ha() == 'center' and text.get_va() == 'center'

        assert _contour_sets(ax) == [], 'an all-zero spectrum must not be contoured'
        assert ax.get_xlim() == pytest.approx((np.max(axis_f2), np.min(axis_f2)), rel=1e-15)
        assert ax.get_ylim() == pytest.approx((np.max(axis_f1), np.min(axis_f1)), rel=1e-15)
        assert ax.get_xlabel() == 'F2: 13C linear frequency / Hz'
        assert ax.get_ylabel() == 'F1: 1H linear frequency / Hz'

        assert np.array_equal(returned, zeros.T)
        assert 'produced no contours' not in capsys.readouterr().out
    finally:
        plt.close(fig)


def test_all_zero_limits_are_min_max_on_a_descending_ppm_axis(spin_system):
    """xlim/ylim take min and max, not the end points: a 15N ppm axis runs downhill."""
    parameters = {'sweep': [20000.0, 20000.0], 'spins': ['15N', '1H'], 'offset': [0.0, 0.0], 'axis_units': 'ppm'}
    fig, ax = plt.subplots()
    try:
        axis_f1, axis_f2, _ = plot_2d(spin_system, np.zeros((12, 16)), parameters, *ZERO_ARGS, ax=ax)

        assert axis_f1[0] > axis_f1[-1], 'the 15N axis must be descending for this test to mean anything'
        assert ax.get_ylim() == pytest.approx((np.max(axis_f1), np.min(axis_f1)), rel=1e-15)
        assert ax.get_xlim() == pytest.approx((np.max(axis_f2), np.min(axis_f2)), rel=1e-15)
    finally:
        plt.close(fig)


@pytest.mark.parametrize('caller_clears', [False, True])
def test_all_zero_spectrum_strips_a_reused_colour_bar(spin_system, complex_spectrum, hetero_parameters, caller_clears):
    """colorbar(gca,'off'): the old bar goes, its space comes back, and the next plot makes a new one."""
    lobes = np.real(complex_spectrum)
    fig, ax = plt.subplots()
    try:
        height = ax.get_position().height
        plot_2d(spin_system, lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        assert len(fig.axes) == 2, 'the non-zero plot should have made a colour bar'
        assert ax.get_position().height < height

        # The glucose_exsy_b fitting-loop pattern clears the axes between calls
        if caller_clears:
            ax.cla()
        plot_2d(spin_system, np.zeros_like(lobes), hetero_parameters, *ZERO_ARGS, ax=ax)

        assert len(fig.axes) == 1, 'the stale colour bar survived the all-zero plot'
        assert getattr(ax, '_spintropy_colorbar', None) is None
        assert ax.get_position().height == pytest.approx(height, rel=1e-12)
        assert _contour_sets(ax) == [], 'the previous contours survived the all-zero plot'

        plot_2d(spin_system, lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        assert len(fig.axes) == 2, 'the next non-zero plot must make a fresh colour bar'
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_all_zero_plot_removes_the_colour_bar_whatever_sys_disable_holds(complex_spectrum, hetero_parameters):
    """colorbar(gca,'off') is unconditional; only the creation block reads sys.disable."""
    lobes = np.real(complex_spectrum)
    fig, ax = plt.subplots()
    try:
        enabled = {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}}
        plot_2d(enabled, lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        assert len(fig.axes) == 2, 'the non-zero plot should have made a colour bar'

        disabled = {'sys': {'output': 'hush', 'disable': ['colorbar']}, 'inter': {'magnet': 14.1}}
        plot_2d(disabled, np.zeros_like(lobes), hetero_parameters, *ZERO_ARGS, ax=ax)
        assert len(fig.axes) == 1, "the stale colour bar survived because sys.disable held 'colorbar'"
    finally:
        plt.close(fig)


def test_tiny_nonzero_spectrum_is_contoured_not_placeheld(spin_system, complex_spectrum, hetero_parameters):
    """nnz is exact: a spectrum of order 1e-12 is contoured and coloured, not drawn as all-zero."""
    fig, ax = plt.subplots()
    try:
        plot_2d(spin_system, 1e-12 * np.real(complex_spectrum), hetero_parameters, *ZERO_ARGS, ax=ax)

        assert len(ax.texts) == 0, 'a non-zero spectrum must not get the all-zero placeholder'
        assert len(_contour_sets(ax)) == 1
        assert len(fig.axes) == 2, 'a non-zero spectrum is coloured and gets its colour bar'
    finally:
        plt.close(fig)


def test_tiny_nonzero_redraw_keeps_the_reused_colour_bar(spin_system, complex_spectrum, hetero_parameters):
    """A 1e-12 spectrum on a reused axes never reaches the all-zero removal: plot_2d's one colour bar is kept."""
    lobes = np.real(complex_spectrum)
    fig, ax = plt.subplots()
    try:
        plot_2d(spin_system, lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        colour_bar = ax._spintropy_colorbar

        plot_2d(spin_system, 1e-12 * lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        assert ax._spintropy_colorbar is colour_bar, 'the colour bar was removed and remade'
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)


@pytest.mark.parametrize('scale', [1.0, 1e-12])
def test_nonzero_redraw_with_the_colour_bar_disabled_removes_the_old_one(complex_spectrum, hetero_parameters, scale):
    """MATLAB R2026a, colorbars 1->0 for a unit and a 1e-12 spectrum: contour clears it, and creation is disabled."""
    lobes = np.real(complex_spectrum)
    fig, ax = plt.subplots()
    try:
        enabled = {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}}
        plot_2d(enabled, lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        assert len(fig.axes) == 2

        disabled = {'sys': {'output': 'hush', 'disable': ['colorbar']}, 'inter': {'magnet': 14.1}}
        plot_2d(disabled, scale * lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        assert len(fig.axes) == 1, "the stale colour bar survived a non-zero plot with 'colorbar' disabled"
        assert ax._spintropy_colorbar is None

        plot_2d(enabled, lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        assert len(fig.axes) == 2, 'the next plot with the colour bar enabled must make a fresh one'
    finally:
        plt.close(fig)


def test_disabled_colour_bar_on_a_fresh_axes_is_not_an_error(complex_spectrum, hetero_parameters):
    """With no bar to remove the disabled branch does nothing."""
    fig, ax = plt.subplots()
    try:
        disabled = {'sys': {'output': 'hush', 'disable': ['colorbar']}, 'inter': {'magnet': 14.1}}
        plot_2d(disabled, np.real(complex_spectrum), hetero_parameters, *ZERO_ARGS, ax=ax)
        assert len(fig.axes) == 1
        assert _contour_sets(ax)[0].colorbar is None
    finally:
        plt.close(fig)


def _colour_map(spin_system, spectrum, parameters, delta, ncol, signs):
    """The colour rows plot_2d gave its contours, which MATLAB's colormap(gca,colors) holds."""
    fig, ax = plt.subplots()
    try:
        plot_2d(spin_system, spectrum, parameters, 20, delta, 2, ncol, 6, signs, ax=ax)
        return np.array(_contour_sets(ax)[0].cmap.colors)
    finally:
        plt.close(fig)


def test_a_one_row_red_ramp_takes_the_end_colour(spin_system, spectrum, parameters):
    """linspace(0,1,1) is 1 in MATLAB, so colors=0.9*(1-[0 1 1]).^6 is [0.9 0 0], where np.linspace's 0 gives grey."""
    colours = _colour_map(spin_system, np.abs(spectrum) + 1.0, parameters, [0.05, 0.5, 0.05, 0.5], 1, 'positive')
    assert colours == pytest.approx(np.array([[0.9, 0.0, 0.0]]), abs=1e-15)


def test_a_one_row_blue_ramp_takes_the_end_colour(spin_system, parameters):
    """linspace(1,0,1) is 0 in MATLAB, so the blue row is 0.9*(1-[0 0 0]).^6, grey, where np.linspace's 1 gives blue."""
    grid = np.linspace(-3, 3, 32)
    f2, f1 = np.meshgrid(grid, grid, indexing='ij')
    lobes = np.exp(-((f1 - 1) ** 2 + (f2 - 1) ** 2)) - (1 / 300) * np.exp(-((f1 + 1) ** 2 + (f2 + 1) ** 2))
    colours = _colour_map(spin_system, lobes, parameters, [0.05, 0.5, 0.05, 0.5], 256, 'both')
    assert colours[0] == pytest.approx([0.9, 0.9, 0.9], abs=1e-15)
    assert colours.shape == (257, 3)


def test_ramps_of_several_rows_are_what_they_were(spin_system, spectrum, parameters):
    """The equal working input: a two-signed map of many rows, against the .m's formula spelled in numpy."""
    colours = _colour_map(spin_system, spectrum, parameters, [0.05, 0.5, 0.05, 0.5], 32, 'both')
    blue_rows = int(np.sum(colours[:, 2] >= colours[:, 0]) - 1)
    red_rows = colours.shape[0] - blue_rows
    blue_ramp = np.linspace(1, 0, blue_rows)
    red_ramp = np.linspace(0, 1, red_rows)
    expected = (
        0.9
        * (
            1
            - np.vstack(
                [
                    np.column_stack([blue_ramp, blue_ramp, np.zeros(blue_rows)]),
                    np.column_stack([np.zeros(red_rows), red_ramp, red_ramp]),
                ]
            )
        )
        ** 6
    )
    assert colours == pytest.approx(expected, abs=1e-14)


def test_purely_imaginary_spectrum_draws_the_placeholder_for_its_real_part(
    spin_system, complex_spectrum, hetero_parameters
):
    """A purely imaginary spectrum: the real panel is empty and labelled, the imaginary panel is contoured."""
    try:
        axis_f1, axis_f2, _ = plot_2d(spin_system, 1j * np.imag(complex_spectrum), hetero_parameters, *ZERO_ARGS)

        panels = {ax.get_title(): ax for ax in plt.gcf().axes if ax.get_title()}
        real_ax = panels['Real part of the complex spectrum.']
        imag_ax = panels['Imaginary part of the complex spectrum.']
        assert [t.get_text() for t in real_ax.texts] == ['all-zero spectrum']
        assert _contour_sets(real_ax) == []
        assert len(imag_ax.texts) == 0
        assert len(_contour_sets(imag_ax)) == 1
        assert axis_f1.size == complex_spectrum.shape[1]
        assert axis_f2.size == complex_spectrum.shape[0]
    finally:
        plt.close('all')


def test_nonzero_spectrum_with_no_requested_levels_still_warns(complex_spectrum, hetero_parameters, capsys):
    """The empty-contour warning stays reachable: 'positive' on an all-negative spectrum."""
    spin_system = {'sys': {'output': 1, 'disable': []}, 'inter': {'magnet': 14.1}}
    negative = -np.abs(np.real(complex_spectrum)) - 0.01
    fig, ax = plt.subplots()
    try:
        plot_2d(spin_system, negative, hetero_parameters, 4, [0.10, 0.80, 0.10, 0.80], 1, 32, 2, 'positive', ax=ax)

        assert 'WARNING - spectrum contouring produced no contours' in capsys.readouterr().out
        assert len(ax.texts) == 0
    finally:
        plt.close(fig)


# --- a spectrum with a NaN -------------------------------------------------------

# max(spectrum,[],'all') and min(spectrum,[],'all') omit NaN, so a spectrum holding a NaN is contoured around it.
# The levels are contspacing.m's in MATLAB R2025b for this spectrum, smax 1 and smin -0.2, printed with %bx;
# the spectrum is 3 x 3 because ft_axis refuses fewer than three points
NAN_SPECTRUM = np.array([[1.0, np.nan, 0.25], [0.5, -0.2, 0.1], [0.0, 0.75, -0.1]])
NAN_ARGS = (20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, 'both')


def _double(word):
    """The double that MATLAB printed with %bx."""
    return struct.unpack('>d', bytes.fromhex(word))[0]


def test_a_nan_is_omitted_from_the_extents_and_the_spectrum_is_contoured(spin_system, parameters):
    """Forty levels from MATLAB's smax and smin, and the NaN handed back in its place."""
    fig, ax = plt.subplots()
    try:
        _, _, returned = plot_2d(spin_system, NAN_SPECTRUM, parameters, *NAN_ARGS, ax=ax)

        contours = _contour_sets(ax)
        assert len(contours) == 1
        levels = contours[0].levels
        assert levels.size == 40
        matlab_bits = ('bfa47ae147ae147c', 'bf70624dd2f1a9fc', '3f947ae147ae147b', '3fc999999999999a')
        np.testing.assert_allclose(levels[[0, 19, 20, 39]], [_double(word) for word in matlab_bits], rtol=4e-16, atol=0)
        np.testing.assert_array_equal(returned, NAN_SPECTRUM.T)
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_a_contour_stays_out_of_every_cell_that_touches_a_nan(spin_system, parameters):
    """MATLAB's contourc leaves those cells empty, where matplotlib's default contours a cell over its other corners."""
    grid = np.linspace(-3, 3, 9)
    coordinate_1, coordinate_2 = np.meshgrid(grid, grid, indexing='ij')
    holed = np.exp(-((coordinate_1 - 1) ** 2 + (coordinate_2 - 1) ** 2))
    holed[4, 5] = np.nan
    fig, ax = plt.subplots()
    try:
        axis_f1, axis_f2, returned = plot_2d(spin_system, holed, parameters, *NAN_ARGS, ax=ax)

        # The open rectangle of the four cells around the NaN, in the coordinates the contour was drawn in
        row, column = np.argwhere(np.isnan(returned))[0]
        x_low, x_high = sorted((axis_f2[column - 1], axis_f2[column + 1]))
        y_low, y_high = sorted((axis_f1[row - 1], axis_f1[row + 1]))
        segments = [segment for level in _contour_sets(ax)[0].allsegs for segment in level if len(segment)]
        points = np.vstack(segments)

        # A vertex on a cell edge is interpolated, so it can sit one rounding error off the axis value
        margin = 1e-9 * min(abs(axis_f2[1] - axis_f2[0]), abs(axis_f1[1] - axis_f1[0]))
        inside = (
            (x_low + margin < points[:, 0])
            & (points[:, 0] < x_high - margin)
            & (y_low + margin < points[:, 1])
            & (points[:, 1] < y_high - margin)
        )
        assert points.shape[0] > 0
        assert not inside.any()
    finally:
        plt.close(fig)


def test_the_cells_around_a_nan_are_the_only_thing_that_changes(spin_system, spectrum, parameters):
    """A spectrum with no NaN draws the same segments as matplotlib's default contour of the same levels."""
    fig, (drawn_ax, plain_ax) = plt.subplots(1, 2)
    try:
        axis_f1, axis_f2, returned = plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=drawn_ax)
        drawn = _contour_sets(drawn_ax)[0]
        plain = plain_ax.contour(axis_f2, axis_f1, returned, levels=drawn.levels)
        for drawn_level, plain_level in zip(drawn.allsegs, plain.allsegs, strict=True):
            for drawn_segment, plain_segment in zip(drawn_level, plain_level, strict=True):
                np.testing.assert_array_equal(drawn_segment, plain_segment)
    finally:
        plt.close(fig)


def test_a_nan_does_not_change_the_levels_of_the_rest_of_the_spectrum(spin_system, spectrum, parameters):
    """A NaN away from both extents gives the same levels as the clean spectrum."""
    holed = spectrum.copy()
    holed[0, 0] = np.nan
    fig, (clean_ax, holed_ax) = plt.subplots(1, 2)
    try:
        plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=clean_ax)
        plot_2d(spin_system, holed, parameters, *ZERO_ARGS, ax=holed_ax)

        np.testing.assert_array_equal(_contour_sets(clean_ax)[0].levels, _contour_sets(holed_ax)[0].levels)
    finally:
        plt.close(fig)


def test_an_all_nan_spectrum_is_refused_as_contspacing_refuses_it(spin_system, parameters):
    """max of an all-NaN spectrum is NaN in MATLAB too, and contspacing.m stops at this message."""
    fig, ax = plt.subplots()
    try:
        with pytest.warns(RuntimeWarning, match='All-NaN'), pytest.raises(ValueError, match='smax must be a finite'):
            plot_2d(spin_system, np.full((3, 3), np.nan), parameters, *NAN_ARGS, ax=ax)
    finally:
        plt.close(fig)


def test_removing_the_colour_bar_gives_its_room_back_to_the_axes(complex_spectrum, hetero_parameters):
    """Deleting a colour bar in MATLAB restores the axes it shrank: no space stays stolen by a bar that has gone."""
    lobes = np.real(complex_spectrum)
    fig, ax = plt.subplots()
    try:
        room_before_any_bar = ax.get_position(original=True).bounds
        enabled = {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}}
        plot_2d(enabled, lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        assert ax.get_position(original=True).height < room_before_any_bar[3]

        disabled = {'sys': {'output': 'hush', 'disable': ['colorbar']}, 'inter': {'magnet': 14.1}}
        plot_2d(disabled, lobes, hetero_parameters, *ZERO_ARGS, ax=ax)
        assert ax.get_position(original=True).bounds == pytest.approx(room_before_any_bar, abs=1e-12)
    finally:
        plt.close(fig)


@pytest.mark.parametrize('calls', [1, 2, 3])
def test_both_axes_are_reversed_however_often_the_same_axes_is_drawn_on(spin_system, spectrum, parameters, calls):
    """The .m sets the axis direction, so a reused axes stays reversed rather than flipping back."""
    fig, ax = plt.subplots()
    try:
        for _ in range(calls):
            plot_2d(spin_system, spectrum, parameters, 20, [0.01, 0.2, 0.5, 1.0], 2, 256, 6, 'both', ax=ax)
        assert ax.xaxis_inverted()
        assert ax.yaxis_inverted()
    finally:
        plt.close(fig)


@pytest.mark.parametrize('calls', [1, 2, 3])
def test_a_spectrum_with_no_contours_drawn_again_on_one_axes_stays_reversed(spin_system, spectrum, parameters, calls):
    """With no contour to colour the drawing returns before the axes is cleared, so a toggle would flip back."""
    fig, ax = plt.subplots()
    try:
        for _ in range(calls):
            plot_2d(
                spin_system,
                np.abs(spectrum) + 1e-3,
                parameters,
                20,
                [0.01, 0.2, 0.5, 1.0],
                2,
                256,
                6,
                'negative',
                ax=ax,
            )
        assert ax.xaxis_inverted()
        assert ax.yaxis_inverted()
    finally:
        plt.close(fig)


def test_an_axes_the_caller_reversed_stays_reversed_when_nothing_clears_it(spin_system, spectrum, parameters):
    """XDir='reverse' on a reversed axes changes nothing, so the largest frequency stays on the left."""
    fig, ax = plt.subplots()
    try:
        ax.invert_xaxis()
        ax.invert_yaxis()
        axis_f1, axis_f2, _ = plot_2d(
            spin_system, np.abs(spectrum) + 1e-3, parameters, 20, [0.01, 0.2, 0.5, 1.0], 2, 256, 6, 'negative', ax=ax
        )
        assert ax.get_xlim() == (np.max(axis_f2), np.min(axis_f2))
        assert ax.get_ylim() == (np.max(axis_f1), np.min(axis_f1))
    finally:
        plt.close(fig)


def test_a_coloured_drawing_on_new_axes_has_the_largest_frequency_on_the_left(spin_system, spectrum, parameters):
    """A first call on a new axes, whose limits the reversal must not move."""
    fig, ax = plt.subplots()
    try:
        axis_f1, axis_f2, _ = plot_2d(
            spin_system, spectrum, parameters, 20, [0.01, 0.2, 0.5, 1.0], 2, 256, 6, 'both', ax=ax
        )
        assert ax.get_xlim() == (np.max(axis_f2), np.min(axis_f2))
        assert ax.get_ylim() == (np.max(axis_f1), np.min(axis_f1))
    finally:
        plt.close(fig)


# --- the colour bar's kind, length and place --------------------------------------

# MATLAB's southoutside bar, read off its saved figures at 150 dpi in a single axes and in a 2 x 2 grid:
# its top edge 18 px below the lowest ink of the x label, and 33 px between its edges
BAR_SPACING = 18 / 150
BAR_THICKNESS = 33 / 150


def _labels_depth(ax):
    """How far, in inches, the x axis' tick labels and label reach below the drawn plot box."""
    renderer = ax.get_figure().canvas.get_renderer()
    return (ax.bbox.y0 - ax.xaxis.get_tightbbox(renderer).y0) / ax.get_figure().dpi


def _bar_place(ax):
    """The drawn bar's distance below the x label and its thickness, in inches, and its ends against the box's."""
    fig = ax.get_figure()
    renderer = fig.canvas.get_renderer()
    labels_bottom = ax.xaxis.get_tightbbox(renderer).y0 / fig.dpi
    strip = ax._spintropy_colorbar.ax.get_position()
    box = ax.get_position()
    spacing = labels_bottom - strip.y1 * fig.get_figheight()
    thickness = strip.height * fig.get_figheight()
    return spacing, thickness, (strip.x0, strip.x1), (box.x0, box.x1)


def _assert_the_bar_is_the_colour_map(bar, contour_set):
    """A strip of the whole colour map over the contours' colour limits, ticked evenly, with no line per level."""
    assert not isinstance(bar.mappable, ContourSet), 'the bar was built from the contour set, which draws its levels'
    assert contour_set.colorbar is bar, 'the contour set does not name the bar that shows its colour map'
    assert bar.solids is not None, 'the bar holds no colour strip'
    assert bar.lines == [], 'the bar draws a line at each contour level'
    assert bar.mappable.get_clim() == pytest.approx((contour_set.levels.min(), contour_set.levels.max()), rel=1e-15)
    assert np.array_equal(bar.cmap.colors, contour_set.cmap.colors)
    low, high = bar.mappable.get_clim()
    ticks = [tick for tick in bar.get_ticks() if low <= tick <= high]
    assert len(ticks) >= 3
    assert np.diff(ticks) == pytest.approx(np.full(len(ticks) - 1, ticks[1] - ticks[0]), rel=1e-9)


@pytest.mark.parametrize('signs', ['positive', 'both'])
def test_the_colour_bar_is_the_colour_map_over_the_contour_levels(spin_system, spectrum, parameters, signs):
    """colorbar(gca,'southoutside') shows the colour map over CLim, not matplotlib's line-per-level contour bar."""
    fig, ax = plt.subplots()
    try:
        plot_2d(spin_system, spectrum, parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, signs, ax=ax)
        bar = ax._spintropy_colorbar
        _assert_the_bar_is_the_colour_map(bar, _contour_sets(ax)[0])
        assert bar.orientation == 'horizontal'
        assert bar.ax.get_position().y1 < ax.get_position().y0, 'the bar must sit below the axes'
    finally:
        plt.close(fig)


def test_a_reused_colour_bar_follows_the_new_levels_and_stays_the_colour_map(spin_system, spectrum, parameters):
    """A second spectrum on the same axes, ten times the first: the one bar takes the new limits and colour map."""
    fig, ax = plt.subplots()
    try:
        plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=ax)
        bar = ax._spintropy_colorbar
        plot_2d(spin_system, 10 * np.abs(spectrum), parameters, *ZERO_ARGS, ax=ax)

        assert ax._spintropy_colorbar is bar
        _assert_the_bar_is_the_colour_map(bar, _contour_sets(ax)[0])
    finally:
        plt.close(fig)


def test_a_bar_redrawn_twice_is_still_removed_by_an_all_zero_spectrum(spin_system, spectrum, parameters):
    """Two coloured drawings, then an all-zero one, on one axes: the bar goes and its room comes back."""
    fig, ax = plt.subplots()
    try:
        room_before_any_bar = ax.get_position(original=True).bounds
        plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=ax)
        plot_2d(spin_system, 2 * spectrum, parameters, *ZERO_ARGS, ax=ax)
        plot_2d(spin_system, np.zeros_like(spectrum), parameters, *ZERO_ARGS, ax=ax)

        assert len(fig.axes) == 1
        assert ax.get_position(original=True).bounds == pytest.approx(room_before_any_bar, abs=1e-12)
    finally:
        plt.close(fig)


@pytest.mark.parametrize('caller_clears', [False, True])
@pytest.mark.parametrize('layout', [None, 'kfigure'])
def test_a_hand_placed_axes_keeps_the_room_its_bar_took(spin_system, spectrum, parameters, layout, caller_clears):
    """matplotlib gives a bar's room back only to an axes on a grid; one placed by add_axes keeps the bar's slot."""
    fig = kfigure() if layout == 'kfigure' else plt.figure()
    try:
        ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
        plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=ax)
        fig.canvas.draw()

        # The axes keeps its height less the room of the labels under it, the spacing and the bar
        with_bar = ax.get_position(original=True).height
        room = (_labels_depth(ax) + BAR_SPACING + BAR_THICKNESS) / fig.get_figheight()
        assert with_bar == pytest.approx(0.8 - room, rel=1e-12)

        # An all-zero spectrum removes the bar, and the height stays where the bar left it
        if caller_clears:
            ax.cla()
        plot_2d(spin_system, np.zeros_like(spectrum), parameters, *ZERO_ARGS, ax=ax)
        fig.canvas.draw()
        assert len(fig.axes) == 1
        assert ax.get_position(original=True).height == pytest.approx(with_bar, rel=1e-12)
    finally:
        plt.close(fig)


@pytest.mark.parametrize('layout', [None, 'tight', 'constrained', 'kfigure'])
@pytest.mark.parametrize('figure_size', [(6.4, 4.8), (4.0, 8.0), (8.0, 8.0)])
def test_the_colour_bar_is_as_long_as_the_square_plot_box_is_wide(
    spin_system, spectrum, parameters, layout, figure_size
):
    """axis square, then a southoutside bar that spans the plot box, in a wide, a tall and a square figure."""
    if layout == 'kfigure':
        fig = kfigure(figsize=figure_size)
    else:
        fig = plt.figure(figsize=figure_size, layout=layout)
    try:
        ax = fig.add_subplot()
        plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=ax)
        fig.canvas.draw()
        box = ax.get_position()
        strip = ax._spintropy_colorbar.ax.get_position()

        assert box.width * figure_size[0] == pytest.approx(box.height * figure_size[1], rel=1e-9), 'the box is square'
        assert (strip.x0, strip.x1) == pytest.approx((box.x0, box.x1), abs=1e-9)
        assert strip.y1 < box.y0
    finally:
        plt.close(fig)


@pytest.mark.parametrize('layout', [None, 'tight', 'kfigure'])
@pytest.mark.parametrize('figure_size', [(6.4, 4.8), (4.0, 8.0), (9.6, 9.6)])
def test_the_bar_sits_below_the_x_label_at_matlabs_spacing_and_thickness(
    spin_system, spectrum, parameters, layout, figure_size
):
    """colorbar(gca,'southoutside') puts the bar just under the x label, as thick as MATLAB draws it, at any size."""
    if layout == 'kfigure':
        fig = kfigure(figsize=figure_size)
    else:
        fig = plt.figure(figsize=figure_size, layout=layout)
    try:
        ax = fig.add_subplot()
        plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=ax)
        fig.canvas.draw()
        spacing, thickness, strip_ends, box_ends = _bar_place(ax)

        assert spacing == pytest.approx(BAR_SPACING, rel=1e-9)
        assert thickness == pytest.approx(BAR_THICKNESS, rel=1e-9)
        assert strip_ends == pytest.approx(box_ends, abs=1e-9)
    finally:
        plt.close(fig)


def test_under_constrained_layout_the_bar_is_below_the_x_label(spin_system, spectrum, parameters):
    """Constrained layout places the bar itself, at fractions of the box taken before it runs: near MATLAB's sizes."""
    fig = plt.figure(layout='constrained')
    try:
        ax = fig.add_subplot()
        plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=ax)
        fig.canvas.draw()
        spacing, thickness, _, _ = _bar_place(ax)

        assert spacing == pytest.approx(BAR_SPACING, rel=0.25)
        assert thickness == pytest.approx(BAR_THICKNESS, rel=0.25)
    finally:
        plt.close(fig)


@pytest.mark.parametrize('layout', [None, 'kfigure'])
def test_a_figure_enlarged_after_plotting_keeps_the_bar_under_the_label(spin_system, spectrum, parameters, layout):
    """plot_3d's 2 x 2 grid, doubled after its panels are drawn: each bar keeps its spacing and its thickness."""
    fig = kfigure() if layout == 'kfigure' else plt.figure()
    try:
        panels = []
        for position in (2, 3, 4):
            panel = fig.add_subplot(2, 2, position)
            plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=panel)
            panels.append(panel)
        fig.canvas.draw()
        box_heights = [panel.get_position().height for panel in panels]

        fig.set_size_inches(2 * fig.get_figwidth(), 2 * fig.get_figheight())
        fig.canvas.draw()

        for panel, box_height in zip(panels, box_heights):
            spacing, thickness, strip_ends, box_ends = _bar_place(panel)
            assert spacing == pytest.approx(BAR_SPACING, rel=1e-9)
            assert thickness == pytest.approx(BAR_THICKNESS, rel=1e-9)
            assert strip_ends == pytest.approx(box_ends, abs=1e-9)

            # With no layout engine the box keeps its share of the figure, as an axes in normalised units does
            if layout is None:
                assert panel.get_position().height == pytest.approx(box_height, rel=1e-12)
    finally:
        plt.close(fig)


def test_a_bar_in_a_small_panel_does_not_touch_its_x_label(spin_system, spectrum, parameters):
    """A 2 x 2 grid in a default figure, as plot_3d draws it before enlarging the figure."""
    fig = kfigure()
    try:
        panel = fig.add_subplot(2, 2, 4)
        plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=panel)
        fig.canvas.draw()
        spacing, _, _, _ = _bar_place(panel)

        assert spacing == pytest.approx(BAR_SPACING, rel=1e-9)
    finally:
        plt.close(fig)


def test_a_slot_too_small_for_the_bar_takes_matplotlibs_pad_and_aspect(spin_system, spectrum, parameters):
    """A 4 x 4 grid in a 3-inch figure, too small for the bar's room: matplotlib's pad and aspect, 19% of the slot."""
    fig = plt.figure(figsize=(3.0, 3.0))
    try:
        panel = fig.add_subplot(4, 4, 16)
        slot_height = panel.get_position(original=True).height
        plot_2d(spin_system, spectrum, parameters, *ZERO_ARGS, ax=panel)
        fig.canvas.draw()

        assert panel.get_position(original=True).height == pytest.approx(slot_height * (1 - 0.15 - 0.85 / 21))
        assert panel._spintropy_colorbar.ax.get_position().y1 < panel.get_position().y0
    finally:
        plt.close(fig)


def test_each_panel_of_a_complex_spectrum_has_a_bar_as_wide_as_its_box(
    spin_system, complex_spectrum, hetero_parameters
):
    """subplot(1,2,1) and subplot(1,2,2), each with its own colour-map bar under its own square box."""
    try:
        plot_2d(spin_system, complex_spectrum, hetero_parameters, *ZERO_ARGS)
        fig = plt.gcf()
        fig.canvas.draw()
        panels = [ax for ax in fig.axes if ax.get_title()]
        assert len(panels) == 2
        for panel in panels:
            _assert_the_bar_is_the_colour_map(panel._spintropy_colorbar, _contour_sets(panel)[0])
            box = panel.get_position()
            strip = panel._spintropy_colorbar.ax.get_position()
            assert (strip.x0, strip.x1) == pytest.approx((box.x0, box.x1), abs=1e-9)
    finally:
        plt.close('all')


# --- the figure a complex spectrum is drawn in ---------------------------------


def test_a_complex_spectrum_is_drawn_in_the_current_figure(spin_system, complex_spectrum, hetero_parameters):
    """subplot(1,2,1) divides the current figure; it does not open a second one."""
    try:
        fig = plt.figure()
        plot_2d(spin_system, complex_spectrum, hetero_parameters, *ZERO_ARGS)

        assert plt.get_fignums() == [fig.number], 'the panels went to a new figure'
        titles = sorted(ax.get_title() for ax in fig.axes if ax.get_title())
        assert titles == ['Imaginary part of the complex spectrum.', 'Real part of the complex spectrum.']
        real_panel = next(ax for ax in fig.axes if ax.get_title().startswith('Real'))
        imag_panel = next(ax for ax in fig.axes if ax.get_title().startswith('Imaginary'))
        assert real_panel.get_subplotspec().get_topmost_subplotspec().get_geometry() == (1, 2, 0, 0)
        assert imag_panel.get_subplotspec().get_topmost_subplotspec().get_geometry() == (1, 2, 1, 1)
    finally:
        plt.close('all')


# --- the width of the contour lines ---------------------------------------------

# matplotlib's own default widths: a line's 1.5 pt, which a contour line takes while its own setting is None
MATPLOTLIB_WIDTHS = {'lines.linewidth': 1.5, 'contour.linewidth': None}

# The width MATLAB R2025b gives a contour line when none is named, in points
LINE_WIDTH = 0.5


def _widths_of_every_level(ax):
    """The width each level of the axes' one contour set is drawn at, after checking that it has levels."""
    (contour_set,) = _contour_sets(ax)
    widths = np.asarray(contour_set.get_linewidths())
    assert len(contour_set.levels) > 0
    assert widths.shape == (len(contour_set.levels),)
    return widths


@pytest.mark.parametrize('signs', ['positive', 'negative', 'both'])
def test_every_contour_level_is_half_a_point_wide(spin_system, spectrum, parameters, signs):
    """Whichever signs are contoured, each level is drawn 0.5 pt wide, not at matplotlib's 1.5 pt."""
    fig, ax = plt.subplots()
    try:
        with matplotlib.rc_context(MATPLOTLIB_WIDTHS):
            plot_2d(spin_system, spectrum, parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, signs, ax=ax)

        np.testing.assert_array_equal(_widths_of_every_level(ax), LINE_WIDTH)
    finally:
        plt.close(fig)


def test_both_panels_of_a_complex_spectrum_are_contoured_half_a_point_wide(
    spin_system, complex_spectrum, hetero_parameters
):
    """The two recursive calls of the complex branch each draw their levels 0.5 pt wide."""
    try:
        fig = plt.figure()
        with matplotlib.rc_context(MATPLOTLIB_WIDTHS):
            plot_2d(spin_system, complex_spectrum, hetero_parameters, *ZERO_ARGS)

        panels = [ax for ax in fig.axes if ax.get_title()]
        assert len(panels) == 2
        for panel in panels:
            np.testing.assert_array_equal(_widths_of_every_level(panel), LINE_WIDTH)
    finally:
        plt.close('all')


# --- the labels of the axes -----------------------------------------------------


def _label_sizes(ax):
    """Both labels' text and size, and the sizes of the x and the y tick labels, as the axes hold them."""
    return (
        (ax.get_xlabel(), ax.xaxis.label.get_fontsize()),
        (ax.get_ylabel(), ax.yaxis.label.get_fontsize()),
        sorted({label.get_fontsize() for label in ax.get_xticklabels()}),
        sorted({label.get_fontsize() for label in ax.get_yticklabels()}),
    )


def _labelled_by_the_helpers(x_text, y_text):
    """The label sizes of axes that kxlabel and kylabel labelled, in a figure of their own, closed again."""
    fig = plt.figure()
    try:
        ax = fig.add_subplot()
        kxlabel(x_text, ax=ax)
        kylabel(y_text, ax=ax)
        return _label_sizes(ax)
    finally:
        plt.close(fig)


@pytest.mark.parametrize('contoured', [True, False], ids=['contoured', 'all-zero'])
def test_the_axes_are_labelled_as_kxlabel_and_kylabel_label_them(
    spin_system, complex_spectrum, hetero_parameters, contoured
):
    """kxlabel(axis_f2_label); kylabel(axis_f1_label): the .m's text, and kxlabel's and kylabel's sizes."""
    spectrum = np.real(complex_spectrum) if contoured else np.zeros((12, 16))
    fig, ax = plt.subplots()
    try:
        plot_2d(spin_system, spectrum, hetero_parameters, *ZERO_ARGS, ax=ax)

        assert (ax.get_xlabel(), ax.get_ylabel()) == ('F2: 13C linear frequency / Hz', 'F1: 1H linear frequency / Hz')
        assert bool(_contour_sets(ax)) == contoured
        assert _label_sizes(ax) == _labelled_by_the_helpers(ax.get_xlabel(), ax.get_ylabel())
    finally:
        plt.close(fig)


# --- the grid -------------------------------------------------------------------


# The colour kgrid.m gives the grid lines, [0.85 0.85 0.85]
KGRID_COLOUR = (0.85, 0.85, 0.85)


def _grid(ax):
    """The colours of the visible grid lines of both axes, whether they are under the data, and whether the box is."""
    gridlines = [line for line in ax.xaxis.get_gridlines() + ax.yaxis.get_gridlines() if line.get_visible()]
    return (
        {to_rgb(line.get_color()) for line in gridlines},
        ax.get_axisbelow(),
        all(spine.get_visible() for spine in ax.spines.values()),
    )


@pytest.mark.parametrize('contoured', [True, False], ids=['contoured', 'all-zero'])
def test_the_grid_is_the_one_kgrid_draws(spin_system, complex_spectrum, hetero_parameters, contoured):
    """box on; kgrid; axis square: kgrid's light grey grid lines under the data, and the box, on the path that
    contours, where the colour map's re-plot draws the grid again, and on the all-zero path."""
    spectrum = np.real(complex_spectrum) if contoured else np.zeros((12, 16))
    fig, ax = plt.subplots()
    try:
        plot_2d(spin_system, spectrum, hetero_parameters, *ZERO_ARGS, ax=ax)

        assert bool(_contour_sets(ax)) == contoured
        assert _grid(ax) == ({KGRID_COLOUR}, True, True)
    finally:
        plt.close(fig)
