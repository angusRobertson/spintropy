"""Tests for kernel/plotting/plot_uf.py: the conventional-dimension axis and the panel drawn.

plot_uf.m builds the conventional F2 axis as the closed-form fftshift axis

    axis_f2=sweep_conv*(-floor(nloops/2):(ceil(nloops/2)-1))/nloops+offset(2)

which has exactly nloops points for every nloops. A colon over the resolution,

    axis_f2=(-sweep_conv/2:res_conv:sweep_conv/2-1)+parameters.offset(2)

has floor(nloops - 1/res_conv) + 1 points, so it falls short whenever res_conv < 1 Hz.

The expected axis end points below were printed by MATLAB R2026a evaluating the
.m expression; plot_uf returns nothing, so the axis is read back off the
figure, where contour autoscales tight and plot_uf then reverses the x axis.

After the contour the .m runs 'box on; kgrid', labels the axes with kxlabel
and kylabel and reverses both directions. It sets no aspect ratio, so the
spectrum panel fills its subplot cell.

The contour names no LineWidth, so MATLAB R2025b draws every level 0.5 pt
wide, and so does plot_uf. The width test draws under matplotlib's own
default, which gives a contour line the width of any line, 1.5 pt, and which
the contours must not take.

Coverage: SCOPE31-PARTIAL -- the conventional axis, the panel's drawing and
the width of the contour lines. The ultrafast axis, 'ppm' units and _grumble
are not covered here.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes._base import _AxesBase
from matplotlib.colors import to_rgba
from matplotlib.contour import ContourSet

from spintropy import plot_uf, spin

OFFSET_F2 = 30.0


def _parameters(deltat, npoints, nloops):
    return {
        'spins': ['1H', '13C'],
        'dims': 0.002,
        'deltat': deltat,
        'npoints': npoints,
        'nloops': nloops,
        'Ga': 0.1,
        'Te': 1e-3,
        'axis_units': 'Hz',
        'offset': [0.0, OFFSET_F2],
        'offset_uf_cov': 0.0,
    }


def _spectrum(parameters):
    # Rows as plot_uf's own safety check demands them, one column per loop
    Ta = parameters['deltat'] * parameters['npoints']
    _, gamma, _ = spin(parameters['spins'][0])
    rows = round(parameters['dims'] * gamma * parameters['Ga'] * Ta / (2 * np.pi))
    r, c = np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, parameters['nloops']), indexing='ij')
    return np.sin(np.pi * r) * np.cos(2 * np.pi * c) + 0.3 * r


def _plotted_f2_limits(parameters):
    plt.close('all')
    plot_uf({'inter': {'magnet': 14.1}}, _spectrum(parameters), parameters)
    return plt.gcf().axes[0].get_xlim()


# nloops, deltat, npoints, MATLAB first and last axis_f2 point (offset 30 Hz)
# fmt: off
MATLAB_AXES = {
    'commit_probe_res_0p5':  (100, 1e-4, 100, 5.0,                54.5),
    'odd_res_below_1':       (51,  1e-4, 100, 5.4901960784313708, 54.509803921568633),
    'odd_loop_count':        (5,   1e-4, 10,  -170.0,             230.0),
    'two_loops':             (2,   1e-4, 10,  -220.0,             30.0),
}
# fmt: on


@pytest.mark.parametrize('case', sorted(MATLAB_AXES))
def test_conventional_axis_is_the_closed_form_fftshift_axis(case):
    """The plotted F2 range is MATLAB's axis_f2, reversed; the offset is offset[1]."""
    nloops, deltat, npoints, ml_first, ml_last = MATLAB_AXES[case]
    try:
        xlim = _plotted_f2_limits(_parameters(deltat, npoints, nloops))
        assert xlim == pytest.approx((ml_last, ml_first), rel=1e-15, abs=1e-12)
    finally:
        plt.close('all')


def test_sub_hz_resolution_no_longer_drops_a_point():
    """Ta = 0.01 s and 100 loops, a 0.5 Hz resolution: 100 axis points for 100 columns, no mismatch."""
    parameters = _parameters(1e-4, 100, 100)
    spectrum = _spectrum(parameters)
    assert spectrum.shape[1] == 100
    try:
        plot_uf({'inter': {'magnet': 14.1}}, spectrum, parameters)
        assert len(plt.gcf().axes[0].collections) >= 1
    finally:
        plt.close('all')


def test_axis_values_are_the_closed_form():
    """Even and odd loop counts at the ufmq acquisition time, including 2, which ft_axis would refuse."""
    for nloops in (2, 3, 8, 50, 51, 100):
        parameters = _parameters(7.2e-6, 100, nloops)
        sweep_conv = 1.0 / (2.0 * parameters['deltat'] * parameters['npoints'])
        k = np.arange(-(nloops // 2), nloops - nloops // 2)
        expected = sweep_conv * k / nloops + OFFSET_F2
        try:
            xlim = _plotted_f2_limits(parameters)
            assert xlim == pytest.approx((expected[-1], expected[0]), rel=1e-15, abs=1e-12)
        finally:
            plt.close('all')


def test_the_spectrum_is_drawn_into_the_callers_current_axes():
    """contour acts on gca: the caller's right-hand subplot gets the contours and no second figure appears."""
    parameters = _parameters(1e-4, 100, 100)
    plt.close('all')
    try:
        figure = plt.figure()
        plt.subplot(1, 2, 1)
        right = plt.subplot(1, 2, 2)
        plot_uf({'inter': {'magnet': 14.1}}, _spectrum(parameters), parameters)
        assert plt.get_fignums() == [figure.number]
        assert len(right.collections) >= 1
        assert right.get_xlabel() == '1Q / ppm'
    finally:
        plt.close('all')


def test_the_axes_end_reversed_even_if_the_caller_had_reversed_them():
    """set(gca,'XDir','reverse') is idempotent, so an already reversed axes stays reversed."""
    parameters = _parameters(1e-4, 100, 100)
    plt.close('all')
    try:
        axes = plt.figure().add_subplot(1, 1, 1)
        axes.invert_xaxis()
        axes.invert_yaxis()
        plot_uf({'inter': {'magnet': 14.1}}, _spectrum(parameters), parameters)
        assert axes.xaxis.get_inverted()
        assert axes.yaxis.get_inverted()
    finally:
        plt.close('all')


def test_the_left_panel_is_left_alone_and_a_second_call_keeps_the_reversal():
    """A caller's other panel keeps what it holds, and calling twice reverses nothing back."""
    parameters = _parameters(1e-4, 100, 100)
    plt.close('all')
    try:
        figure = plt.figure()
        left = plt.subplot(1, 2, 1)
        left.plot([1, 2], [3, 4])
        limits = (left.get_xlim(), left.get_ylim())
        right = plt.subplot(1, 2, 2)
        plot_uf({'inter': {'magnet': 14.1}}, _spectrum(parameters), parameters)
        plot_uf({'inter': {'magnet': 14.1}}, _spectrum(parameters), parameters)
        assert figure.axes == [left, right]
        assert (left.get_xlim(), left.get_ylim()) == limits
        assert left.get_xlabel() == ''
        assert right.xaxis.get_inverted()
        assert right.yaxis.get_inverted()
    finally:
        plt.close('all')


def test_the_reversal_does_not_need_a_setter_that_matplotlib_gained_in_3_11(monkeypatch):
    """The package declares matplotlib>=3.7, and Axis.set_inverted is what every release of that range offers."""
    monkeypatch.delattr(_AxesBase, 'set_xinverted', raising=False)
    monkeypatch.delattr(_AxesBase, 'set_yinverted', raising=False)
    parameters = _parameters(1e-4, 100, 100)
    plt.close('all')
    try:
        axes = plt.figure().add_subplot(1, 1, 1)
        plot_uf({'inter': {'magnet': 14.1}}, _spectrum(parameters), parameters)
        assert axes.xaxis.get_inverted()
        assert axes.yaxis.get_inverted()
    finally:
        plt.close('all')


def _draw_beside_a_neighbour():
    """subplot(1,2,1) left empty, plot_uf into subplot(1,2,2), drawn once; returns the figure and both axes."""
    parameters = _parameters(1e-4, 100, 100)
    plt.close('all')
    figure = plt.figure()
    left = plt.subplot(1, 2, 1)
    right = plt.subplot(1, 2, 2)
    plot_uf({'inter': {'magnet': 14.1}}, _spectrum(parameters), parameters)
    figure.canvas.draw()
    return figure, left, right


def test_the_spectrum_panel_is_as_tall_as_the_panel_beside_it():
    """plot_uf.m has no 'axis square': the panel fills its subplot cell, as its neighbour does."""
    try:
        _, left, right = _draw_beside_a_neighbour()
        assert right.get_position().height == pytest.approx(left.get_position().height, rel=1e-12)
        assert right.get_position().y0 == pytest.approx(left.get_position().y0, rel=1e-12)
        assert right.get_box_aspect() is None
        assert right.get_aspect() == 'auto'
    finally:
        plt.close('all')


def test_the_panel_is_boxed_and_gridded_by_kgrid_below_the_contours():
    """'box on; kgrid': four spines, kgrid's grey major grid on both axes, drawn below the data."""
    try:
        _, _, right = _draw_beside_a_neighbour()
        assert all(spine.get_visible() for spine in right.spines.values())
        assert right.get_axisbelow() is True
        for axis in (right.xaxis, right.yaxis):
            gridlines = axis.get_gridlines()
            assert len(gridlines) > 0
            assert all(line.get_visible() for line in gridlines)
            assert all(to_rgba(line.get_color()) == (0.85, 0.85, 0.85, 1.0) for line in gridlines)
    finally:
        plt.close('all')


def test_the_labels_are_set_by_kxlabel_and_kylabel():
    """kxlabel and kylabel set the .m's label text and the house tick label size on their own axis."""
    try:
        _, left, right = _draw_beside_a_neighbour()
        assert (right.get_xlabel(), right.get_ylabel()) == ('1Q / ppm', 'MQ / ppm')
        assert all(label.get_fontsize() == 12 for label in right.get_xticklabels())
        assert all(label.get_fontsize() == 12 for label in right.get_yticklabels())
        assert (left.get_xlabel(), left.get_ylabel()) == ('', '')
    finally:
        plt.close('all')


# matplotlib's own default widths: a line's 1.5 pt, which a contour line takes while its own setting is None
MATPLOTLIB_WIDTHS = {'lines.linewidth': 1.5, 'contour.linewidth': None}

# The width MATLAB R2025b gives a contour line when none is named, in points
LINE_WIDTH = 0.5


def test_every_contour_level_is_half_a_point_wide():
    """contour(axis_f2,axis_f1,flipud(spectrum_uf)) names no width: each level is 0.5 pt, not matplotlib's 1.5 pt."""
    parameters = _parameters(1e-4, 100, 100)
    plt.close('all')
    try:
        axes = plt.figure().add_subplot(1, 1, 1)
        with matplotlib.rc_context(MATPLOTLIB_WIDTHS):
            plot_uf({'inter': {'magnet': 14.1}}, _spectrum(parameters), parameters)

        (contour_set,) = [artist for artist in axes.collections if isinstance(artist, ContourSet)]
        widths = np.asarray(contour_set.get_linewidths())
        assert len(contour_set.levels) > 0
        assert widths.shape == (len(contour_set.levels),)
        np.testing.assert_array_equal(widths, LINE_WIDTH)
    finally:
        plt.close('all')
