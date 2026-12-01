"""Tests for examples/optimal_control/pulse_analysis.py.

pulse_analysis.m calls ``spectrogram(y,100,80,100,fs,'yaxis','MinThreshold',-50)``
with no output arguments, so MATLAB draws the spectrogram itself, and the tests
compare the panel the example draws with the one MATLAB R2026a drew.

The reference numbers are MATLAB R2026a's own, read back from the image object
spectrogram drew: 51 x 96 cells; 3903 of them zeroed by the threshold; CData
identical (max difference 0) to ``10*log10(abs(P)+eps)``; CLim
``[-49.999999999903572 -8.8860823164428737]``; XData ``[0.05 1.95]``, YData
``[0 500]``; ``sum(P(:))`` 9.9987009262437887. The anchor cells below are
MATLAB's ``P`` at full double precision, at ``(frequency row, time column)``.

The figure as a whole follows the .m and the figure MATLAB saves for this
example: ``kfigure(); subplot(1,2,1)`` holds the gridded time trace,
``subplot(1,2,2)`` the spectrogram with a colour bar on its right labelled
``Power/frequency (dB/Hz)``, and ``scale_figure([1.75 0.75])`` scales the
default figure size.

Coverage: SCOPE31-PARTIAL -- the drawn figure: its size, both panels and the
spectrogram's colour bar. The captured (t, y) is covered by the corpus run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import QuadMesh

from spintropy.examples.optimal_control.pulse_analysis import pulse_analysis
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES

# MATLAB's plotted floor for a thresholded cell, 10*log10(0+eps)
EPS_FLOOR_DB = 10 * np.log10(np.finfo(float).eps)

# MATLAB R2026a: size(P), nnz(P==0), sum(P(:)) and clim() of the drawn panel
MATLAB_SHAPE = (51, 96)
MATLAB_ZEROED = 3903
MATLAB_TOTAL = 9.9987009262437887
MATLAB_CLIM = (-49.999999999903572, -8.8860823164428737)

# MATLAB R2026a P at (row, column): the global peak, the smallest cell that
# survives the threshold, a DC cell (the one detrending touches), a median
# cell, and two cells the threshold zeroes
MATLAB_ANCHORS = {
    (15, 33): 0.129238458218633,
    (42, 82): 1.0340578617584927e-05,
    (0, 63): 3.537668441090364e-05,
    (21, 53): 0.003371055018424011,
    (0, 0): 0.0,
    (25, 48): 0.0,
}


# The colour bar's label, as the figure MATLAB saves for this example reads
MATLAB_COLOURBAR_LABEL = 'Power/frequency (dB/Hz)'

# The factors pulse_analysis.m passes to scale_figure, [width height]
SCALE_FACTORS = (1.75, 0.75)


@pytest.fixture(scope='module')
def drawn_figure():
    """The one figure the example draws, drawn once so that limits and positions are final."""
    before = set(plt.get_fignums())
    pulse_analysis()
    new = sorted(set(plt.get_fignums()) - before)
    assert len(new) == 1, f'expected the example to draw one figure, found {len(new)}'
    fig = plt.figure(new[0])
    fig.canvas.draw()
    yield fig
    plt.close(fig)


@pytest.fixture(scope='module')
def panel(drawn_figure):
    """The right-hand axes of the figure the example draws, and its one mesh."""
    ax = drawn_figure.axes[1]
    meshes = [artist for artist in ax.collections if isinstance(artist, QuadMesh)]
    assert len(meshes) == 1, f'expected one spectrogram mesh on the right-hand axes, found {len(meshes)}'
    return ax, meshes[0]


def _drawn_db(mesh):
    """The value field the mesh colours, in dB, frequency down the rows."""
    return np.asarray(np.ma.getdata(mesh.get_array()), dtype=float)


def test_the_panel_has_matlabs_cell_count(panel):
    """51 frequencies (0:10:500 Hz) by 96 segments, as MATLAB's P."""
    _, mesh = panel
    assert _drawn_db(mesh).shape == MATLAB_SHAPE


def test_the_threshold_zeroes_the_cells_matlab_zeroes(panel):
    """-50 dB MinThreshold: 3903 cells sit at 10*log10(eps), none between it and -50 dB."""
    _, mesh = panel
    drawn = _drawn_db(mesh)
    at_floor = np.isclose(drawn, EPS_FLOOR_DB, rtol=0, atol=1e-9)
    assert np.count_nonzero(at_floor) == MATLAB_ZEROED
    assert np.all(drawn[~at_floor] >= -50.0)


@pytest.mark.parametrize('cell', sorted(MATLAB_ANCHORS))
def test_the_drawn_cell_is_matlabs(panel, cell):
    """10*log10(abs(P)+eps) at MATLAB's anchor cells, to 1e-8 dB (measured agreement 7e-11 dB)."""
    _, mesh = panel
    expected = 10 * np.log10(MATLAB_ANCHORS[cell] + np.finfo(float).eps)
    np.testing.assert_allclose(_drawn_db(mesh)[cell], expected, rtol=0, atol=1e-8)


def test_the_total_power_is_matlabs(panel):
    """sum(P(:)) over the whole panel, recovered from the drawn dB values."""
    _, mesh = panel
    power = 10 ** (_drawn_db(mesh) / 10) - np.finfo(float).eps
    np.testing.assert_allclose(power.sum(), MATLAB_TOTAL, rtol=1e-9, atol=0)


def test_the_colour_limits_are_matlabs(panel):
    """The colour limits MATLAB R2026a drew on this panel: 10*log10(threshold+eps) and the largest drawn value."""
    _, mesh = panel
    np.testing.assert_allclose(mesh.get_clim(), MATLAB_CLIM, rtol=0, atol=1e-9)


def test_each_cell_is_centred_on_its_sample(panel):
    """The image MATLAB R2026a drew has flat cells centred on t=0.05:0.02:1.95 s and f=0:10:500 Hz."""
    _, mesh = panel
    edges = mesh.get_coordinates()
    t_edges = edges[0, :, 0]
    f_edges = edges[:, 0, 1]
    np.testing.assert_allclose(0.5 * (t_edges[:-1] + t_edges[1:]), 0.05 + 0.02 * np.arange(96), rtol=0, atol=1e-12)
    np.testing.assert_allclose(0.5 * (f_edges[:-1] + f_edges[1:]), 10.0 * np.arange(51), rtol=0, atol=1e-9)


def test_the_figure_is_scaled_as_the_m_scales_it(drawn_figure):
    """scale_figure([1.75 0.75]) makes the figure 1.75 times the default width and 0.75 times its height."""
    default_width, default_height = _MATLAB_FIGURE_INCHES
    expected = (SCALE_FACTORS[0] * default_width, SCALE_FACTORS[1] * default_height)
    np.testing.assert_allclose(drawn_figure.get_size_inches(), expected, rtol=1e-12, atol=0)


def test_the_two_panels_sit_side_by_side_with_one_colour_bar(drawn_figure, panel):
    """subplot(1,2,1) on the left, subplot(1,2,2) on the right at the same height, and a third axes: the bar."""
    ax, mesh = panel
    trace_axes = drawn_figure.axes[0]
    assert len(drawn_figure.axes) == 3, f'expected two panels and a colour bar, found {len(drawn_figure.axes)} axes'
    assert mesh.colorbar is not None, 'the spectrogram panel carries no colour bar'
    assert drawn_figure.axes[2] is mesh.colorbar.ax
    trace_box = trace_axes.get_position()
    spectrogram_box = ax.get_position()
    assert trace_box.x1 < spectrogram_box.x0
    np.testing.assert_allclose((trace_box.y0, trace_box.y1), (spectrogram_box.y0, spectrogram_box.y1), atol=1e-9)


def test_the_time_trace_is_one_line_on_gridded_axes(drawn_figure):
    """plot(t,y); kgrid; kxlabel('time, seconds'); kylabel('amplitude, a.u.')."""
    trace_axes = drawn_figure.axes[0]
    lines = trace_axes.get_lines()
    assert len(lines) == 1
    assert len(lines[0].get_xdata()) == 2000
    assert trace_axes.get_xlabel() == 'time, seconds'
    assert trace_axes.get_ylabel() == 'amplitude, a.u.'
    assert all(gridline.get_visible() for gridline in trace_axes.xaxis.get_gridlines())
    assert all(gridline.get_visible() for gridline in trace_axes.yaxis.get_gridlines())


def test_the_spectrogram_carries_matlabs_colour_bar(panel):
    """A vertical bar right of the panel, over the panel's colour limits, labelled as MATLAB's figure labels it."""
    ax, mesh = panel
    colour_bar = mesh.colorbar
    assert colour_bar is not None, 'the spectrogram panel carries no colour bar'
    assert colour_bar.orientation == 'vertical'
    assert colour_bar.ax.get_ylabel() == MATLAB_COLOURBAR_LABEL
    assert colour_bar.ax.get_position().x0 > ax.get_position().x1
    np.testing.assert_allclose(colour_bar.ax.get_ylim(), MATLAB_CLIM, rtol=0, atol=1e-9)


def test_the_spectrogram_panel_is_labelled_and_tight_on_its_cells(panel):
    """Time across and frequency up, limits on the outer cell edges (0.04 to 1.96 s, -5 to 505 Hz), no grid."""
    ax, _ = panel
    assert ax.get_xlabel() == 'time, seconds'
    assert ax.get_ylabel() == 'frequency, Hz'
    np.testing.assert_allclose(ax.get_xlim(), (0.04, 1.96), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ax.get_ylim(), (-5.0, 505.0), rtol=0, atol=1e-9)
    assert not any(gridline.get_visible() for gridline in ax.xaxis.get_gridlines())
    assert not any(gridline.get_visible() for gridline in ax.yaxis.get_gridlines())
