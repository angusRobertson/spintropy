"""Tests for examples/optimal_control/distortions/kernel_estimation/kernel_from_transm.py.

The example extracts the HiPER instrument's response-function kernel from a
measured transmission profile, saves it, and draws one figure of two stacked
panels: the transmission spectrum with its window function and its filtered,
decimated copy, and the kernel's in-phase and quadrature parts. It prints
nothing and returns nothing. These tests run it once, headless and in a
directory of their own, which receives the kernel file the example saves, with
its spinach_capture() call replaced by a recorder, and check what it records
and the figure it leaves open.

What each check fails on:

- **One capture, of the four declared outputs.** An example without the call
  records nothing, and one whose keys differ from the declared ones leaves the
  two languages captured under different names.
- **One figure, two panels stacked in a 2-by-1 grid, at the .m's size**:
  scale_figure([0.75 1.00]) on the default figure size.
- **Each panel's title, axis labels, line count and legend** are the .m's.
- **xlim tight**: each panel's horizontal limits are the range of the lines it
  holds, with no margin, including the two curves added to the first panel
  after the call.
- **ylim padded**: each panel's vertical limits are that range padded by 7% of
  it on each side, the margin MathWorks' ylim page gives for 'padded'.
  matplotlib's own default margin, 5%, fails this check.
- **The saved kernel is the captured one**: 32 complex taps on the 0.5 ns grid.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import loadmat

from spintropy.examples.optimal_control.distortions.kernel_estimation import kernel_from_transm as module
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES

# The outputs the example declares for the parity comparison
DECLARED_KEYS = {'freq_axis_ghz', 'amp', 't', 'h'}

# The file the example saves the kernel to, in its working directory
KERNEL_FILE = 'hiper_kernel_trans.mat'

# The vertical padding of ylim padded, as a fraction of the data range on each side
PADDING = 0.07

# The title, axis labels and legend entries of each panel, top to bottom
PANELS = [
    {
        'title': 'transmission spectrum',
        'xlabel': 'frequency, GHz',
        'ylabel': 'filter ampl.',
        'legend': ['spectrum raw', 'window function', 'spectrum filtered'],
    },
    {
        'title': 'filter kernel at 94.0 GHz offset',
        'xlabel': 'time, ns',
        'ylabel': 'filter ampl.',
        'legend': ['in-phase', 'quadrature'],
    },
]


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    """The captures of one run of the example, the figures it left open, and the directory it ran in."""
    import matplotlib.pyplot as plt

    workdir = tmp_path_factory.mktemp('kernel_from_transm')
    record = []

    def recorder(**outputs):
        record.append(dict(outputs))

    plt.close('all')
    try:
        with pytest.MonkeyPatch.context() as patcher:
            patcher.chdir(workdir)
            patcher.setattr(module, 'spinach_capture', recorder, raising=False)
            patcher.setattr(plt, 'show', lambda *args, **kwargs: None)
            module.kernel_from_transm()

        # Draw each figure as saving it would, so that limits and layout are final
        figures = [plt.figure(number) for number in plt.get_fignums()]
        for figure in figures:
            figure.canvas.draw()
        yield record, figures, workdir
    finally:
        plt.close('all')


@pytest.fixture(scope='module')
def panels(run):
    """The axes of the one figure, top to bottom."""
    _, figures, _ = run
    assert len(figures) == 1
    return figures[0].axes


def line_extent(ax, coordinate):
    """The smallest and largest x (coordinate 0) or y (coordinate 1) value of every line on the axes."""
    values = [np.asarray(line.get_data()[coordinate], dtype=float) for line in ax.get_lines()]
    stacked = np.concatenate(values)
    return float(np.min(stacked)), float(np.max(stacked))


def test_the_example_captures_once(run):
    """One call, at the end of the example."""
    captures, _, _ = run
    assert len(captures) == 1


def test_the_capture_holds_the_declared_outputs(run):
    """The four names the parity comparison joins the two languages by."""
    captures, _, _ = run
    assert set(captures[0]) == DECLARED_KEYS


def test_the_example_draws_one_figure_at_the_scaled_size(run):
    """scale_figure([0.75 1.00]) scales the default figure size."""
    _, figures, _ = run
    assert len(figures) == 1
    default_width, default_height = _MATLAB_FIGURE_INCHES
    np.testing.assert_allclose(figures[0].get_size_inches(), [0.75 * default_width, 1.00 * default_height])


def test_the_figure_holds_two_stacked_panels(panels):
    """subplot(2,1,1) and subplot(2,1,2)."""
    assert len(panels) == 2
    assert panels[0].get_subplotspec().get_geometry() == (2, 1, 0, 0)
    assert panels[1].get_subplotspec().get_geometry() == (2, 1, 1, 1)


@pytest.mark.parametrize('index', [0, 1])
def test_each_panel_carries_the_title_labels_and_legend_of_the_m(panels, index):
    """ktitle, kxlabel, kylabel and klegend, one curve per legend entry."""
    ax = panels[index]
    expected = PANELS[index]
    assert ax.get_title() == expected['title']
    assert ax.get_xlabel() == expected['xlabel']
    assert ax.get_ylabel() == expected['ylabel']
    assert len(ax.get_lines()) == len(expected['legend'])
    assert [text.get_text() for text in ax.get_legend().get_texts()] == expected['legend']


@pytest.mark.parametrize('index', [0, 1])
def test_the_horizontal_limits_fit_the_lines(panels, index):
    """xlim tight: the range of every line on the panel, with no margin."""
    ax = panels[index]
    low, high = line_extent(ax, 0)
    np.testing.assert_allclose(ax.get_xlim(), (low, high), rtol=0, atol=1e-12 * (high - low))


@pytest.mark.parametrize('index', [0, 1])
def test_the_vertical_limits_are_padded_by_seven_percent(panels, index):
    """ylim padded: the range of every line on the panel, widened by 7% of it on each side."""
    ax = panels[index]
    low, high = line_extent(ax, 1)
    margin = PADDING * (high - low)
    np.testing.assert_allclose(ax.get_ylim(), (low - margin, high + margin), rtol=0, atol=1e-12 * (high - low))


def test_the_saved_kernel_is_the_captured_one(run):
    """32 complex taps, saved as a column, on the 0.5 ns grid the second panel plots."""
    captures, _, workdir = run
    saved = loadmat(workdir / KERNEL_FILE)['h']
    assert saved.shape == (32, 1)
    np.testing.assert_array_equal(saved.ravel(), np.asarray(captures[0]['h']))
    np.testing.assert_array_equal(captures[0]['t'], np.arange(32) / 2)
