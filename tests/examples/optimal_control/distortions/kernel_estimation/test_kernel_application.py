"""Tests for examples/optimal_control/distortions/kernel_estimation/kernel_application.py.

The example convolves a shaped pulse with the HiPER antenna kernel and plots
the input pulse, the convolution and the pulse the instrument measured. It
prints nothing and returns nothing, so what it computes reaches the parity
comparison only through its spinach_capture() call. These tests run it once,
headless, with that call replaced by a recorder, and check what it records and
what its figure shows.

What each check fails on:

- **One capture, of the four declared outputs.** An example without the call
  records nothing, and one whose keys differ from the declared ones leaves the
  two languages captured under different names.
- **time_ns, real_part and imag_part are the measured pulse.** The .m loads the
  input pulse under these three names, then reloads them from the measured
  pulse and keeps its samples 174 to 934, so at the end of the function they
  hold 761 samples of the measured pulse on a time axis that starts at zero. A
  capture of the input pulse has 760.
- **y is the input pulse through the kernel**: the full convolution truncated
  to the input's length is the causal FIR filter of the kernel applied to the
  input, checked against scipy.signal.lfilter, a direct-form filter that shares
  no code with np.convolve.
- **Every output is a numeric array**, which is what the hook can archive.
- **One figure of three stacked panels, in the .m's order**, each with two
  lines, the real and the imaginary part. A port that opens a figure of its
  own, or adds or drops a line, fails.
- **xlim tight; ylim padded.** Each panel's horizontal limits are its data
  range, and its vertical limits are its data range widened by 7% of that range
  on each side, as MATLAB's own figure of this example shows them. A panel
  padded by matplotlib's default 5% fails.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import loadmat
from scipy.signal import lfilter

from spintropy.demodata import demodata_path
from spintropy.examples.optimal_control.distortions.kernel_estimation import kernel_application as module

# The outputs the example declares for the parity comparison
DECLARED_KEYS = {'time_ns', 'real_part', 'imag_part', 'y'}

# The samples of the measured pulse the .m keeps, 1-based and inclusive
FIRST_SAMPLE = 174
LAST_SAMPLE = 934

# The panel titles, top to bottom, as the .m sets them
PANEL_TITLES = ['input pulse', 'ideal $+$ filter function', 'measured pulse']

# The padding ylim padded adds on each side, as a fraction of the data range
Y_PADDING = 0.07


def data_file(name):
    """One of the example's shipped data files, read whole."""
    return loadmat(demodata_path('mat', 'kernel_estimation', name))


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def run():
    """One run of the example: every spinach_capture() call in order, and what each new figure's panels show."""
    import matplotlib.pyplot as plt

    record = []
    figures = []

    def recorder(**outputs):
        record.append(dict(outputs))

    # Note the figures already open, so that only the example's own are read
    figures_before = set(plt.get_fignums())
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'spinach_capture', recorder, raising=False)
        patcher.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.kernel_application()

            # Read each panel's geometry, title, lines and limits before the figures close
            for number in sorted(set(plt.get_fignums()) - figures_before):
                panels = []
                for axes in plt.figure(number).axes:
                    lines = axes.get_lines()
                    panels.append(
                        {
                            'geometry': axes.get_subplotspec().get_geometry(),
                            'title': axes.get_title(),
                            'line_count': len(lines),
                            'x_data': np.concatenate([np.asarray(line.get_xdata(), float) for line in lines]),
                            'y_data': np.concatenate([np.asarray(line.get_ydata(), float) for line in lines]),
                            'xlim': axes.get_xlim(),
                            'ylim': axes.get_ylim(),
                        }
                    )
                figures.append(panels)
        finally:
            plt.close('all')
    return {'captures': record, 'figures': figures}


@pytest.fixture(scope='module')
def captures(run):
    """Every spinach_capture() call of the run, in order."""
    return run['captures']


@pytest.fixture(scope='module')
def panels(run):
    """The panels of the run's first figure, in the order the figure holds them."""
    return run['figures'][0]


def test_the_example_captures_once(captures):
    """One call, at the end of the example."""
    assert len(captures) == 1


def test_the_capture_holds_the_declared_outputs(captures):
    """The four names the parity comparison joins the two languages by."""
    assert set(captures[0]) == DECLARED_KEYS


def test_every_output_is_a_numeric_array(captures):
    """No container the hook would refuse."""
    for name, value in captures[0].items():
        assert np.asarray(value).dtype.kind in 'biufc', name


def test_the_three_pulse_arrays_are_the_trimmed_measured_pulse(captures):
    """The names the .m reuses hold the measured pulse at the end, re-zeroed at its first kept sample."""
    measured = data_file('shaped_pulse_out.mat')
    kept = np.arange(FIRST_SAMPLE, LAST_SAMPLE + 1) - 1
    expected_time = np.take(measured['time_ns'].ravel(), kept)

    time_ns = np.asarray(captures[0]['time_ns'])
    assert time_ns.size == LAST_SAMPLE - FIRST_SAMPLE + 1 == 761
    assert time_ns[0] == 0.0
    np.testing.assert_array_equal(time_ns, expected_time - expected_time[0])
    np.testing.assert_array_equal(captures[0]['real_part'], np.take(measured['real_part'].ravel(), kept))
    np.testing.assert_array_equal(captures[0]['imag_part'], np.take(measured['imag_part'].ravel(), kept))


def test_y_is_the_input_pulse_through_the_kernel(captures):
    """conv(x,h) truncated to numel(x) is the kernel's causal FIR filter applied to x."""
    pulse = data_file('shaped_pulse_inp.mat')
    kernel = data_file('hiper_kernel_antenna.mat')['h'].ravel()
    input_pulse = pulse['real_part'].ravel() + 1j * pulse['imag_part'].ravel()
    expected = lfilter(kernel, [1.0], input_pulse)

    y = np.asarray(captures[0]['y'])
    assert y.shape == input_pulse.shape == (760,)
    assert np.iscomplexobj(y)
    np.testing.assert_allclose(y, expected, rtol=0, atol=1e-12 * np.max(np.abs(expected)))


def test_y_is_the_product_of_spectra_of_a_long_enough_transform(captures):
    """conv(x,h) is ifft(fft(x,N).*fft(h,N)) for N >= numel(x)+numel(h)-1, truncated to numel(x)."""
    pulse = data_file('shaped_pulse_inp.mat')
    kernel = data_file('hiper_kernel_antenna.mat')['h'].ravel()
    input_pulse = pulse['real_part'].ravel() + 1j * pulse['imag_part'].ravel()
    transform_length = 1024
    assert transform_length >= input_pulse.size + kernel.size - 1
    spectrum = np.fft.fft(input_pulse, transform_length) * np.fft.fft(kernel, transform_length)
    expected = np.fft.ifft(spectrum)[: input_pulse.size]

    y = np.asarray(captures[0]['y'])
    np.testing.assert_allclose(y, expected, rtol=0, atol=1e-12 * np.max(np.abs(expected)))


def test_the_example_draws_one_figure(run):
    """kfigure() once, and no figure of the port's own."""
    assert len(run['figures']) == 1


def test_the_figure_holds_three_stacked_panels_in_the_order_of_the_m(panels):
    """subplot(3,1,k) for k = 1, 2, 3, titled as the .m titles them."""
    assert [panel['geometry'] for panel in panels] == [(3, 1, 0, 0), (3, 1, 1, 1), (3, 1, 2, 2)]
    assert [panel['title'] for panel in panels] == PANEL_TITLES


def test_each_panel_draws_the_real_and_the_imaginary_part(panels):
    """plot(t,[re im]) draws two lines, and nothing else is added."""
    assert [panel['line_count'] for panel in panels] == [2, 2, 2]


def test_each_panel_fits_its_horizontal_limits_to_the_data(panels):
    """xlim tight: the limits are the first and the last time point."""
    for index, panel in enumerate(panels):
        expected = (panel['x_data'].min(), panel['x_data'].max())
        np.testing.assert_allclose(panel['xlim'], expected, rtol=1e-12, err_msg=PANEL_TITLES[index])


def test_each_panel_pads_its_vertical_limits_by_seven_percent(panels):
    """ylim padded: the data range widened by 7% of itself on each side."""
    for index, panel in enumerate(panels):
        low, high = panel['y_data'].min(), panel['y_data'].max()
        padding = Y_PADDING * (high - low)
        np.testing.assert_allclose(
            panel['ylim'], (low - padding, high + padding), rtol=1e-12, err_msg=PANEL_TITLES[index]
        )
