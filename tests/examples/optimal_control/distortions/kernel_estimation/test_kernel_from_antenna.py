"""Tests for examples/optimal_control/distortions/kernel_estimation/kernel_from_antenna.py.

The example estimates the HiPER instrument's 32-tap kernel from an antenna
readout of an ideal XiX waveform, saves it, convolves the ideal waveform with
it, and plots the kernel and its frequency response. It prints nothing and
returns nothing, so what it computes reaches the parity comparison only
through its spinach_capture() call. These tests run it once, headless and in
a directory of their own, which receives the kernel file the example saves,
with that call replaced by a recorder, and check what it records.

What each check fails on:

- **One capture, of the six declared outputs.** An example without the call
  records nothing, and one whose keys differ from the declared ones leaves the
  two languages captured under different names.
- **real_ideal and imag_ideal are the ideal waveform**: 173 zeros, ten periods
  of 36 samples at +1 and 36 at -1, then 259 zeros, with a quadrature part that
  is zero throughout.
- **h is the kernel's frequency response, not the kernel.** The .m rebinds h
  to abs(fftshift(fft(h,128))) after plotting the kernel, so at the end of the
  function the name holds 128 magnitudes; the kernel itself is in the file the
  example saved, and the response is checked against a DFT written out here.
- **y is the ideal waveform through that kernel**: the full convolution
  truncated to the waveform's length is the kernel's causal FIR filter, checked
  against scipy.signal.lfilter, which shares no code with np.convolve.
- **time_axis and freq_axis are the two axes of the kernel figure**: 32 points
  0.5 ns apart, and the 128-point shifted frequency axis of a 0.5 ns step,
  -1 to 63/64 GHz.
- **Every output is a numeric array**, which is what the hook can archive.
- **The figures are the .m's**: two, of three and two panels under the .m's
  titles; the first figure's panels show 60 to 500 ns, the second's fit their
  data horizontally, and every panel's vertical limits are its data's range
  padded by 7% of that range on each side, the margin MathWorks documents for
  'ylim padded' ("approximately 7% of the data range"). A port that left
  matplotlib's 5% default fails.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import loadmat
from scipy.signal import lfilter

from spintropy.demodata import demodata_path

from spintropy.examples.optimal_control.distortions.kernel_estimation import kernel_from_antenna as module

# The outputs the example declares for the parity comparison
DECLARED_KEYS = {'real_ideal', 'imag_ideal', 'y', 'time_axis', 'h', 'freq_axis'}

# The kernel's length, the zero-filled length of its spectrum, and the sampling step in ns
N_TAPS = 32
N_FFT = 128
TIME_STEP = 0.5

# The file the example saves the kernel to, in its working directory
KERNEL_FILE = 'hiper_kernel_antenna.mat'


def ideal_waveform():
    """173 zeros, ten periods of 36 samples at +1 and 36 at -1, then 259 zeros."""
    period = np.concatenate([np.full(36, 1.0), np.full(36, -1.0)])
    return np.concatenate([np.zeros(173), np.tile(period, 10), np.zeros(259)])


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
    """Every spinach_capture() call of one run of the example, and the directory it ran in."""
    import matplotlib.pyplot as plt

    workdir = tmp_path_factory.mktemp('kernel_from_antenna')
    record = []

    def recorder(**outputs):
        record.append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.chdir(workdir)
        patcher.setattr(module, 'spinach_capture', recorder, raising=False)
        patcher.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.kernel_from_antenna()
        finally:
            plt.close('all')
    return record, workdir


@pytest.fixture(scope='module')
def saved_kernel(run):
    """The kernel the example saved, as a 1-D array of taps."""
    _, workdir = run
    return loadmat(workdir / KERNEL_FILE)['h'].ravel()


def test_the_example_captures_once(run):
    """One call, at the end of the example."""
    captures, _ = run
    assert len(captures) == 1


def test_the_capture_holds_the_declared_outputs(run):
    """The six names the parity comparison joins the two languages by."""
    captures, _ = run
    assert set(captures[0]) == DECLARED_KEYS


def test_every_output_is_a_numeric_array(run):
    """No container the hook would refuse."""
    captures, _ = run
    for name, value in captures[0].items():
        assert np.asarray(value).dtype.kind in 'biufc', name


def test_the_ideal_waveform_is_ten_xix_periods_between_zeros(run):
    """The in-phase part carries the ten periods, the quadrature part is zero."""
    captures, _ = run
    np.testing.assert_array_equal(captures[0]['real_ideal'], ideal_waveform())
    np.testing.assert_array_equal(captures[0]['imag_ideal'], np.zeros(1152))


def test_h_is_the_magnitude_response_of_the_saved_kernel(run, saved_kernel):
    """abs(fftshift(fft(h,128))), from a DFT over the shifted frequency indices -64 to 63."""
    captures, _ = run
    assert saved_kernel.shape == (N_TAPS,)
    frequency_indices = np.arange(-N_FFT // 2, N_FFT // 2)
    dft = np.exp(-2j * np.pi * np.outer(frequency_indices, np.arange(N_TAPS)) / N_FFT)
    expected = np.abs(dft @ saved_kernel)

    response = np.asarray(captures[0]['h'])
    assert response.shape == (N_FFT,)
    np.testing.assert_allclose(response, expected, rtol=0, atol=1e-12 * np.max(expected))


def test_y_is_the_ideal_waveform_through_the_saved_kernel(run, saved_kernel):
    """conv(x,h) truncated to numel(x) is the kernel's causal FIR filter applied to x."""
    captures, _ = run
    expected = lfilter(saved_kernel, [1.0], ideal_waveform().astype(complex))

    y = np.asarray(captures[0]['y'])
    assert y.shape == (1152,)
    np.testing.assert_allclose(y, expected, rtol=0, atol=1e-12 * np.max(np.abs(expected)))


def test_the_axes_are_the_kernel_figure_axes(run):
    """32 taps 0.5 ns apart, and the shifted frequency axis of 128 points at 0.5 ns, in GHz."""
    captures, _ = run
    np.testing.assert_array_equal(captures[0]['time_axis'], TIME_STEP * np.arange(N_TAPS))
    expected_frequencies = np.arange(-N_FFT // 2, N_FFT // 2) / (N_FFT * TIME_STEP)
    np.testing.assert_allclose(captures[0]['freq_axis'], expected_frequencies, rtol=1e-14, atol=0)
    assert captures[0]['freq_axis'][0] == -1.0


def causal_convolution_matrix(signal, n_taps):
    """The first numel(signal) rows of toeplitz([x; zeros], [x(1) zeros]), built column by column."""
    matrix = np.zeros((signal.size, n_taps), dtype=complex)
    for tap in range(n_taps):
        matrix[tap:, tap] = signal[: signal.size - tap]
    return matrix


def test_the_saved_kernel_solves_the_tikhonov_normal_equations(run, saved_kernel):
    """(A'A+10*I)*h = A'*y for the causal convolution matrix A of the captured ideal waveform."""
    captures, _ = run
    ideal = np.asarray(captures[0]['real_ideal']) + 1j * np.asarray(captures[0]['imag_ideal'])
    readout = loadmat(demodata_path('mat', 'kernel_estimation', 'xix_on_resonance.mat'))
    measured = readout['real_part'].ravel() + 1j * readout['imag_part'].ravel()

    # The regularised system the .m's 'tikh' branch solves, with lambda=10
    system = causal_convolution_matrix(ideal, N_TAPS)
    left_side = (system.conj().T @ system + 10.0 * np.eye(N_TAPS)) @ saved_kernel
    right_side = system.conj().T @ measured
    np.testing.assert_allclose(left_side, right_side, rtol=0, atol=1e-9 * np.max(np.abs(right_side)))


def test_the_response_obeys_parseval(run, saved_kernel):
    """sum(abs(fft(h,128)).^2) = 128*sum(abs(h).^2), whatever the shift."""
    captures, _ = run
    response = np.asarray(captures[0]['h'])
    np.testing.assert_allclose(np.sum(response**2), N_FFT * np.sum(np.abs(saved_kernel) ** 2), rtol=1e-12)


def test_y_is_silent_before_the_waveform_starts(run):
    """A causal kernel cannot respond before the first nonzero sample of the ideal waveform."""
    captures, _ = run
    assert np.all(np.asarray(captures[0]['y'])[:173] == 0)


# The titles of the panels of each figure, in the .m's order
PANEL_TITLES = [
    ['instrument readout', 'ideal waveform', 'ideal $+$ filter function'],
    ['filter function kernel', 'frequency response'],
]

# The margin the port gives 'ylim padded' on each side, as a fraction of the data range
PADDING = 0.07


def describe_panel(axes):
    """The title, the limits, and the extremes of the plotted data, of one drawn panel."""
    x_data = np.concatenate([np.asarray(line.get_xdata(), dtype=float) for line in axes.get_lines()])
    y_data = np.concatenate([np.asarray(line.get_ydata(), dtype=float) for line in axes.get_lines()])
    return {
        'title': axes.get_title(),
        'xlim': axes.get_xlim(),
        'ylim': axes.get_ylim(),
        'x_range': (x_data.min(), x_data.max()),
        'y_range': (y_data.min(), y_data.max()),
    }


@pytest.fixture(scope='module')
def figures(tmp_path_factory):
    """Each figure the example leaves open at plt.show(), as a list of its drawn panels."""
    import matplotlib.pyplot as plt

    workdir = tmp_path_factory.mktemp('kernel_from_antenna_figures')
    open_before = set(plt.get_fignums())
    shown = []

    def record_figures(*args, **kwargs):
        # Draw each figure the example opened, so that its limits are those it is saved with
        for number in sorted(set(plt.get_fignums()) - open_before):
            figure = plt.figure(number)
            figure.canvas.draw()
            shown.append([describe_panel(axes) for axes in figure.axes])

    with pytest.MonkeyPatch.context() as patcher:
        patcher.chdir(workdir)
        patcher.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
        patcher.setattr(plt, 'show', record_figures)
        try:
            module.kernel_from_antenna()
        finally:
            plt.close('all')
    return shown


def test_two_figures_hold_the_panels_of_the_m(figures):
    """Three stacked panels, then two, under the .m's titles."""
    assert [[panel['title'] for panel in figure] for figure in figures] == PANEL_TITLES


def test_the_first_figure_shows_60_to_500_ns(figures):
    """xlim([60 500]) on each of the three time-domain panels."""
    for panel in figures[0]:
        assert panel['xlim'] == (60.0, 500.0), panel['title']


def test_the_second_figure_fits_its_data_horizontally(figures):
    """xlim tight: the kernel's 0 to 15.5 ns and the response's -1 to 63/64 GHz, with no margin."""
    for panel in figures[1]:
        np.testing.assert_allclose(panel['xlim'], panel['x_range'], rtol=1e-12, atol=0, err_msg=panel['title'])
    np.testing.assert_allclose(figures[1][0]['xlim'], (0.0, 15.5), rtol=1e-12, atol=0)
    np.testing.assert_allclose(figures[1][1]['xlim'], (-1.0, 63 / 64), rtol=1e-12, atol=0)


def test_every_panel_pads_its_data_range_by_seven_percent(figures):
    """ylim padded: 7% of the data range below the lowest sample and above the highest."""
    for figure in figures:
        for panel in figure:
            lowest, highest = panel['y_range']
            margin = PADDING * (highest - lowest)
            expected = (lowest - margin, highest + margin)
            np.testing.assert_allclose(panel['ylim'], expected, rtol=1e-12, atol=1e-12, err_msg=panel['title'])
