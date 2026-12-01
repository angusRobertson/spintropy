"""Tests for examples/optimal_control/distortions/kernel_estimation/kernel_from_87rb.py.

The example estimates a 40-tap transmitter and probe kernel from an
oscilloscope record of an eight-block XiX waveform: it heterodynes the record,
refines the carrier, removes the constant phase, resamples onto a 100 ns grid,
fits the kernel against the ideal waveform, saves it, and plots the steps. It
prints nothing and returns nothing, so what it computes reaches the parity
comparison only through its spinach_capture() call. These tests run it once,
headless and in a directory of their own, which receives the kernel file the
example saves, with that call replaced by a recorder, and check what it
records.

What each check fails on:

- **One capture, of the eight declared outputs.** An example without the call
  records nothing, and one whose keys differ from the declared ones leaves the
  two languages captured under different names.
- **The parameters are the .m's**: dt_kernel 1e-7 s, n_taps 40, n_zf 216.
- **time_grid is the kernel grid.** The .m rebinds it after resampling, so at
  the end of the function it is dt_kernel*(0:numel(cplx_bruk)-1): 841 points,
  the 420006-sample segment of the record resampled by 500/250003. A capture
  of the scope-grid axis has 420006.
- **xix_ideal is the ideal XiX waveform on that grid**: +1 and -1 by
  half-block, sixteen half-blocks and so fifteen sign changes in the first
  80 us, starting at +1, and zero from 80 us on.
- **h is the DC-normalised kernel**: 40 complex taps that sum to one, and the
  same taps the example saves.
- **freq_axis is the 256-point shifted frequency axis of a 100 ns step**,
  -5 MHz to 4.9609375 MHz.
- **Every output is a numeric array**, which is what the hook can archive.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import loadmat

from spintropy.examples.optimal_control.distortions.kernel_estimation import kernel_from_87rb as module

# The outputs the example declares for the parity comparison
DECLARED_KEYS = {'time_grid', 'xix_ideal', 'cplx_bruk', 'dt_kernel', 'n_taps', 'h', 'freq_axis', 'n_zf'}

# The kernel's sampling step in s, its length, and the zero filling of its spectrum
DT_KERNEL = 1e-7
N_TAPS = 40
N_ZF = 216

# The length of the resampled segment: ceil(420006*500/250003)
N_GRID = 841

# The end of the last XiX block, eight blocks of 10 us
WAVEFORM_END = 8 * 10e-6

# The file the example saves the kernel to, in its working directory
KERNEL_FILE = 'kernel_87rb.mat'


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

    workdir = tmp_path_factory.mktemp('kernel_from_87rb')
    record = []

    def recorder(**outputs):
        record.append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.chdir(workdir)
        patcher.setattr(module, 'spinach_capture', recorder, raising=False)
        patcher.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.kernel_from_87rb()
        finally:
            plt.close('all')
    return record, workdir


def test_the_example_captures_once(run):
    """One call, at the end of the example."""
    captures, _ = run
    assert len(captures) == 1


def test_the_capture_holds_the_declared_outputs(run):
    """The eight names the parity comparison joins the two languages by."""
    captures, _ = run
    assert set(captures[0]) == DECLARED_KEYS


def test_every_output_is_a_numeric_array(run):
    """No container the hook would refuse."""
    captures, _ = run
    for name, value in captures[0].items():
        assert np.asarray(value).dtype.kind in 'biufc', name


def test_the_parameters_are_as_the_m_sets_them(run):
    """dt_kernel, n_taps and n_zf=256-n_taps, as the .m sets them."""
    captures, _ = run
    assert captures[0]['dt_kernel'] == DT_KERNEL
    assert captures[0]['n_taps'] == N_TAPS
    assert captures[0]['n_zf'] == N_ZF == 256 - N_TAPS


def test_time_grid_is_the_kernel_grid_of_the_resampled_signal(run):
    """dt_kernel*(0:numel(cplx_bruk)-1), the rebinding after the resampling."""
    captures, _ = run
    signal = np.asarray(captures[0]['cplx_bruk'])
    assert np.iscomplexobj(signal)
    assert signal.shape == (N_GRID,)
    np.testing.assert_array_equal(captures[0]['time_grid'], DT_KERNEL * np.arange(N_GRID))


def test_xix_ideal_alternates_by_half_block_and_then_falls_silent(run):
    """Sixteen half-blocks of +1 and -1 from +1, then zero from the end of the last block."""
    captures, _ = run
    waveform = np.asarray(captures[0]['xix_ideal'])
    active = np.asarray(captures[0]['time_grid']) < WAVEFORM_END
    assert waveform.shape == (N_GRID,)
    assert np.all(waveform[~active] == 0.0)
    assert np.all(np.abs(waveform[active]) == 1.0)
    assert waveform[0] == 1.0
    assert np.count_nonzero(np.diff(waveform[active])) == 15


def test_h_is_the_dc_normalised_kernel_the_example_saves(run):
    """40 complex taps summing to one, the same taps as the saved file's."""
    captures, workdir = run
    kernel = np.asarray(captures[0]['h'])
    assert kernel.shape == (N_TAPS,)
    assert np.iscomplexobj(kernel)
    assert abs(np.sum(kernel) - 1.0) < 1e-12
    np.testing.assert_array_equal(loadmat(workdir / KERNEL_FILE)['h'].ravel(), kernel)


def test_freq_axis_is_the_shifted_axis_of_the_zero_filled_kernel(run):
    """256 points, (k-128)/(256*dt_kernel) for k = 0..255."""
    captures, _ = run
    expected = (np.arange(256) - 128) / (256 * DT_KERNEL)
    np.testing.assert_allclose(captures[0]['freq_axis'], expected, rtol=1e-12, atol=0)


def test_h_is_a_scaled_least_squares_fit_of_the_captured_signals(run):
    """A'*cplx_bruk = s*A'*A*h for one scalar s: h is pinv(A)*y divided by its sum, A causal in xix_ideal."""
    captures, _ = run
    waveform = np.asarray(captures[0]['xix_ideal']).astype(complex)
    signal = np.asarray(captures[0]['cplx_bruk'])
    kernel = np.asarray(captures[0]['h'])

    # The first numel(x) rows of the .m's toeplitz convolution matrix, built column by column
    system = np.zeros((waveform.size, N_TAPS), dtype=complex)
    for tap in range(N_TAPS):
        system[tap:, tap] = waveform[: waveform.size - tap]

    # The normal equations hold for the unnormalised fit, so for h up to the one scalar sum(h_fit)
    projected_signal = system.conj().T @ signal
    projected_fit = system.conj().T @ (system @ kernel)
    scale = np.vdot(projected_fit, projected_signal) / np.vdot(projected_fit, projected_fit)
    residual = projected_signal - scale * projected_fit
    assert np.linalg.norm(residual) <= 1e-9 * np.linalg.norm(projected_signal)
