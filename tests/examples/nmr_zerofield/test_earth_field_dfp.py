"""Contract tests for examples/nmr_zerofield/earth_field_dfp.py.

The example simulates the earth's-field NMR spectrum of 2,6-difluoropyridine
at eight nitrogen-14 relaxation rates. For each rate it builds the spin
system, runs `liquid()` under the `zerofield` sequence in the laboratory
frame, Fourier transforms the free induction decay with zero-filling,
normalises the real part of the spectrum to a maximum of one, and draws it
below the previous one. Each `liquid()` run takes minutes in the full
Liouville space of six spins, so nothing here runs one: `create`, `basis` and
`liquid` are replaced by stand-ins, and `spinach_capture` by a recorder. The
stand-in decay of each pass is a tone at a frequency of its own, on a point
of the zero-filled frequency grid. The plotting runs for real into an
off-screen buffer.

What each check fails on:

- **The loop index is not an output.** After `for n=1:numel(R_14N)` MATLAB's
  `n` is 8, and after `for n in range(len(R_14N))` Python's is 7, so a
  captured index compares the two languages' loop conventions and not the
  spectrum. Only `axis_hz` and `spectrum` are recorded.
- **The captured spectrum is the last pass's**, the one at the fastest
  nitrogen-14 relaxation, as MATLAB's `spectrum` is after its loop.
- **The spectrum peaks at the tone's frequency on the captured axis.** A
  decay that evolves as exp(-2*pi*i*f*t) peaks at +f on the axis
  `sweep2ticks()` builds, which runs from +sweep/2 down to -sweep/2, so a
  missing `fftshift` or a reversed axis moves the peak.
- **The eight rates arrive in order** as the nitrogen-14 R1 and R2 of each
  pass, each spin system gets the full spherical-tensor Liouville space, and
  `liquid` is asked for `zerofield` in the laboratory frame.
- **Each spectrum is drawn a third lower than the one before**: the .m's
  `spectrum-n/3` with its 1-based `n`.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.nmr_zerofield.earth_field_dfp as module
from spintropy import zerofield

# The nitrogen-14 relaxation rates of the .m, in Hz, in loop order
R_14N = [0, 10, 100, 500, 1e3, 1e4, 1e5, 1e6]

# The relaxation rate of every other spin, in Hz
OTHER_RATE = 0.22

# The sweep in Hz, the points of the decay, and the zero-filled length, as in the .m
SWEEP = 1e4
NPOINTS = 60000
ZEROFILL = 2**19

# One point of the zero-filled frequency grid, in Hz
GRID_STEP = SWEEP / ZEROFILL

# How far apart two spectra are allowed to be, on spectra normalised to a maximum of one
SPECTRUM_ATOL = 1e-12


def tone_frequency(k):
    """The k-th stand-in tone's frequency in Hz: a point of the zero-filled grid inside the plotted window."""
    return round((2305 + 2 * k) / GRID_STEP) * GRID_STEP


def tone(k):
    """The k-th stand-in decay, exp(-2*pi*i*f*t) at the k-th tone's frequency, sampled at the sweep."""
    time_grid = np.arange(NPOINTS) / SWEEP
    return np.exp(-2j * np.pi * tone_frequency(k) * time_grid)


def processed(fid):
    """The .m's processing of one decay: fftshift(fft(fid,zerofill)), then real(.)/max(real(.))."""
    spectrum = np.fft.fftshift(np.fft.fft(fid, ZEROFILL))
    return np.real(spectrum) / np.max(np.real(spectrum))


def run_example(patcher):
    """Run the example with the stand-ins, and return what each of them saw."""
    import matplotlib.pyplot as plt

    record: dict = {'create': [], 'basis': [], 'liquid': [], 'captures': [], 'pauses': 0}

    def fake_create(sys, inter):
        record['create'].append(
            {
                'isotopes': list(sys['isotopes']),
                'r1_rates': list(inter['r1_rates']),
                'r2_rates': list(inter['r2_rates']),
            }
        )
        return {'stand_in': 'spin_system', 'index': len(record['create']) - 1}

    def fake_basis(spin_system, bas):
        record['basis'].append({'spin_system': spin_system, 'bas': dict(bas)})
        return spin_system

    def fake_liquid(spin_system, pulse_sequence, parameters, assumptions):
        record['liquid'].append(
            {
                'spin_system': spin_system,
                'pulse_sequence': pulse_sequence,
                'parameters': dict(parameters),
                'assumptions': assumptions,
            }
        )
        return tone(len(record['liquid']) - 1)

    def fake_capture(**outputs):
        record['captures'].append({key: np.array(value, copy=True) for key, value in outputs.items()})

    def fake_pause(interval):
        record['pauses'] += 1

    def snapshot(*args, **kwargs):
        axes = plt.gca()
        record['lines'] = [(np.asarray(line.get_xdata()), np.asarray(line.get_ydata())) for line in axes.get_lines()]
        record['xlim'] = tuple(axes.get_xlim())

    patcher.setattr(module, 'create', fake_create)
    patcher.setattr(module, 'basis', fake_basis)
    patcher.setattr(module, 'liquid', fake_liquid)
    patcher.setattr(module, 'spinach_capture', fake_capture)
    patcher.setattr(plt, 'pause', fake_pause)
    patcher.setattr(plt, 'show', snapshot)
    try:
        module.earth_field_dfp()
    finally:
        plt.close('all')
    return record


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def run(headless_backend):
    """One run of the example with the stand-ins."""
    with pytest.MonkeyPatch.context() as patcher:
        return run_example(patcher)


class TestWhatIsCaptured:
    """The example declares the frequency axis and the last spectrum, and not its loop index."""

    def test_the_capture_is_made_once(self, run):
        assert len(run['captures']) == 1

    def test_only_the_axis_and_the_spectrum_are_captured(self, run):
        assert set(run['captures'][0]) == {'axis_hz', 'spectrum'}

    def test_the_captured_spectrum_is_the_last_passes(self, run):
        last = len(R_14N) - 1
        np.testing.assert_allclose(run['captures'][0]['spectrum'], processed(tone(last)), rtol=0, atol=SPECTRUM_ATOL)

    def test_the_spectrum_peaks_at_the_last_tone_on_the_captured_axis(self, run):
        captured = run['captures'][0]
        peak = int(np.argmax(captured['spectrum']))
        assert captured['spectrum'][peak] == 1.0
        assert abs(captured['axis_hz'][peak] - tone_frequency(len(R_14N) - 1)) < GRID_STEP

    def test_the_axis_runs_from_plus_to_minus_half_the_sweep(self, run):
        axis_hz = run['captures'][0]['axis_hz']
        assert axis_hz.shape == (ZEROFILL,)
        assert axis_hz[0] == SWEEP / 2
        assert axis_hz[-1] == -SWEEP / 2
        assert np.all(np.diff(axis_hz) < 0)


class TestWhatTheLoopDoes:
    """Each pass builds the spin system for one nitrogen-14 rate and hands it to `liquid`."""

    def test_the_nitrogen_rates_arrive_in_order(self, run):
        assert len(run['create']) == len(R_14N)
        for call, rate in zip(run['create'], R_14N):
            assert call['isotopes'] == ['1H', '1H', '1H', '19F', '19F', '14N']
            assert call['r1_rates'] == [OTHER_RATE] * 5 + [rate]
            assert call['r2_rates'] == [OTHER_RATE] * 5 + [rate]

    def test_each_spin_system_gets_the_full_liouville_space(self, run):
        assert len(run['basis']) == len(R_14N)
        for k, call in enumerate(run['basis']):
            assert call['spin_system']['index'] == k
            assert call['bas'] == {'formalism': 'sphten-liouv', 'approximation': 'none'}

    def test_liquid_runs_zerofield_in_the_laboratory_frame(self, run):
        assert len(run['liquid']) == len(R_14N)
        for k, call in enumerate(run['liquid']):
            assert call['spin_system']['index'] == k
            assert call['pulse_sequence'] is zerofield
            assert call['assumptions'] == 'labframe'
            assert call['parameters']['sweep'] == SWEEP
            assert call['parameters']['npoints'] == NPOINTS
            assert call['parameters']['zerofill'] == ZEROFILL
            assert call['parameters']['spins'] == ['1H']


class TestThePlot:
    """`plot(axis_hz,spectrum-n/3)` draws each pass's spectrum a third below the one before."""

    def test_each_spectrum_is_drawn_a_third_lower_than_the_one_before(self, run):
        assert len(run['lines']) == len(R_14N)
        axis_hz = run['captures'][0]['axis_hz']
        for k, (xdata, ydata) in enumerate(run['lines']):
            assert np.array_equal(xdata, axis_hz)
            np.testing.assert_allclose(ydata, processed(tone(k)) - (k + 1) / 3, rtol=0, atol=SPECTRUM_ATOL)

    def test_the_plot_shows_the_window_of_the_m(self, run):
        assert run['xlim'] == (2303.0, 2322.0)

    def test_the_figure_is_refreshed_after_every_pass(self, run):
        assert run['pauses'] == len(R_14N)


class TestTheCaptureHoldsOnlyTheSpectralVectors:
    """Each output the .m computes after its loop, other than its loop counter, is a vector of zerofill points."""

    def test_every_captured_output_is_a_vector_on_the_zero_filled_grid(self, run):
        for key, value in run['captures'][0].items():
            assert value.shape == (ZEROFILL,), key

    def test_the_captured_axis_is_the_one_sweep2ticks_builds_by_hand(self, run):
        """`axis_hz=-linspace(-sweep/2,sweep/2,npoints)'+offs`, with offset zero, as the .m's kernel writes it."""
        expected = -np.linspace(-SWEEP / 2, SWEEP / 2, ZEROFILL) + 0
        np.testing.assert_allclose(run['captures'][0]['axis_hz'], expected, rtol=0, atol=1e-9)
