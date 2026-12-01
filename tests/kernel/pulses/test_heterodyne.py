"""Tests for kernel/pulses/heterodyne.py against a transcription of the `.m`.

`heterodyne.m` demodulates the analytic signal, with no filter --

    mask=zeros(numel(signal),1); mask(2:ceil(numel(signal)/2))=2;
    signal=ifft(mask.*fft(signal)).*exp(-2i*pi*freq*time_grid);
    X=real(signal); Y=-imag(signal);

and its sampling grumble asks for strict Nyquist, refusing
`(2*dt)>=(1/abs(freq))`. The signature takes three arguments.

The MATLAB golden `tests/reference_data/filter_reference.json` is not an
oracle for this function: its `heterodyne.X` and `heterodyne.Y` come from a
mix-and-filter algorithm that is not the `.m`'s, and its `designfilt` block
describes a filter that is not designed. `test_restrans.py` takes its golden
from the file's `lowpass` and `restrans` blocks.

Coverage: the spectral mask against an explicit 1-based transcription of
`mask(2:ceil(N/2))=2`, the demodulation against `scipy.signal.hilbert` as an
independent analytic-signal implementation, the amplitude and phase
convention, the two spectral bins the `.m` says it drops, the zero-phase
property, and the Nyquist grumble boundary.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import hilbert

from spintropy.kernel.pulses.heterodyne import heterodyne


def matlab_heterodyne(dt, signal, freq):
    """Line-for-line transcription of heterodyne.m as of upstream 03c62c4e.

    The mask is filled with an explicit 1-based loop over `2:ceil(N/2)` so
    that it is an independent statement of the MATLAB, not a restatement of
    heterodyne's half-open slice.
    """
    npts = signal.size
    time_grid = dt * (np.arange(1, npts + 1) - 1)
    mask = np.zeros(npts)
    for k in range(2, int(np.ceil(npts / 2)) + 1):
        mask[k - 1] = 2.0
    demodulated = np.fft.ifft(mask * np.fft.fft(signal)) * np.exp(-2j * np.pi * freq * time_grid)
    return demodulated.real, -demodulated.imag


def band_limited(npts, seed):
    """A real signal with no DC and no Nyquist content, for the hilbert check."""
    rng = np.random.default_rng(seed)
    spectrum = np.zeros(npts, dtype=complex)
    positive = np.arange(1, (npts + 1) // 2)
    spectrum[positive] = rng.standard_normal(positive.size) + 1j * rng.standard_normal(positive.size)
    spectrum[npts - positive] = np.conj(spectrum[positive])
    return np.fft.ifft(spectrum).real * npts


class TestTheSpectralMask:
    """`mask=zeros(numel(signal),1); mask(2:ceil(numel(signal)/2))=2;`."""

    @pytest.mark.parametrize('npts', [1, 2, 3, 4, 7, 8, 9, 16, 17])
    def test_the_half_open_slice_is_the_one_based_range(self, npts):
        """MATLAB bins 2..ceil(N/2) are 0-based 1..ceil(N/2)-1."""
        ours = np.zeros(npts)
        ours[1 : int(np.ceil(npts / 2))] = 2.0
        theirs = np.zeros(npts)
        for k in range(2, int(np.ceil(npts / 2)) + 1):
            theirs[k - 1] = 2.0
        assert np.array_equal(ours, theirs)

    def test_a_pure_dc_signal_demodulates_to_nothing(self):
        """ "dropping the DC bin subtracts the signal mean exactly"."""
        X, Y = heterodyne(1.0, np.full(32, 7.5), 0.0)
        assert np.max(np.abs(X)) == 0.0
        assert np.max(np.abs(Y)) == 0.0

    def test_a_pure_nyquist_signal_demodulates_to_nothing(self):
        """Even N: bin N/2 is direction-ambiguous and is left out of the mask."""
        X, Y = heterodyne(1.0, (-1.0) ** np.arange(32), 0.0)
        assert np.max(np.abs(X)) == 0.0
        assert np.max(np.abs(Y)) == 0.0

    def test_odd_length_has_no_nyquist_bin_so_the_top_tone_survives(self):
        """N=9: k=4 is the last positive frequency, not a Nyquist bin."""
        npts = 9
        X, _ = heterodyne(1.0, np.cos(2 * np.pi * 4 * np.arange(npts) / npts), 0.0)
        assert np.max(np.abs(X)) == pytest.approx(1.0, rel=1e-12)

    def test_an_added_offset_changes_nothing(self):
        """Corollary of dropping DC, on a signal that is not itself constant."""
        signal = band_limited(64, seed=11)
        X, Y = heterodyne(1.0, signal, 0.0)
        X_off, Y_off = heterodyne(1.0, signal + 7.5, 0.0)
        scale = np.max(np.abs(X))
        assert np.max(np.abs(X_off - X)) / scale < 1e-14
        assert np.max(np.abs(Y_off - Y)) / scale < 1e-14


class TestAgainstAnIndependentAnalyticSignal:
    """scipy's `hilbert` builds the same analytic signal by the same recipe."""

    def test_at_zero_frequency_it_is_the_hilbert_transform(self):
        """With no DC and no Nyquist content the two constructions coincide.

        `scipy.signal.hilbert` doubles the positive half and keeps DC and
        Nyquist at unit weight; `heterodyne.m` zeroes those two bins instead.
        On a signal that has none, the difference cannot show.
        """
        signal = band_limited(128, seed=3)
        X, Y = heterodyne(1.0, signal, 0.0)
        analytic = hilbert(signal)
        scale = np.max(np.abs(signal))
        assert np.max(np.abs(X - analytic.real)) / scale < 1e-14
        assert np.max(np.abs(Y + analytic.imag)) / scale < 1e-14

    def test_the_in_phase_part_is_the_signal_itself_at_zero_frequency(self):
        """`real(ifft(mask.*fft(s)))` is `s` once DC and Nyquist are absent."""
        signal = band_limited(128, seed=5)
        X, _ = heterodyne(1.0, signal, 0.0)
        assert np.max(np.abs(X - signal)) / np.max(np.abs(signal)) < 1e-14

    def test_it_matches_the_matlab_transcription_on_a_random_record(self):
        """The whole four-line body, against the hand transcription above."""
        rng = np.random.default_rng(0)
        signal = rng.standard_normal(101)
        X, Y = heterodyne(3e-9, signal, 7e7)
        X_m, Y_m = matlab_heterodyne(3e-9, signal, 7e7)
        assert np.max(np.abs(X - X_m)) == 0.0
        assert np.max(np.abs(Y - Y_m)) == 0.0


class TestTheAmplitudeAndPhaseConvention:
    """`X=real(signal); Y=-imag(signal)` after the `exp(-2i*pi*freq*t)` shift."""

    @pytest.mark.parametrize('phase', [0.0, 0.7, np.pi / 2, -1.3])
    def test_a_carrier_demodulates_to_cos_phi_and_minus_sin_phi(self, phase):
        """`cos(2*pi*f*t+phi)` -> `X=cos(phi)`, `Y=-sin(phi)`, flat in time.

        The record holds 25 whole periods, so the FFT's periodic assumption
        is exactly satisfied and there is no leakage to allow for.
        """
        dt, freq, npts = 1e-9, 1e8, 250
        time_grid = dt * np.arange(npts)
        X, Y = heterodyne(dt, np.cos(2 * np.pi * freq * time_grid + phase), freq)
        assert np.max(np.abs(X - np.cos(phase))) < 1e-12
        assert np.max(np.abs(Y + np.sin(phase))) < 1e-12

    def test_a_sine_carrier_lands_on_the_out_of_phase_channel(self):
        """A sine carrier lands on the out-of-phase channel with `Y=+1`."""
        dt, freq, npts = 1e-9, 1e8, 250
        time_grid = dt * np.arange(npts)
        X, Y = heterodyne(dt, np.sin(2 * np.pi * freq * time_grid), freq)
        assert np.max(np.abs(X)) < 1e-12
        assert np.max(np.abs(Y - 1.0)) < 1e-12

    def test_the_transform_is_zero_phase(self):
        """ "sample k of the outputs refers to the same wall clock time".

        A Gaussian-enveloped carrier comes back on the same samples it went
        in on. The record begins and ends in dead time, as the `.m`'s note
        requires, so the FFT's periodic assumption costs nothing. Measured:
        2.7e-9 in place against 2.9e-2 for a shift of a single sample, so this
        sees a one-sample error.
        """
        dt, freq, npts = 1e-9, 1e8, 250
        time_grid = dt * np.arange(npts)
        envelope = np.exp(-(((np.arange(npts) - 125.0) / 30.0) ** 2))
        X, Y = heterodyne(dt, envelope * np.cos(2 * np.pi * freq * time_grid), freq)
        recovered = np.hypot(X, Y)
        assert np.max(np.abs(recovered - envelope)) < 1e-7
        assert np.max(np.abs(recovered[1:] - envelope[:-1])) > 1e-2


class TestTheContract:
    """Shapes, the time grid, and the grumble."""

    def test_the_time_grid_starts_at_zero(self):
        """`time_grid=dt*((1:numel(signal))'-1)`: the first factor is one."""
        dt, freq, npts = 1e-9, 1e8, 250
        time_grid = dt * np.arange(npts)
        X, Y = heterodyne(dt, np.cos(2 * np.pi * freq * time_grid), freq)
        assert X[0] == pytest.approx(1.0, abs=1e-12)
        assert Y[0] == pytest.approx(0.0, abs=1e-12)

    def test_the_output_is_as_long_as_the_input(self):
        X, Y = heterodyne(1e-9, np.ones(37), 1e8)
        assert X.size == 37 and Y.size == 37

    def test_the_outputs_are_real_and_own_their_data(self):
        X, Y = heterodyne(1e-9, np.ones(37), 1e8)
        assert X.dtype == np.float64 and Y.dtype == np.float64
        assert X.base is None and Y.base is None

    def test_exactly_two_points_per_period_is_refused(self):
        """`(2*dt)>=(1/abs(freq))` refuses the boundary itself, two points per period."""
        with pytest.raises(ValueError, match='more than two points per period'):
            heterodyne(1e-6, np.ones(16), 5e5)

    def test_slightly_more_than_two_points_per_period_is_accepted(self):
        """Just over two points per period is accepted: the grumble asks only for strict Nyquist."""
        X, _ = heterodyne(1e-6, np.ones(16), 4.9e5)
        assert X.size == 16

    def test_zero_frequency_is_exempt_from_the_sampling_check(self):
        """`(freq~=0)&&...` -- DC can never be undersampled."""
        X, _ = heterodyne(1e-6, np.ones(16), 0.0)
        assert X.size == 16

    def test_a_nonpositive_time_step_is_refused(self):
        with pytest.raises(ValueError, match='finite positive real number'):
            heterodyne(0.0, np.ones(16), 1e5)

    def test_a_two_dimensional_signal_is_refused(self):
        """`iscolumn(signal)` in the `.m`, `ndim == 1` here."""
        with pytest.raises(ValueError, match='real 1D numpy array'):
            heterodyne(1e-6, np.ones((4, 4)), 1e5)

    def test_a_complex_signal_is_refused(self):
        with pytest.raises(ValueError, match='real 1D numpy array'):
            heterodyne(1e-6, np.ones(16, dtype=complex), 1e5)

    def test_an_infinite_frequency_is_refused(self):
        with pytest.raises(ValueError, match='finite real number'):
            heterodyne(1e-6, np.ones(16), np.inf)
