"""Tests for kernel/utilities/pink_noise.py.

Target: src/spintropy/kernel/utilities/pink_noise.py

No MATLAB oracle stands behind any number below. The `.m` draws `randn` internally and numpy cannot reproduce MATLAB's
normal stream, so nothing here compares deviates across the two languages.
Every assertion is instead against something the `.m` itself promises, in three
tiers of strength:

* **Exact structure, which no statistical fluctuation can move.** The FFT of every returned trajectory
  is zero at DC, at the Nyquist bin and outside the band, and inside the band it
  is `(npts/2)*sigma_k*(x+iy)` with `sigma_k^2 = 2*amp^2/k` -- the header's
  variance formula read bin by bin. Reseeding and redrawing the quadratures
  makes this an equality to rounding, which pins the band edges, the `npts/2`
  scaling, the `ifft` normalisation, the `2*real(...)` fold AND the column-major
  placement of the draws, all at once.
* **The header's variance promise**, `2*amp^2*sum(1./k)`, estimated over 2000
  trajectories and asserted within five analytic standard errors.
* **The header's spectral promise**, a two-sided density `amp^2/|f|`, estimated
  as upstream's own example does (`mean(abs(fft(x,[],2)).^2,1)*dt/npts`) and
  asserted on its level and its log-log slope within five analytic standard
  errors, and bin by bin within six.

The statistical tolerances are derived rather than tuned, so the tests are not
a statement about one lucky seed. The main grid is chosen with `npts*dt = 1`
exactly in binary, so every grid frequency is an exact integer in Hz and no band
edge is at the mercy of rounding. On such a grid the bin index `k` and the
frequency `f_k` in Hz are the same number, so it cannot see whether `sigma`
reads the one or the other. The exact structure is therefore also asserted on
grids with `npts*dt != 1`, and both header promises at the consumers' time step
`dt=1e-8`, where `npts*dt` is about `1e-5`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import polygamma

from spintropy import pink_noise

# A 1 Hz grid: npts*dt is exactly 1 in binary, Nyquist is 512 Hz
NPTS = 1024
DT = 2.0**-10
AMP = 3.0e-3
F_IR = 4.0
F_UV = 256.0


@pytest.fixture(autouse=True)
def restore_global_rng():
    """pink_noise draws from numpy's legacy global generator; leave it as found."""

    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _band_bins(npts: int, dt: float, f_ir: float, f_uv: float) -> np.ndarray:
    """Synthesised bin indices k, from the header: grid frequencies k/(npts*dt) in the band, below Nyquist."""

    nbins = math.ceil(npts / 2) - 1
    k = np.arange(1, nbins + 1)
    return k[(k / (npts * dt) >= f_ir) & (k / (npts * dt) <= f_uv)]


def _expected_spectrum(amp, dt, npts, ntraj, f_ir, f_uv, seed, column_major=True):
    """The positive-half FFT a trajectory set must have, rebuilt from a reseeded draw."""

    nbins = math.ceil(npts / 2) - 1
    np.random.seed(seed)
    if column_major:
        real_part = np.random.randn(ntraj * nbins).reshape((ntraj, nbins), order='F')
        imag_part = np.random.randn(ntraj * nbins).reshape((ntraj, nbins), order='F')
    else:
        real_part = np.random.randn(ntraj * nbins).reshape((ntraj, nbins))
        imag_part = np.random.randn(ntraj * nbins).reshape((ntraj, nbins))
    sigma = np.zeros(nbins)
    k = _band_bins(npts, dt, f_ir, f_uv)
    sigma[k - 1] = np.sqrt(2 * amp**2 / k)
    return (npts / 2) * (real_part + 1j * imag_part) * sigma


@pytest.fixture(scope='module')
def ensemble():
    """2000 trajectories on the 1 Hz grid, band 4-256 Hz, and their FFT."""

    state = np.random.get_state()
    np.random.seed(20260914)
    trajs = pink_noise(AMP, DT, NPTS, 2000, F_IR, F_UV)
    np.random.set_state(state)
    return trajs, np.fft.fft(trajs, axis=1)


# --------------------------------------------------------------------------
# What comes back
# --------------------------------------------------------------------------


@pytest.mark.parametrize('ntraj', [1, 5])
def test_the_output_is_a_real_ntraj_by_npts_float_array(ntraj):
    """`trajs=2*real(ifft(spec,[],2))` is a real double `[ntraj x npts]`, and ntraj=1 stays 2-D."""

    np.random.seed(1)
    trajs = pink_noise(AMP, DT, NPTS, ntraj, F_IR, F_UV)
    assert trajs.shape == (ntraj, NPTS)
    assert trajs.dtype == np.float64
    assert np.all(np.isfinite(trajs))
    assert np.any(trajs != 0.0)


def test_the_same_seed_gives_the_same_trajectories():
    """The only randomness is numpy's global generator, so seeding it fixes the answer."""

    np.random.seed(7)
    first = pink_noise(AMP, DT, NPTS, 3, F_IR, F_UV)
    np.random.seed(7)
    second = pink_noise(AMP, DT, NPTS, 3, F_IR, F_UV)
    assert np.array_equal(first, second)


def test_exactly_two_blocks_of_ntraj_times_nbins_deviates_are_consumed():
    """`randn(ntraj,nbins)+1i*randn(ntraj,nbins)` is the only draw in the `.m`."""

    npts, ntraj = 64, 3
    nbins = math.ceil(npts / 2) - 1
    np.random.seed(11)
    pink_noise(AMP, 2.0**-6, npts, ntraj, 1.0, 32.0)
    after_call = np.random.randn(4)
    np.random.seed(11)
    np.random.randn(2 * ntraj * nbins)
    assert np.array_equal(after_call, np.random.randn(4))


# --------------------------------------------------------------------------
# Exact spectral structure, independent of the statistics
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    'npts,dt,f_ir,f_uv',
    [
        pytest.param(64, 1.0 / 64, 3.0, 20.0, id='even-npts'),
        pytest.param(63, 1.0 / 63, 3.0, 20.0, id='odd-npts'),
        pytest.param(64, 1.0e-3, 40.0, 300.0, id='even-npts-dt-1e-3'),
        pytest.param(63, 1.0e-8, 4.0e6, 3.0e7, id='odd-npts-dt-1e-8'),
    ],
)
def test_the_spectrum_is_the_reseeded_draw_scaled_by_the_header_variance(npts, dt, f_ir, f_uv):
    """fft(trajs) in the band is `(npts/2)*sigma_k*(x+iy)`, with `sigma_k^2=2*amp^2/k`.

    Pins `sigma`, the `npts/2` factor, the `ifft` normalisation, the
    `2*real(...)` fold and the placement of the draws, in one equality. The
    first two grids have `npts*dt = 1`, where `k` and `f_k` in Hz coincide; the
    last two have `npts*dt` of `0.064` and `6.3e-7`, so they alone pin the
    `*npts*dt` in `sigma=sqrt(2*amp^2./(freqs(band)*npts*dt))`. Their cutoffs sit
    between grid frequencies, away from any rounding.
    """

    ntraj, seed = 4, 2024
    np.random.seed(seed)
    trajs = pink_noise(AMP, dt, npts, ntraj, f_ir, f_uv)
    spectrum = np.fft.fft(trajs, axis=1)
    nbins = math.ceil(npts / 2) - 1

    expected = _expected_spectrum(AMP, dt, npts, ntraj, f_ir, f_uv, seed)
    scale = float(np.max(np.abs(expected)))
    np.testing.assert_allclose(spectrum[:, 1 : nbins + 1], expected, rtol=1e-10, atol=1e-12 * scale)

    # The negative half is the complex conjugate, so the trajectories are real
    np.testing.assert_allclose(spectrum[:, npts - nbins :], np.conj(expected[:, ::-1]), rtol=1e-10, atol=1e-12 * scale)


def test_the_draws_are_placed_column_major_as_matlab_fills_randn():
    """`randn(ntraj,nbins)` fills down the columns; a row-major placement must NOT match."""

    npts, dt, ntraj, seed = 64, 1.0 / 64, 4, 99
    np.random.seed(seed)
    spectrum = np.fft.fft(pink_noise(AMP, dt, npts, ntraj, 1.0, 31.0), axis=1)
    nbins = math.ceil(npts / 2) - 1

    row_major = _expected_spectrum(AMP, dt, npts, ntraj, 1.0, 31.0, seed, column_major=False)
    assert not np.allclose(spectrum[:, 1 : nbins + 1], row_major)

    column_major = _expected_spectrum(AMP, dt, npts, ntraj, 1.0, 31.0, seed, column_major=True)
    assert np.allclose(spectrum[:, 1 : nbins + 1], column_major, rtol=1e-10)


def test_dc_nyquist_and_out_of_band_bins_are_empty(ensemble):
    """`spec(:,1)`, the Nyquist bin and every bin outside `[f_ir, f_uv]` are never written."""

    trajs, spectrum = ensemble
    scale = float(np.max(np.abs(spectrum)))
    magnitude = np.abs(spectrum)

    # Each trajectory has zero mean, which is the empty DC bin
    assert np.max(magnitude[:, 0]) < 1e-10 * scale
    assert np.max(np.abs(trajs.mean(axis=1))) < 1e-10 * scale / NPTS

    # The Nyquist bin of an even grid is not synthesised
    assert np.max(magnitude[:, NPTS // 2]) < 1e-10 * scale

    # Band edges are inclusive on both sides: bins 4 and 256 carry power, 3 and 257 do not
    assert np.max(magnitude[:, 1:4]) < 1e-10 * scale
    assert np.max(magnitude[:, 257 : NPTS // 2]) < 1e-10 * scale
    assert np.all(np.mean(magnitude[:, 4:257], axis=0) > 1e-3 * scale)


# --------------------------------------------------------------------------
# The statistical promises of the .m header
# --------------------------------------------------------------------------


def test_the_point_variance_is_two_amp_squared_times_the_harmonic_sum(ensemble):
    """Header: 'the variance of each point is 2*amp^2*sum(1./k) over the synthesised bin indices k'.

    Per trajectory, Parseval makes the time-averaged square equal to
    `sum_k sigma_k^2*|z_k|^2/2`, with `|z_k|^2` chi-squared on two degrees of
    freedom; its mean is `V = sum sigma_k^2` and its variance `sum sigma_k^4`.
    Averaging over independent trajectories divides that by `ntraj`, which gives
    the relative standard error used for the five-sigma bound.
    """

    trajs, _ = ensemble
    k = _band_bins(NPTS, DT, F_IR, F_UV)
    variance = 2 * AMP**2 * np.sum(1.0 / k)
    rel_se = math.sqrt(np.sum(1.0 / k**2)) / np.sum(1.0 / k) / math.sqrt(trajs.shape[0])

    estimate = float(np.mean(trajs**2))
    assert abs(estimate / variance - 1) < 5 * rel_se
    assert 5 * rel_se < 0.02


def test_the_spectral_density_is_amp_squared_over_f(ensemble):
    """Header: 'the two-sided spectral density is amp^2/|f|', estimated as the upstream example does.

    `psd = mean(abs(fft(x,[],2)).^2,1)*dt/npts`, so in each in-band bin
    `psd_k*f_k/amp^2` is a mean of `ntraj` independent unit exponentials: mean 1,
    variance `1/ntraj`. The level is averaged over the band and the slope is a
    least-squares fit in log-log, whose ordinates each carry the variance of the
    log of a Gamma(ntraj) mean, `polygamma(1, ntraj)`.
    """

    trajs, spectrum = ensemble
    ntraj = trajs.shape[0]
    k = _band_bins(NPTS, DT, F_IR, F_UV)
    freqs = k / (NPTS * DT)
    psd = np.mean(np.abs(spectrum[:, k]) ** 2, axis=0) * DT / NPTS

    # The level: psd*f/amp^2 is one on average across the band
    normalised = psd * freqs / AMP**2
    level_se = 1 / math.sqrt(ntraj * k.size)
    assert abs(float(np.mean(normalised)) - 1) < 5 * level_se

    # The shape: every bin individually sits within six standard errors of one
    assert np.max(np.abs(normalised - 1)) < 6 / math.sqrt(ntraj)

    # The slope: log(psd) against log(f) has gradient minus one
    log_f = np.log(freqs)
    slope = np.polyfit(log_f, np.log(psd), 1)[0]
    slope_se = math.sqrt(float(polygamma(1, ntraj))) / math.sqrt(float(np.sum((log_f - log_f.mean()) ** 2)))
    assert abs(slope + 1) < 5 * slope_se
    assert 5 * slope_se < 0.01


def test_both_header_promises_hold_in_physical_units_at_the_consumer_time_step():
    """Header: 'amp^2/|f| in units of [amp]^2/Hz', and the point variance `2*amp^2*sum(1./k)`, at `dt=1e-8`.

    The ensemble grid above has `npts*dt = 1`, so a `sigma` read against the
    frequency `f_k` in Hz instead of the bin index `k`, i.e. `sqrt(2*amp^2/f_k)`
    without the `*npts*dt`, would pass there. Here `npts*dt` is `1.024e-5` (the
    consumers' is `2^19*1e-8 = 5.24e-3`, also far from one), and that misreading
    would scale both estimates by `npts*dt`. The
    cutoffs are placed half a grid spacing off the grid, which selects bins 4 to
    256 with no band edge at the mercy of rounding. The standard errors are the
    ones derived in the two tests above, for `ntraj` trajectories.
    """

    npts, dt, ntraj = 1024, 1.0e-8, 500
    spacing = 1 / (npts * dt)
    f_ir, f_uv = 3.5 * spacing, 256.5 * spacing
    np.random.seed(20260915)
    trajs = pink_noise(AMP, dt, npts, ntraj, f_ir, f_uv)
    k = _band_bins(npts, dt, f_ir, f_uv)
    assert (k[0], k[-1], k.size) == (4, 256, 253)

    # The level: the periodogram in [amp]^2/Hz times f in Hz is amp^2 on average
    freqs = k / (npts * dt)
    psd = np.mean(np.abs(np.fft.fft(trajs, axis=1)[:, k]) ** 2, axis=0) * dt / npts
    level_se = 1 / math.sqrt(ntraj * k.size)
    assert abs(float(np.mean(psd * freqs / AMP**2)) - 1) < 5 * level_se
    assert 5 * level_se < 0.02

    # The point variance does not involve dt at all
    variance = 2 * AMP**2 * np.sum(1.0 / k)
    rel_se = math.sqrt(np.sum(1.0 / k**2)) / np.sum(1.0 / k) / math.sqrt(ntraj)
    assert abs(float(np.mean(trajs**2)) / variance - 1) < 5 * rel_se
    assert 5 * rel_se < 0.04


# --------------------------------------------------------------------------
# grumble
# --------------------------------------------------------------------------

GOOD = {'amp': AMP, 'dt': DT, 'npts': NPTS, 'ntraj': 2, 'f_ir': F_IR, 'f_uv': F_UV}


def _call(**overrides):
    """pink_noise on the good argument set with some arguments replaced."""

    args = {**GOOD, **overrides}
    return pink_noise(args['amp'], args['dt'], args['npts'], args['ntraj'], args['f_ir'], args['f_uv'])


NON_SCALARS = ['x', None, True, np.True_, np.array(True), complex(1.0, 0.0), np.array([1.0, 2.0])]


@pytest.mark.parametrize('bad', [0.0, -1.0, np.inf, np.nan, *NON_SCALARS])
def test_grumble_rejects_bad_amplitudes(bad):
    """`(~isnumeric(amp))||(~isreal(amp))||(~isscalar(amp))||(~isfinite(amp))||(amp<=0)`."""

    with pytest.raises(ValueError, match=r'^amp must be a positive finite real scalar\.$'):
        _call(amp=bad)


@pytest.mark.parametrize('bad', [0.0, -1.0, np.inf, np.nan, *NON_SCALARS])
def test_grumble_rejects_bad_sampling_intervals(bad):
    """`(~isnumeric(dt))||(~isreal(dt))||(~isscalar(dt))||(~isfinite(dt))||(dt<=0)`."""

    with pytest.raises(ValueError, match=r'^dt must be a positive finite real scalar\.$'):
        _call(dt=bad)


@pytest.mark.parametrize('bad', [3, 2.0, 0, -8, 64.5, np.inf, np.nan, *NON_SCALARS])
def test_grumble_rejects_bad_point_counts(bad):
    """`(npts<4)||(mod(npts,1)~=0)`; `mod(Inf,1)` and `mod(NaN,1)` are NaN, so both are refused."""

    with pytest.raises(ValueError, match=r'^npts must be an integer greater than 3\.$'):
        _call(npts=bad)


@pytest.mark.parametrize('bad', [0, -1, 1.5, np.inf, np.nan, *NON_SCALARS])
def test_grumble_rejects_bad_trajectory_counts(bad):
    """`(ntraj<1)||(mod(ntraj,1)~=0)`."""

    with pytest.raises(ValueError, match=r'^ntraj must be a positive integer\.$'):
        _call(ntraj=bad)


@pytest.mark.parametrize('bad', [0.5, 0.0, -4.0, np.inf, np.nan, *NON_SCALARS])
def test_grumble_rejects_infrared_cutoffs_below_the_resolution(bad):
    """`f_ir<1/(npts*dt)`, which is 1 Hz on this grid."""

    with pytest.raises(ValueError, match=r'^f_ir must be a finite real scalar not below 1/\(npts\*dt\)\.$'):
        _call(f_ir=bad)


@pytest.mark.parametrize('bad', [F_IR, 2.0, 512.5, np.inf, np.nan, *NON_SCALARS])
def test_grumble_rejects_ultraviolet_cutoffs_outside_the_interval(bad):
    """`(f_uv<=f_ir)||(f_uv>1/(2*dt))`, and Nyquist is 512 Hz on this grid."""

    with pytest.raises(ValueError, match=r'^f_uv must be a finite real scalar between f_ir and 1/\(2\*dt\)\.$'):
        _call(f_uv=bad)


@pytest.mark.parametrize(
    'f_ir,f_uv',
    [
        pytest.param(4.25, 4.75, id='between-two-grid-points'),
        pytest.param(511.5, 512.0, id='nyquist-bin-only'),
    ],
)
def test_grumble_rejects_a_band_with_no_synthesisable_bin(f_ir, f_uv):
    """`min(floor(f_uv*npts*dt),ceil(npts/2)-1)<ceil(f_ir*npts*dt)`; the Nyquist bin does not count."""

    with pytest.raises(ValueError, match=r'^the band between f_ir and f_uv contains no frequency grid points'):
        _call(f_ir=f_ir, f_uv=f_uv)


def test_a_band_holding_only_the_top_bin_below_nyquist_is_accepted():
    """On an even grid bin `npts/2-1` is the last synthesised one, so `[511, 512]` Hz is legal."""

    np.random.seed(3)
    spectrum = np.fft.fft(_call(f_ir=511.0, f_uv=512.0), axis=1)
    magnitude = np.abs(spectrum[:, : NPTS // 2 + 1])
    assert np.all(magnitude[:, 511] > 0.0)
    assert np.max(np.delete(magnitude, 511, axis=1)) < 1e-10 * float(np.max(magnitude))


@pytest.mark.parametrize(
    'spelling',
    [
        pytest.param(lambda v: v, id='python-number'),
        pytest.param(np.float64, id='numpy-float64'),
        pytest.param(np.array, id='zero-d-array'),
        pytest.param(lambda v: np.array([v]), id='one-element-1d'),
        pytest.param(lambda v: np.array([[v]]), id='one-by-one-2d'),
    ],
)
def test_every_scalar_spelling_is_one_input(spelling):
    """`isscalar` counts elements, and an integral double is a legal `npts` and `ntraj`."""

    np.random.seed(5)
    reference = pink_noise(AMP, DT, NPTS, 2, F_IR, F_UV)
    np.random.seed(5)
    spelled = pink_noise(
        spelling(AMP),
        spelling(DT),
        spelling(float(NPTS)),
        spelling(2.0),
        spelling(F_IR),
        spelling(F_UV),
    )
    assert np.array_equal(spelled, reference)


def test_integer_typed_counts_are_accepted():
    """numpy integer counts give the double-input answer: a deliberate Python-side choice, not `.m` behaviour.

    numpy integer scalars are numeric and real, so they pass the `npts` and
    `ntraj` clauses, and `pink_noise` then reads every scalar as a Python number. In
    the `.m` an integer-class `npts` also passes grumble, but MATLAB integer-class
    arithmetic makes `npts*dt`, `freqs` and `2*amp^2./(freqs(band)*npts*dt)`
    integer-class, and on this grid that quotient rounds to zero. MATLAB would
    therefore not return the double-input answer; whether it errors or returns
    zeros is UNKNOWN, because no MATLAB run was made.
    """

    np.random.seed(5)
    reference = pink_noise(AMP, DT, NPTS, 2, F_IR, F_UV)
    np.random.seed(5)
    assert np.array_equal(pink_noise(AMP, DT, np.int64(NPTS), np.int32(2), F_IR, F_UV), reference)


def test_a_one_ulp_band_off_the_grid_passes_grumble_and_synthesises_nothing():
    """Faithful to the `.m`: grumble counts bins with `floor`/`ceil`, the body with `>=`/`<=`.

    With `f_ir` one ulp above the grid frequency `1/(npts*dt)` and `f_uv` one ulp
    above that, `ceil(f_ir*npts*dt)` and `floor(f_uv*npts*dt)` both round to 1,
    so grumble sees one bin, while `freqs>=f_ir` excludes it. The trajectories
    come back identically zero, and this test is
    there to notice if upstream ever changes the rule.
    """

    npts, dt = 6, 0.1
    f_ir = math.nextafter(1 / (npts * dt), math.inf)
    f_uv = math.nextafter(f_ir, math.inf)
    np.random.seed(0)
    trajs = pink_noise(AMP, dt, npts, 2, f_ir, f_uv)
    assert trajs.shape == (2, npts)
    assert np.all(trajs == 0.0)
