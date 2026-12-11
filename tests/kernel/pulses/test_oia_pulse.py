"""Tests for kernel/pulses/oia_pulse.py.

Expected values come from three places, none of them this port's own output:

* identities that follow from Tannus and Garwood, J. Magn. Reson. A 120, 133 (1996). The pulse is adiabatic at
  the same rate at every instant when the sweep rate is proportional to the squared amplitude (their Eq. 6), so
  amps**2 / (2*pi*d(frqs)/dt) is one number for the whole pulse, and the calibration makes that number 2*pi, the
  value of the chirp that chirp_pulse returns. The closed-form sweeps of their Table 1, the chirp limit, the
  pulse energy and a Bloch-equation inversion profile are consequences;
* MATLAB R2025b running oia_pulse.m on the same input, on 2026-11-26: the pinned waveforms, the point counts at
  which the sampling check refuses, and what the envelope and the arguments may be;
* the function's documented contract: seven outputs, their lengths, and the refusals.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline
from scipy.special import erf

from spintropy import chirp_pulse, oia_pulse

# The pulse of the paper's Figure 1: a 50 kHz sweep in 2 ms
NPTS, DUR, BWIDTH = 1000, 2e-3, 50e3

# The 1% edge truncation of the paper's Table 1
BETA_HS = np.arccosh(1 / 0.01)
BETA_GAUSS = np.sqrt(2 * np.log(100))
BETA_LORENTZ = 99.0


def lorentz(tau):
    return 1 / (1 + BETA_LORENTZ * tau**2)


def hyperbolic_secant(tau):
    return 1 / np.cosh(BETA_HS * tau)


def gauss(tau):
    return np.exp(-np.log(100) * tau**2)


def hanning(tau):
    return (1 + np.cos(np.pi * tau)) / 2


def hyperbolic_secant_8(tau):
    return 1 / np.cosh(BETA_HS * tau**8)


def sine_40(tau):
    return 1 - np.abs(np.sin(np.pi * tau / 2)) ** 40


def hand_drawn(tau):
    return (1 - tau**2) * (1.3 + np.sin(2 * tau))


def constant(tau):
    return np.ones(tau.shape)


TABLE_1 = [lorentz, hyperbolic_secant, gauss, hanning, hyperbolic_secant_8, sine_40]
EVEN_ENVELOPES = [*TABLE_1, constant]
ALL_ENVELOPES = [*TABLE_1, hand_drawn, constant]


def _bloch_mz(Cx, Cy, durs, offsets_hz):
    """Longitudinal magnetisation after the pulse, from +z, by piecewise-constant rotations of the Bloch vector."""
    magnetisation = np.zeros((offsets_hz.size, 3))
    magnetisation[:, 2] = 1.0
    for control_x, control_y, duration in zip(Cx, Cy, durs, strict=True):
        field = np.column_stack(
            [np.full(offsets_hz.size, control_x), np.full(offsets_hz.size, control_y), 2 * np.pi * offsets_hz]
        )
        rate = np.linalg.norm(field, axis=1)
        axis = field / np.where(rate > 0, rate, 1.0)[:, None]
        angle = (rate * duration)[:, None]
        along = np.sum(axis * magnetisation, axis=1)[:, None]
        magnetisation = (
            magnetisation * np.cos(angle)
            + np.cross(axis, magnetisation) * np.sin(angle)
            + axis * along * (1 - np.cos(angle))
        )
    return magnetisation[:, 2]


class TestTheAdiabaticityCondition:
    """The sweep rate follows the squared amplitude, so the adiabaticity factor is the same throughout the pulse."""

    @pytest.mark.parametrize('envelope', ALL_ENVELOPES)
    def test_the_sweep_rate_is_proportional_to_the_squared_amplitude(self, envelope):
        _, _, _, ints, amps, _, frqs = oia_pulse(NPTS, DUR, BWIDTH, envelope)
        # Over one interval the frequency advances by the interval's mean squared amplitude over (2*pi)**2
        mean_square = (amps[:-1] ** 2 + amps[1:] ** 2) / 2
        np.testing.assert_allclose(np.diff(frqs), mean_square * ints / (2 * np.pi) ** 2, rtol=1e-9, atol=1e-12 * BWIDTH)

    @pytest.mark.parametrize('envelope', ALL_ENVELOPES)
    def test_the_adiabaticity_factor_is_that_of_the_chirp(self, envelope):
        _, _, _, ints, amps, _, frqs = oia_pulse(NPTS, DUR, BWIDTH, envelope)
        _, _, _, chirp_ints, chirp_amps, _, chirp_frqs = chirp_pulse(NPTS, DUR, BWIDTH, 0, 'smoothed')
        chirp_factor = chirp_amps[0] ** 2 * chirp_ints / (2 * np.pi * np.diff(chirp_frqs))
        np.testing.assert_allclose(chirp_factor, 2 * np.pi, rtol=1e-9)
        # Only where the sweep is fast enough for the difference of two frequencies to be well resolved
        resolved = np.diff(frqs) > 1e-6 * BWIDTH / NPTS
        assert np.count_nonzero(resolved) > NPTS // 4
        factor = ((amps[:-1] ** 2 + amps[1:] ** 2) / 2 * ints)[resolved] / (2 * np.pi * np.diff(frqs)[resolved])
        np.testing.assert_allclose(factor, 2 * np.pi, rtol=1e-6)

    @pytest.mark.parametrize('envelope', ALL_ENVELOPES)
    def test_the_pulse_energy_does_not_depend_on_the_envelope(self, envelope):
        # The integral of amps**2 over the pulse is the adiabaticity factor times the sweep width, (2*pi)**2*bwidth
        _, _, _, ints, amps, _, _ = oia_pulse(NPTS, DUR, BWIDTH, envelope)
        energy = np.sum((amps[:-1] ** 2 + amps[1:] ** 2) / 2 * ints)
        np.testing.assert_allclose(energy, (2 * np.pi) ** 2 * BWIDTH, rtol=1e-12)

    def test_the_peak_amplitude_of_the_hyperbolic_secant_pulse(self):
        # The integral of sech(beta*tau)**2 over [-1,1] is 2*tanh(beta)/beta, and the grid's centre is the peak
        npts = 20001
        _, _, _, _, amps, _, _ = oia_pulse(npts, DUR, BWIDTH, hyperbolic_secant)
        expected = 2 * np.pi * np.sqrt(BWIDTH * BETA_HS / (DUR * np.tanh(BETA_HS)))
        np.testing.assert_allclose(amps[npts // 2], expected, rtol=1e-7)
        assert amps[npts // 2] == np.max(amps)


class TestTheFrequencySweep:
    """The sweep runs from -bwidth/2 to +bwidth/2 and is the normalised integral of the squared envelope."""

    @pytest.mark.parametrize('envelope', ALL_ENVELOPES)
    def test_it_runs_from_minus_to_plus_half_the_bandwidth_and_never_turns_back(self, envelope):
        _, _, _, _, _, _, frqs = oia_pulse(NPTS, DUR, BWIDTH, envelope)
        assert frqs[0] == -BWIDTH / 2
        assert frqs[-1] == BWIDTH / 2
        assert np.all(np.diff(frqs) >= 0)

    @pytest.mark.parametrize(
        ('envelope', 'closed_form'),
        [
            (hyperbolic_secant, lambda tau: np.tanh(BETA_HS * tau) / np.tanh(BETA_HS)),
            (
                lambda tau: np.exp(-(BETA_GAUSS**2) * tau**2 / 2),
                lambda tau: erf(BETA_GAUSS * tau) / erf(BETA_GAUSS),
            ),
            (
                lorentz,
                lambda tau: (
                    (tau / (1 + BETA_LORENTZ * tau**2) + np.arctan(np.sqrt(BETA_LORENTZ) * tau) / np.sqrt(BETA_LORENTZ))
                    / (1 / (1 + BETA_LORENTZ) + np.arctan(np.sqrt(BETA_LORENTZ)) / np.sqrt(BETA_LORENTZ))
                ),
            ),
            (hanning, lambda tau: tau + (4 / (3 * np.pi)) * np.sin(np.pi * tau) * (1 + np.cos(np.pi * tau) / 4)),
        ],
        ids=['HS', 'Gauss', 'Lorentz', 'Hanning'],
    )
    def test_the_closed_form_sweeps_of_table_1(self, envelope, closed_form):
        tau = np.linspace(-1, 1, 20001)
        _, _, _, _, _, _, frqs = oia_pulse(tau.size, DUR, BWIDTH, envelope)
        np.testing.assert_allclose(2 * frqs / BWIDTH, closed_form(tau), rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize('envelope', EVEN_ENVELOPES)
    @pytest.mark.parametrize('npts', [1000, 1001])
    def test_an_even_envelope_gives_an_odd_sweep_and_an_even_waveform(self, envelope, npts):
        Cx, Cy, _, _, amps, phis, frqs = oia_pulse(npts, DUR, BWIDTH, envelope)
        np.testing.assert_array_equal(amps, amps[::-1])
        np.testing.assert_allclose(frqs, -frqs[::-1], rtol=0, atol=1e-10 * BWIDTH)
        np.testing.assert_allclose(phis, phis[::-1], rtol=0, atol=1e-10 * np.max(np.abs(phis)))
        np.testing.assert_allclose(Cx, Cx[::-1], rtol=0, atol=1e-9 * np.max(amps))
        np.testing.assert_allclose(Cy, Cy[::-1], rtol=0, atol=1e-9 * np.max(amps))


class TestThePhase:
    """The phase is the integral of the frequency, and is zero at the centre of the pulse."""

    @pytest.mark.parametrize('envelope', ALL_ENVELOPES)
    def test_the_phase_advances_by_the_trapezoid_of_the_frequency(self, envelope):
        _, _, _, ints, _, phis, frqs = oia_pulse(NPTS, DUR, BWIDTH, envelope)
        expected = 2 * np.pi * ints * (frqs[:-1] + frqs[1:]) / 2
        np.testing.assert_allclose(np.diff(phis), expected, rtol=1e-9, atol=1e-12 * np.max(np.abs(phis)))

    @pytest.mark.parametrize('envelope', ALL_ENVELOPES)
    def test_an_odd_point_count_has_zero_phase_at_its_middle_point(self, envelope):
        npts = 1001
        _, _, _, _, _, phis, _ = oia_pulse(npts, DUR, BWIDTH, envelope)
        assert np.max(np.abs(phis)) > 10
        assert abs(phis[npts // 2]) < 1e-12 * np.max(np.abs(phis))

    @pytest.mark.parametrize('envelope', ALL_ENVELOPES)
    def test_an_even_point_count_has_zero_phase_between_its_two_middle_points(self, envelope):
        _, _, _, ints, _, phis, _ = oia_pulse(NPTS, DUR, BWIDTH, envelope)
        time = np.concatenate([[0.0], np.cumsum(ints)]) - DUR / 2
        # A second implementation of the cubic spline through the same points, not-a-knot at both ends
        central_phase = make_interp_spline(time, phis, k=3)(0.0)
        assert np.max(np.abs(phis)) > 10
        assert abs(central_phase) < 1e-10 * np.max(np.abs(phis))

    def test_the_polar_and_the_cartesian_outputs_are_one_waveform(self):
        Cx, Cy, _, _, amps, phis, _ = oia_pulse(NPTS, DUR, BWIDTH, hand_drawn)
        np.testing.assert_allclose(Cx, amps * np.cos(phis), rtol=0, atol=1e-11 * np.max(amps))
        np.testing.assert_allclose(Cy, amps * np.sin(phis), rtol=0, atol=1e-11 * np.max(amps))


class TestTheChirpLimit:
    """A constant envelope gives the chirp: a linear sweep, a quadratic phase and a flat amplitude."""

    @pytest.mark.parametrize('npts', [1000, 1001])
    def test_a_constant_envelope_gives_the_closed_form_chirp(self, npts):
        _, _, _, ints, amps, phis, frqs = oia_pulse(npts, DUR, BWIDTH, constant)
        time = np.linspace(-0.5, 0.5, npts)
        np.testing.assert_allclose(amps, 2 * np.pi * np.sqrt(BWIDTH / DUR), rtol=1e-13)
        np.testing.assert_allclose(frqs, BWIDTH * time, rtol=0, atol=1e-12 * BWIDTH)
        np.testing.assert_allclose(phis, np.pi * DUR * BWIDTH * time**2, rtol=0, atol=1e-12 * np.pi * DUR * BWIDTH)
        np.testing.assert_allclose(ints, DUR / (npts - 1), rtol=1e-12)

    @pytest.mark.parametrize('npts', [1000, 1001])
    def test_a_constant_envelope_coincides_with_chirp_pulse(self, npts):
        ours = oia_pulse(npts, DUR, BWIDTH, constant)
        chirp = chirp_pulse(npts, DUR, BWIDTH, 0, 'smoothed')
        amplitude = 2 * np.pi * np.sqrt(BWIDTH / DUR)
        scales = [amplitude, amplitude, DUR, DUR, amplitude, np.pi * DUR * BWIDTH / 4, BWIDTH]
        for our_output, chirp_output, scale in zip(ours, chirp, scales, strict=True):
            np.testing.assert_allclose(our_output, chirp_output, rtol=0, atol=1e-9 * scale)


class TestTheScaleOfTheEnvelopeDoesNotMatter:
    """The envelope is normalised to unit peak before it is squared."""

    @pytest.mark.parametrize(('scale', 'peak_squared'), [(3.0, 9.0), (1e-200, 0.0), (1e200, np.inf)])
    def test_a_scaled_envelope_gives_the_same_pulse(self, scale, peak_squared):
        # The square of the smallest of these peaks underflows to zero, and that of the largest overflows
        with np.errstate(over='ignore', under='ignore'):
            assert np.float64(scale) ** 2 == peak_squared
        reference = oia_pulse(NPTS, DUR, BWIDTH, hyperbolic_secant)
        scaled = oia_pulse(NPTS, DUR, BWIDTH, lambda tau: scale * hyperbolic_secant(tau))
        peak = np.max(reference[4])
        scales = [peak, peak, DUR, DUR, peak, np.max(np.abs(reference[5])), BWIDTH]
        for scaled_output, reference_output, output_scale in zip(scaled, reference, scales, strict=True):
            assert np.all(np.isfinite(scaled_output))
            np.testing.assert_allclose(scaled_output, reference_output, rtol=0, atol=1e-11 * output_scale)


class TestInversion:
    """Each pulse inverts a spin inside its bandwidth and leaves one outside it alone, by the Bloch equations."""

    @pytest.mark.parametrize('envelope', [*TABLE_1, hand_drawn])
    def test_inversion_inside_the_bandwidth_and_none_outside(self, envelope):
        Cx, Cy, durs, _, _, _, _ = oia_pulse(NPTS, DUR, BWIDTH, envelope)
        inside = _bloch_mz(Cx, Cy, durs, np.linspace(-0.8, 0.8, 17) * BWIDTH / 2)
        outside = _bloch_mz(Cx, Cy, durs, np.array([-1.3, 1.3]) * BWIDTH / 2)
        assert np.all(inside < -0.98)
        assert np.all(outside > 0.9)

    def test_an_amplitude_far_below_the_calibration_does_not_invert(self):
        # The control for the test above: the same sweep at a hundredth of the amplitude barely moves the spin
        Cx, Cy, durs, _, _, _, _ = oia_pulse(NPTS, DUR, BWIDTH, hyperbolic_secant)
        weak = _bloch_mz(Cx / 100, Cy / 100, durs, np.linspace(-0.8, 0.8, 17) * BWIDTH / 2)
        assert np.all(weak > 0.9)


# MATLAB's outputs, R2025b, oia_pulse(8,1e-3,4e3,@(tau)exp(-log(100)*tau.^2)), all seven requested
# fmt: off
GAUSS_8_MATLAB = {
    'Cx': [27.460672319906127, -2207.2253777773603, 2308.6939731374505, 20882.18212898123,
           20882.18212898123, 2308.6939731374505, -2207.22537777736, 27.46067231990592],
    'Cy': [-230.92377528115077, 225.91507133906924, 9710.244708272794, 3473.2512736484246,
           3473.2512736484246, 9710.244708272794, 225.91507133907123, -230.9237752811508],
    'durs': [0.000125, 0.000125, 0.000125, 0.000125, 0.000125, 0.000125, 0.000125, 0.000125],
    'ints': [0.0001428571428571429, 0.00014285714285714281, 0.00014285714285714284, 0.00014285714285714284,
             0.00014285714285714284, 0.00014285714285714281, 0.0001428571428571429],
    'amps': [232.5508084577662, 2218.7567437108887, 9980.927820405324, 21169.057722956008,
             21169.057722956008, 9980.927820405324, 2218.7567437108887, 232.5508084577662],
    'phis': [4.830749758392355, 3.0395953237033932, 1.3373717690877989, 0.16481726717040512,
             0.16481726717040512, 1.3373717690877989, 3.0395953237033924, 4.830749758392354],
    'frqs': [-2000.0, -1990.995149704047, -1801.8469517993542, -810.8028785479653,
             810.8028785479648, 1801.8469517993537, 1990.9951497040468, 2000.0],
}

# MATLAB's outputs, R2025b, oia_pulse(9,1e-3,4e3,@(tau)(1-tau.^2).*(1.3+sin(2*tau))), all seven requested
HAND_DRAWN_9_MATLAB = {
    'Cx': [0.0, -710.3904507608432, -3714.058069067536, 3232.81570987396, 15584.521427955617,
           16401.841494100318, 18155.165880494464, 8979.134633718693, 0.0],
    'Cy': [0.0, -1418.6498238859922, 1789.4557022947495, 8637.116229630612, 0.0,
           -11442.315372551973, -6411.779869506224, 8035.842616701545, 0.0],
    'durs': [0.00011111111111111112] * 9,
    'ints': [0.000125] * 8,
    'amps': [0.0, 1586.5755309294136, 4122.666497654263, 9222.303084271109, 15584.521427955617,
             19998.67459314567, 19254.11564427916, 12049.880718531751, 0.0],
    'phis': [5.817372049495339, 4.248140677039061, 2.692605845059281, 1.2126452741406304, 0.0,
             -0.609129434046296, -0.33949215580172787, 0.7300159323901587, 2.2105417978315605],
    'frqs': [-2000.0, -1996.014876500733, -1965.1220460785116, -1803.5666010063958, -1284.4092325377296,
             -266.72613404205634, 953.3518248335406, 1770.128157766484, 2000.0],
}

# MATLAB's outputs, R2025b, oia_pulse(3,1,0.5,@(tau)exp(-log(100)*tau.^2)): the spline through three points
GAUSS_3_MATLAB = {
    'Cx': [0.05804616080730231, 6.282871171474209, 0.05804616080730231],
    'Cy': [0.02404350705007422, 0.0, 0.02404350705007422],
    'durs': [0.3333333333333333, 0.3333333333333333, 0.3333333333333333],
    'ints': [0.5, 0.5],
    'amps': [0.06282871171474207, 6.282871171474209, 0.06282871171474207],
    'phis': [0.39269908169872414, 0.0, 0.39269908169872414],
    'frqs': [-0.25, 0.0, 0.25],
}

# MATLAB's outputs, R2025b, oia_pulse(2,1,0.5,@(tau)exp(-log(100)*tau.^2)): the spline through two points
GAUSS_2_MATLAB = {
    'Cx': [4.442882938158366, 4.442882938158366],
    'Cy': [0.0, 0.0],
    'durs': [0.5, 0.5],
    'ints': [1.0],
    'amps': [4.442882938158366, 4.442882938158366],
    'phis': [0.0, 0.0],
    'frqs': [-0.25, 0.25],
}
# fmt: on

OUTPUT_NAMES = ('Cx', 'Cy', 'durs', 'ints', 'amps', 'phis', 'frqs')


class TestAgainstMatlab:
    """The waveform MATLAB returns for the same input, element for element."""

    @pytest.mark.parametrize(
        ('arguments', 'reference'),
        [
            ((8, 1e-3, 4e3, gauss), GAUSS_8_MATLAB),
            ((9, 1e-3, 4e3, hand_drawn), HAND_DRAWN_9_MATLAB),
            ((3, 1, 0.5, gauss), GAUSS_3_MATLAB),
            ((2, 1, 0.5, gauss), GAUSS_2_MATLAB),
        ],
        ids=['gauss, 8 points', 'hand drawn, 9 points', 'gauss, 3 points', 'gauss, 2 points'],
    )
    def test_every_output_is_matlabs(self, arguments, reference):
        outputs = oia_pulse(*arguments)
        for name, output in zip(OUTPUT_NAMES, outputs, strict=True):
            expected = np.array(reference[name])
            np.testing.assert_allclose(
                output, expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)), err_msg=name
            )

    @pytest.mark.parametrize('envelope', ALL_ENVELOPES)
    def test_the_sampling_check_first_accepts_102_points_as_matlab_does(self, envelope):
        # MATLAB, asked for two outputs at the paper's 50 kHz in 2 ms, refused every envelope here below 102
        # points and accepted each from 102 on; at 101 the largest phase jump is pi but for rounding
        for npts in (50, 100, 101):
            with pytest.raises(ValueError, match='insufficient number of points to sample the pulse'):
                oia_pulse(npts, DUR, BWIDTH, envelope)
        for npts in (102, 103, 150, 400):
            assert len(oia_pulse(npts, DUR, BWIDTH, envelope)) == 7

    def test_a_phase_jump_of_exactly_pi_is_accepted_and_one_ulp_more_is_refused(self):
        # Two points of a constant envelope: the one jump is 2*pi*(bwidth/2)*dur, which MATLAB accepts at pi
        assert len(oia_pulse(2, 1, 1, constant)) == 7
        with pytest.raises(ValueError, match='insufficient number of points'):
            oia_pulse(2, 1, 1 + np.finfo(float).eps, constant)


class TestTheSamplingCheck:
    """Too few points for the Cartesian waveform is an error by default and a warning with cartesian_only=False."""

    def test_an_undersampled_pulse_is_refused_by_default(self):
        with pytest.raises(ValueError, match='insufficient number of points to sample the pulse'):
            oia_pulse(20, DUR, BWIDTH, hyperbolic_secant)

    def test_an_undersampled_pulse_is_refused_with_cartesian_only_true(self):
        with pytest.raises(ValueError, match='insufficient number of points to sample the pulse'):
            oia_pulse(20, DUR, BWIDTH, hyperbolic_secant, cartesian_only=True)

    def test_cartesian_only_false_warns_and_returns_the_pulse(self):
        with pytest.warns(UserWarning, match='insufficient number of points'):
            outputs = oia_pulse(20, DUR, BWIDTH, hyperbolic_secant, cartesian_only=False)
        assert len(outputs) == 7
        assert outputs[6][0] == -BWIDTH / 2
        assert outputs[6][-1] == BWIDTH / 2
        np.testing.assert_array_equal(outputs[4], outputs[4][::-1])

    def test_the_flag_changes_no_output_and_an_adequate_pulse_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            strict = oia_pulse(NPTS, DUR, BWIDTH, hand_drawn, cartesian_only=True)
            lax = oia_pulse(NPTS, DUR, BWIDTH, hand_drawn, cartesian_only=False)
        for strict_output, lax_output in zip(strict, lax, strict=True):
            np.testing.assert_array_equal(strict_output, lax_output)

    def test_the_check_reads_the_larger_frequency_of_each_interval_not_their_mean(self):
        # With two points the frequencies are -bwidth/2 and +bwidth/2: their mean is zero and would never refuse
        with pytest.raises(ValueError, match='insufficient number of points'):
            oia_pulse(2, 1, 1.01, constant)
        # With three points of a constant envelope, each interval's larger frequency is bwidth/2
        with pytest.raises(ValueError, match='insufficient number of points'):
            oia_pulse(3, 1, 2.01, constant)
        assert len(oia_pulse(3, 1, 2, constant)) == 7

    @pytest.mark.parametrize('flag', [None, 0, 1, 'no'])
    def test_a_cartesian_only_that_is_not_a_boolean_is_refused(self, flag):
        with pytest.raises(ValueError, match='cartesian_only must be True or False'):
            oia_pulse(NPTS, DUR, BWIDTH, hyperbolic_secant, cartesian_only=flag)


class TestTheEnvelopeFunction:
    """What the envelope function is handed, and what it may return."""

    @pytest.mark.parametrize('npts', [2, 6, 7, 1000])
    def test_it_is_handed_the_normalised_times_from_minus_one_to_one(self, npts):
        seen = []

        def recording(tau):
            seen.append(tau)
            return np.ones(tau.shape)

        oia_pulse(npts, 1, 0.5, recording)
        assert len(seen) == 1
        (tau,) = seen
        assert isinstance(tau, np.ndarray)
        assert tau.shape == (npts,)
        assert tau.dtype == np.float64
        assert tau[0] == -1.0
        assert tau[-1] == 1.0
        np.testing.assert_array_equal(tau, -tau[::-1])
        np.testing.assert_allclose(tau, np.linspace(-1, 1, npts), rtol=0, atol=1e-15)
        if npts % 2 == 1:
            assert tau[npts // 2] == 0.0

    @pytest.mark.parametrize(
        'envelope',
        [
            lambda tau: np.ones((tau.size, 1)),
            lambda tau: np.ones((1, tau.size)),
            lambda tau: np.ones(tau.shape, dtype=np.int32),
            lambda tau: np.ones(tau.shape, dtype=bool),
            lambda tau: np.ones(tau.shape, dtype=complex),
            lambda tau: np.ones(3),
            lambda tau: 1.0,
            lambda tau: [1.0] * tau.size,
            lambda tau: np.full(tau.shape, np.nan),
            lambda tau: np.full(tau.shape, np.inf),
            lambda tau: -np.ones(tau.shape),
            lambda tau: np.cos(np.pi * tau) + 0.5,
            lambda tau: np.zeros(tau.shape),
            lambda tau: np.abs(tau),
        ],
        ids=[
            'a column',
            'a 2-D row',
            'int32',
            'boolean',
            'complex',
            'three elements',
            'a scalar',
            'a list',
            'NaN',
            'Inf',
            'negative',
            'one negative',
            'all zero',
            'an interior zero',
        ],
    )
    def test_a_bad_return_value_is_refused(self, envelope):
        with pytest.raises(ValueError, match='am_fun must return a row of non-negative finite floating-point numbers'):
            oia_pulse(11, 1, 1, envelope)

    def test_an_envelope_that_vanishes_at_both_ends_is_accepted(self):
        _, _, _, _, amps, _, frqs = oia_pulse(11, 1, 1, lambda tau: 1 - np.abs(tau))
        assert amps[0] == 0.0
        assert amps[-1] == 0.0
        assert np.all(amps[1:-1] > 0)
        assert frqs[0] == -0.5
        assert frqs[-1] == 0.5

    def test_two_points_that_both_vanish_are_refused_and_one_that_vanishes_is_accepted(self):
        with pytest.raises(ValueError, match='am_fun must return'):
            oia_pulse(2, 1, 0.5, lambda tau: 1 - np.abs(tau))
        _, _, _, _, amps, _, frqs = oia_pulse(2, 1, 0.5, lambda tau: (1 + tau) / 2)
        assert amps[0] == 0.0
        assert amps[1] > 0
        np.testing.assert_array_equal(frqs, [-0.25, 0.25])


class TestTheOutputs:
    """Seven outputs on every path, with the documented lengths."""

    @pytest.mark.parametrize('npts', [2, 3, 10, 1001])
    def test_seven_vectors_of_the_documented_lengths(self, npts):
        outputs = oia_pulse(npts, 1e-3, 500, gauss)
        assert isinstance(outputs, tuple)
        assert len(outputs) == 7
        for name, output in zip(OUTPUT_NAMES, outputs, strict=True):
            assert isinstance(output, np.ndarray), name
            assert output.dtype == np.float64, name
            assert output.shape == ((npts - 1,) if name == 'ints' else (npts,)), name
            assert np.all(np.isfinite(output)), name

    def test_the_slices_and_the_intervals_both_add_up_to_the_duration(self):
        _, _, durs, ints, _, _, _ = oia_pulse(NPTS, DUR, BWIDTH, gauss)
        np.testing.assert_allclose(durs, DUR / NPTS, rtol=1e-15)
        np.testing.assert_allclose(np.sum(durs), DUR, rtol=1e-13)
        np.testing.assert_allclose(np.sum(ints), DUR, rtol=1e-13)
        np.testing.assert_allclose(ints, DUR / (NPTS - 1), rtol=1e-12)

    @pytest.mark.parametrize('as_number', [float, np.float64, np.float32, np.int64])
    def test_a_whole_number_point_count_of_any_real_type_gives_the_same_pulse(self, as_number):
        expected = oia_pulse(100, 1e-3, 1e4, gauss)
        actual = oia_pulse(as_number(100), 1e-3, 1e4, gauss)
        for actual_output, expected_output in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(actual_output, expected_output)

    def test_integer_duration_and_bandwidth_give_the_floating_point_pulse(self):
        expected = oia_pulse(10, 1.0, 2.0, gauss)
        actual = oia_pulse(10, 1, 2, gauss)
        for actual_output, expected_output in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(actual_output, expected_output)


class TestGrumble:
    """The arguments' validation, with the messages of the MATLAB function."""

    @pytest.mark.parametrize(
        'npts', [1, 0, -5, 2.5, np.nan, np.inf, True, [10, 10], np.array([10.0]), 10 + 0j, '10', None]
    )
    def test_a_bad_point_count_is_refused(self, npts):
        with pytest.raises(ValueError, match='npts must be a finite real floating-point integer greater than 1'):
            oia_pulse(npts, 1, 1, constant)

    @pytest.mark.parametrize('dur', [0, -1, np.inf, np.nan, True, [1, 1], 1 + 0j, '1', None])
    def test_a_bad_duration_is_refused(self, dur):
        with pytest.raises(ValueError, match='dur must be a finite positive real floating-point number'):
            oia_pulse(10, dur, 1, constant)

    @pytest.mark.parametrize('bwidth', [0, -1, np.inf, np.nan, True, [1, 1], 1 + 0j, '1', None])
    def test_a_bad_bandwidth_is_refused(self, bwidth):
        with pytest.raises(ValueError, match='bwidth must be a finite positive real floating-point number'):
            oia_pulse(10, 1, bwidth, constant)

    @pytest.mark.parametrize('am_fun', ['sech', None, np.ones(10), 1.0])
    def test_an_envelope_that_is_not_callable_is_refused(self, am_fun):
        with pytest.raises(ValueError, match='am_fun must be a function handle'):
            oia_pulse(10, 1, 1, am_fun)

    def test_the_smallest_point_count_is_two(self):
        Cx, Cy, durs, ints, amps, phis, frqs = oia_pulse(2, 1, 1, constant)
        np.testing.assert_array_equal(frqs, [-0.5, 0.5])
        np.testing.assert_array_equal(ints, [1.0])
        np.testing.assert_array_equal(durs, [0.5, 0.5])
        np.testing.assert_allclose(amps, 2 * np.pi, rtol=1e-15)
