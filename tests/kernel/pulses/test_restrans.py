"""Parity tests for kernel/pulses/restrans.py against a MATLAB golden.

`restrans.m` heterodynes with
`lowpass(x, 1, 64, ImpulseResponse="iir", Steepness=0.95)`. Measured on
R2025b, `lowpass` with those arguments resolves to an **order-5 elliptic**
design (Fpass 1 Hz, Fstop 2.829 Hz at Fs 64 Hz, 0.1 dB ripple, 60 dB
attenuation), applied with zero phase. A fixed 4th-order Butterworth in its
place moves the output by 1.4% of its amplitude.

Three things had to be measured rather than assumed, and all three are pinned here:

- **`lowpass()` gives exactly what `filtfilt` gives on the second-order
  sections.** Against `lowpass`'s own output the difference was exactly 0 for
  `filtfilt(sos,1,x)`, and 0.39 / 0.25 / 0.39 (on amplitude 0.998) for
  `sosfilt(sos,x)`, `filtfilt(b,a,x)` and `filter(b,a,x)`.
- **MATLAB's `filtfilt` agrees with scipy's `sosfiltfilt` run ONE SECTION AT A
  TIME, and not with one run over the whole cascade.** Whole-cascade
  `sosfiltfilt` is off by 25% of amplitude at every padding length tried.
  Per-section with `padlen=15` matches to 2.2e-14. The section ORDER is
  load-bearing for the edge transients: MATLAB's order matches to 2.2e-14,
  reversed is off by 29%.
- **Where 'pwc' slices meet on the circuit grid.** A grid point on a slice
  boundary, or within an ulp of one, takes the slice that `interp1`'s
  'nearest' gives it, on the grid MATLAB's own `linspace` builds. Each half
  moves the output on its own: on six unequal slices, scipy's 'nearest' on
  MATLAB's grid missed MATLAB's output by 1.1e-2 of its amplitude, and
  `interp1`'s rule on `np.linspace`'s grid by 7.9e-3.

Golden: `tests/reference_data/filter_reference.json`, written by a MATLAB
R2025b script.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.signal import butter, sosfilt, sosfiltfilt

from _reference import load_reference
from spintropy import kfigure
from spintropy.kernel.pulses import restrans as module
from spintropy.kernel.pulses.restrans import restrans


@pytest.fixture(scope='module')
def ref():
    return load_reference('filter_reference')


class TestTheFilterIsMatlabs:
    """`lowpass(...,1,64,ImpulseResponse="iir",Steepness=0.95)`."""

    def test_the_sections_are_matlabs_to_the_last_bit(self, ref):
        expected = np.asarray(ref['lowpass']['sos'], dtype=float)
        assert module._LOWPASS_SOS.shape == expected.shape == (3, 6)
        assert np.array_equal(module._LOWPASS_SOS, expected)

    def test_it_is_an_order_five_elliptic_and_not_a_butterworth(self, ref):
        """What Steepness=0.95 actually resolves to, recorded from R2025b."""
        assert ref['lowpass']['design_method'] == 'ellip'
        assert ref['lowpass']['order'] == 5
        assert ref['lowpass']['is_fir'] == 0
        assert ref['lowpass']['stopband_frequency'] == pytest.approx(2.829)
        assert ref['lowpass']['passband_ripple_db'] == pytest.approx(0.1)
        assert ref['lowpass']['stopband_atten_db'] == pytest.approx(60.0)

    def test_the_sections_are_already_scaled(self, ref):
        """A digitalFilter has no ScaleValues, so there is no gain to apply.

        The product of the leading numerator coefficients must therefore be
        the transfer function's own leading coefficient.
        """
        b0 = float(np.asarray(ref['lowpass']['b'], dtype=float)[0])
        assert np.prod(module._LOWPASS_SOS[:, 0]) == pytest.approx(b0, rel=1e-14)


class TestTheApplicationIsMatlabs:
    """Per-section zero-phase filtering with a 15-sample edge transient."""

    def test_the_lowpass_helper_reproduces_matlab_lowpass(self, ref):
        lp = ref['lowpass']
        got = module._lowpass(np.asarray(lp['x'], dtype=float))
        want = np.asarray(lp['y'], dtype=float)
        assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-13

    def test_whole_cascade_sosfiltfilt_does_not(self, ref):
        """Negative control on the per-section loop, which looks redundant."""
        lp = ref['lowpass']
        x = np.asarray(lp['x'], dtype=float)
        want = np.asarray(lp['y'], dtype=float)
        got = sosfiltfilt(module._LOWPASS_SOS, x)
        assert np.max(np.abs(got - want)) / np.max(np.abs(want)) > 0.2

    def test_the_section_order_is_load_bearing(self, ref):
        """Reversing the sections is not a no-op, so the table order stays."""
        lp = ref['lowpass']
        x = np.asarray(lp['x'], dtype=float)
        want = np.asarray(lp['y'], dtype=float)
        out = x
        for section in module._LOWPASS_SOS[::-1]:
            out = sosfiltfilt(section.reshape(1, 6), out, padlen=module._LOWPASS_PADLEN)
        assert np.max(np.abs(out - want)) / np.max(np.abs(want)) > 0.2

    def test_the_filter_is_zero_phase(self, ref):
        """A single forward pass is what the golden's negative control holds."""
        lp = ref['lowpass']
        x = np.asarray(lp['x'], dtype=float)
        single = sosfilt(module._LOWPASS_SOS, x)
        assert np.max(np.abs(single - np.asarray(lp['y_sosfilt'], dtype=float))) < 1e-12
        assert np.max(np.abs(single - np.asarray(lp['y'], dtype=float))) > 0.2

    def test_the_helper_is_linear(self):
        """It must be, or superposing X and Y through it would be wrong.

        The weights sum to 5, not to 1, so a merely affine operation fails
        this -- the per-section padding is data-derived, which is what makes
        the property worth checking rather than assuming.
        """
        rng = np.random.default_rng(20260730)
        a, b = rng.standard_normal(300), rng.standard_normal(300)
        both = module._lowpass(3.0 * a + 2.0 * b)
        apart = 3.0 * module._lowpass(a) + 2.0 * module._lowpass(b)
        assert np.max(np.abs(both - apart)) < 1e-12


class TestEndToEndAgainstMatlab:
    """`restrans(...)` on the R2025b golden, 'pwl' model."""

    def test_the_distorted_waveform_matches_to_machine_precision(self, ref):
        rt = ref['restrans']
        X, Y, dt = restrans(
            np.asarray(rt['X_user'], dtype=float),
            np.asarray(rt['Y_user'], dtype=float),
            rt['dt_user'],
            rt['omega'],
            rt['Q'],
            rt['model'],
            rt['up_factor'],
        )
        X_m = np.asarray(rt['X'], dtype=float)
        Y_m = np.asarray(rt['Y'], dtype=float)

        assert dt == pytest.approx(rt['dt'], rel=1e-14)
        assert X.shape == X_m.shape and Y.shape == Y_m.shape
        assert np.max(np.abs(X - X_m)) / np.max(np.abs(X_m)) < 1e-12
        assert np.max(np.abs(Y - Y_m)) / np.max(np.abs(Y_m)) < 1e-12

    def test_the_old_butterworth_would_have_failed_this(self, ref, monkeypatch):
        """Guard on the test above: a 4th-order Butterworth misses MATLAB's X by 1.4%."""
        rt = ref['restrans']
        sos = butter(4, 1.0 / 32.0, btype='low', output='sos')
        monkeypatch.setattr(module, '_lowpass', lambda sig: sosfiltfilt(sos, sig))
        X, _, _ = restrans(
            np.asarray(rt['X_user'], dtype=float),
            np.asarray(rt['Y_user'], dtype=float),
            rt['dt_user'],
            rt['omega'],
            rt['Q'],
            rt['model'],
            rt['up_factor'],
        )
        X_m = np.asarray(rt['X'], dtype=float)
        assert np.max(np.abs(X - X_m)) / np.max(np.abs(X_m)) > 1e-3


class TestTheContractAroundTheFilter:
    """restrans.m's own arithmetic around the filter."""

    def test_the_filter_design_does_not_depend_on_dt(self, ref):
        """The 64 in the .m is a literal, NOT out_signal's sampling rate.

        So halving dt_user must not change the filter, only the grid. The
        check is that the helper is a pure function of its argument -- it
        takes no rate at all.
        """
        import inspect

        assert list(inspect.signature(module._lowpass).parameters) == ['signal']

    def test_an_unknown_model_is_refused(self):
        """restrans.m's grumble vets `model`, so the body's own
        `error('unknown signal model.')` is unreachable through the public
        entry point -- upstream keeps the branch anyway, and so does restrans."""
        with pytest.raises(ValueError, match="model must be 'pwc', 'pwl', or 'pwl_tsc'."):
            restrans(np.ones(4), np.ones(4), 1e-5, 2 * np.pi * 1e6, 10.0, 'nonsense', 10)

    def test_an_unusable_up_factor_is_refused(self):
        """`up_factor must be a finite positive real integer.` -- restrans.m grumble."""
        args = (np.ones(4), np.ones(4), 1e-5, 2 * np.pi * 1e6, 10.0, 'pwl')
        for bad in [0, -10, 10.5, np.inf, np.nan, 'lots', [10, 20]]:
            with pytest.raises(ValueError, match='up_factor must be a finite positive real integer.'):
                restrans(*args, bad)

    def test_a_dt_that_breaks_the_rotating_frame_is_refused(self):
        """`dt_user<(pi/omega)` -- restrans.m grumble."""
        omega = 2 * np.pi * 1e6
        with pytest.raises(ValueError, match='rotating frame'):
            restrans(np.ones(4), np.ones(4), 1e-9, omega, 10.0, 'pwl', 10)

    def test_pwl_tsc_shifts_the_time_grid_but_not_the_waveform(self, ref):
        """`circuit_time_grid-2*Q/omega` shifts a grid that restrans returns
        nothing of. So 'pwl' and 'pwl_tsc' must give the same X, Y."""
        rt = ref['restrans']
        args = (
            np.asarray(rt['X_user'], dtype=float),
            np.asarray(rt['Y_user'], dtype=float),
            rt['dt_user'],
            rt['omega'],
            rt['Q'],
        )
        X_a, Y_a, dt_a = restrans(*args, 'pwl', rt['up_factor'])
        X_b, Y_b, dt_b = restrans(*args, 'pwl_tsc', rt['up_factor'])
        assert np.array_equal(X_a, X_b) and np.array_equal(Y_a, Y_b)
        assert dt_a == dt_b


class TestTheCircuitGridIsFlooredLikeMatlabsLinspace:
    """The `.m`'s 'pwc' and 'pwl' circuit grids, `circuit_time_grid=linspace(0,tmax,tmax/dt+1)'`.

    MATLAB's `linspace` takes the floor of a non-integer point count, as the
    values below measure, so the circuit grid has `floor(tmax/dt+1)` points.
    A count of `round(tmax/dt)+1` is one point more whenever
    `frac(tmax/dt) > 0.5`. The extra point rescales the grid, and when it tips
    `floor(numel(X)/(up_factor*numel(X_user)))` it changes the returned `dt`
    and the output length too.

    Both cases have `dt_user=5.009375e-6` and `omega=2*pi*1e6`, so
    `tmax/dt = 320.6` with `tmax = 2*dt_user`: MATLAB builds 321 points, where
    a rounded count gives 322. Every expected value was measured on R2026a.
    """

    OMEGA = 2 * np.pi * 1e6
    DT_USER = 5.009375e-6

    def test_pwc_dt_length_and_waveform_match_matlab(self):
        """MATLAB: `numel(X)=3`, `dt=4.9999999999999996e-06`."""

        X, Y, dt = restrans(np.array([1.0, 1.0]), np.array([0.0, 0.0]), self.DT_USER, self.OMEGA, 10.0, 'pwc', 1)
        # fmt: off
        X_m = np.array([-0.12102707238370949, 0.79605587610852191, 0.6080558576413958])
        Y_m = np.array([-0.030862263358564963, 0.0074192268942638419, 0.075802235340943602])
        # fmt: on
        assert X.shape == Y.shape == (3,)
        assert dt == pytest.approx(4.9999999999999996e-06, rel=1e-15)
        assert np.max(np.abs(X - X_m)) / np.max(np.abs(X_m)) < 1e-12
        assert np.max(np.abs(Y - Y_m)) / np.max(np.abs(X_m)) < 1e-12

    def test_pwl_length_and_waveform_match_matlab(self):
        """MATLAB: `numel(X)=3`, `dt=3.34375e-06`."""

        X, Y, dt = restrans(
            np.array([1.0, 2.0, 1.0]), np.array([0.0, 0.5, 0.0]), self.DT_USER, self.OMEGA, 10.0, 'pwl', 1
        )
        # fmt: off
        X_m = np.array([-0.12227040820938677, 0.90071265486358321, 1.4991450433459474])
        Y_m = np.array([-0.030115952371020067, 0.15041275004247703, 0.32395983046761462])
        # fmt: on
        assert X.shape == Y.shape == (3,)
        assert dt == pytest.approx(3.34375e-06, rel=1e-15)
        assert np.max(np.abs(X - X_m)) / np.max(np.abs(X_m)) < 1e-12
        assert np.max(np.abs(Y - Y_m)) / np.max(np.abs(X_m)) < 1e-12


class TestPiecewiseConstantSlicesMeetWhereMatlabPutsThem:
    """The `.m`'s 'pwc' input, `X0=interp1(user_time_grid,X_user,circuit_time_grid,'nearest','extrap')`.

    A circuit grid point on a slice boundary, or within an ulp of one, takes the value of one slice or of
    the other, and which one moves the output. Measured on R2025b, interp1's 'nearest' takes the knot whose
    difference from the query is smaller, query minus lower knot against upper knot minus query, and the
    upper knot when the two are equal, on the grid that MATLAB's own linspace builds. scipy's 'nearest'
    takes the lower knot on a tie, and its 'nearest-up' compares the query with a computed midpoint, which
    decides differently within an ulp of one. Every expected value below was measured on R2025b.
    """

    OMEGA = 2 * np.pi * 8e6

    def test_six_unequal_slices_match_matlab_sample_for_sample(self):
        """MATLAB: `restrans(X,Y,1e-6,2*pi*8e6,10,'pwc',4)` gives 25 samples and `dt=2.4999999999999999e-07`."""

        X_user = np.array([0.3, 1.7, -0.9, 2.2, -1.4, 0.6])
        Y_user = np.array([-0.5, 0.8, 1.9, -1.1, 0.4, -2.0])
        X, Y, dt = restrans(X_user, Y_user, 1e-6, self.OMEGA, 10, 'pwc', 4)
        # fmt: off
        X_m = np.array([-0.03361525520853948, 0.15067802871468786, 0.22228223278167691, 0.25854713572831445,
                        0.28898609243879453, 0.8879175602646838, 1.2567521596781852, 1.45152482926855,
                        1.4405012923658036, 0.3727325791185695, -0.22440495658541856, -0.5310720542558274,
                        -0.5188280301121292, 0.7510444207110553, 1.4382977696132666, 1.792387135734326,
                        1.8459565771497333, 0.38767743554100204, -0.4459429096301194, -0.8850459478056013,
                        -0.996063086927814, -0.2427503789312042, 0.15523363227560205, 0.3543075424913084,
                        0.3172691224443201])
        Y_m = np.array([-0.057066576841459646, -0.23139273867489032, -0.3566381804159576, -0.4217972892991779,
                        -0.4252766171985736, 0.13620756262621472, 0.4478248500490121, 0.6157004314024637,
                        0.7257637430437021, 1.2364336453193445, 1.534948623302991, 1.6953347717534895,
                        1.7166453197821474, 0.4731608904150798, -0.24408639847059302, -0.6346425647075845,
                        -0.8101402425740071, -0.2977653654891915, 0.013598853630943023, 0.18480435009128166,
                        0.22460105311778916, -0.7643025877914077, -1.3451374317835572, -1.709050834262795,
                        -2.458704484512691])
        # fmt: on
        scale = max(np.max(np.abs(X_m)), np.max(np.abs(Y_m)))
        assert X.shape == Y.shape == (25,)
        assert dt == pytest.approx(2.4999999999999999e-07, rel=1e-15)
        assert np.max(np.abs(X - X_m)) / scale < 1e-12
        assert np.max(np.abs(Y - Y_m)) / scale < 1e-12

    @pytest.mark.parametrize(
        ('knots', 'query', 'matlab_knot'),
        [
            # On a tie and outside the knots
            ([0.0, 1.0, 2.0, 3.0], 0.5, 1),
            ([0.0, 1.0, 2.0, 3.0], 2.5, 3),
            ([-2.0, -1.0, 0.5, 4.0], -0.25, 2),
            ([-2.0, -1.0, 0.5, 4.0], -3.0, 0),
            ([-2.0, -1.0, 0.5, 4.0], 5.0, 3),
            # Within an ulp of half way, where scipy's 'nearest' takes the other knot
            ([-0.001035201830807091, 0.0010840634771055583], 2.443082314923364e-05, 1),
            # Within an ulp of half way, where scipy's 'nearest-up' takes the other knot
            ([0.003728966424510045, 0.004462916667601209], 0.004095941546055627, 0),
            ([0.0015104847493174827, 0.004086906348616576], 0.0027986955489670293, 0),
            # Within an ulp of half way, where comparing the fraction of the interval with a half does
            ([36.82958585400353, 2878.538895555908], 1457.6842407049555, 0),
            ([-304.96633022531137, 2115.123375381979], 905.0785225783335, 0),
        ],
    )
    def test_each_query_takes_the_knot_interp1_takes(self, knots, query, matlab_knot):
        knots = np.array(knots)
        values = np.arange(knots.size, dtype=float)
        assert module._nearest(knots, values, np.array([query]))[0] == matlab_knot

    def test_one_slice_is_refused_as_interp1_refuses_it(self):
        """MATLAB: `restrans(1,0,1e-6,2*pi*8e6,10,'pwc',16)` stops in interp1."""
        with pytest.raises(ValueError, match='Interpolation requires at least two sample points'):
            restrans(np.array([1.0]), np.array([0.0]), 1e-6, self.OMEGA, 10, 'pwc', 16)


class TestADownsamplingFactorBelowOne:
    """`down_factor=floor(numel(X)/(up_factor*numel(X_user)))` can be zero, and R2025b then returns empty."""

    OMEGA = 2 * np.pi * 1e6

    @pytest.mark.parametrize(
        ('n_user', 'model'),
        [(10, 'pwc'), (11, 'pwl'), (11, 'pwl_tsc')],
        ids=['pwc', 'pwl', 'pwl_tsc'],
    )
    def test_the_waveform_is_empty_and_the_slice_duration_zero(self, n_user, model):
        """MATLAB: size(X)=[0 1], size(Y)=[0 1], dt=0, for 'pwc' and 'pwl'."""

        X, Y, dt = restrans(np.ones(n_user), np.zeros(n_user), 1e-6, self.OMEGA, 10, model, 100)

        assert X.shape == (0,)
        assert Y.shape == (0,)
        assert dt == 0

    def test_a_factor_of_two_still_downsamples(self):
        """MATLAB: size(X)=[161 1], dt=6.2499999999999997e-08, with up_factor 16 on the same waveform."""

        X, Y, dt = restrans(np.ones(10), np.zeros(10), 1e-6, self.OMEGA, 10, 'pwc', 16)

        assert X.shape == Y.shape == (161,)
        assert dt == pytest.approx(6.2499999999999997e-08, rel=1e-15)


class TestTheDiagnosticPlot:
    """`restrans.m`'s two `if nargout==0` sites, behind a keyword flag: six curves, on the waveforms it plots."""

    OMEGA = 2 * np.pi * 8e6
    X_USER = np.array([1.0, 2.0, 1.0, 0.0, -1.0])
    Y_USER = np.array([0.0, 0.5, 0.0, -0.5, 0.0])

    def _call(self, model, **flags):
        return restrans(self.X_USER, self.Y_USER, 1e-6, self.OMEGA, 10, model, 16, **flags)

    def test_six_curves_in_the_order_of_the_legend(self):
        figure = plt.figure()
        try:
            X, Y, dt = self._call('pwl', diagnostic_plot=True)
            axis = figure.gca()
            lines = axis.get_lines()
            assert len(lines) == 6
            assert [text.get_text() for text in axis.get_legend().get_texts()] == [
                'X, user',
                'Y, user',
                'X, input',
                'Y, input',
                'X, output',
                'Y, output',
            ]
            assert [line.get_linestyle() for line in lines] == ['None', 'None', '-', '-', '-', '-']
            np.testing.assert_array_equal(lines[0].get_ydata(), self.X_USER)
            np.testing.assert_array_equal(lines[1].get_ydata(), self.Y_USER)
            np.testing.assert_array_equal(lines[4].get_ydata(), X)
            np.testing.assert_array_equal(lines[5].get_ydata(), Y)
            assert axis.get_xlabel() == 'time, seconds'
            assert axis.get_ylabel() == 'amplitude, rad/s'
        finally:
            plt.close(figure)

    def test_the_input_curves_are_the_waveform_on_the_circuit_grid(self):
        """Piecewise-linear input: each input curve is the user's points joined by straight lines."""
        figure = plt.figure()
        try:
            self._call('pwl', diagnostic_plot=True)
            lines = figure.gca().get_lines()
            user_times = lines[0].get_xdata()
            circuit_times = lines[2].get_xdata()
            np.testing.assert_allclose(
                lines[2].get_ydata(), np.interp(circuit_times, user_times, self.X_USER), atol=1e-12
            )
            np.testing.assert_allclose(
                lines[3].get_ydata(), np.interp(circuit_times, user_times, self.Y_USER), atol=1e-12
            )
        finally:
            plt.close(figure)

    def test_pwl_tsc_moves_only_the_output_curves(self):
        """The shift `circuit_time_grid-2*Q/omega` comes after the input curves are drawn."""
        figure = plt.figure()
        try:
            self._call('pwl', diagnostic_plot=True)
            plain = [line.get_xdata().copy() for line in figure.gca().get_lines()]
            figure.clf()
            self._call('pwl_tsc', diagnostic_plot=True)
            shifted = [line.get_xdata().copy() for line in figure.gca().get_lines()]
        finally:
            plt.close(figure)
        shift = 2.0 * 10 / self.OMEGA
        for curve in range(4):
            np.testing.assert_array_equal(shifted[curve], plain[curve])
        for curve in (4, 5):
            np.testing.assert_allclose(shifted[curve], plain[curve] - shift, rtol=0, atol=1e-18)

    def test_the_colours_are_the_mfiles(self):
        """`rgb_rb=rgb_rd+1; rgb_rb=rgb_rb/max(rgb_rb);` and its blue twin, worked by hand."""
        figure = plt.figure()
        try:
            self._call('pwl', diagnostic_plot=True)
            colours = [line.get_color() for line in figure.gca().get_lines()]
        finally:
            plt.close(figure)
        np.testing.assert_allclose(colours[2], [1.0, 1.325 / 1.85, 1.098 / 1.85], rtol=1e-14)
        np.testing.assert_allclose(colours[3], [1.0 / 1.741, 1.447 / 1.741, 1.0], rtol=1e-14)
        np.testing.assert_allclose(colours[4], [0.85, 0.325, 0.098], rtol=1e-14)
        np.testing.assert_allclose(colours[5], [0.0, 0.447, 0.741], rtol=1e-14)

    def test_the_default_draws_nothing(self, monkeypatch):
        def refuse_to_plot(*args, **kwargs):
            raise AssertionError('a call without the flag must not draw')

        monkeypatch.setattr(module.plt, 'plot', refuse_to_plot)
        self._call('pwl')

    @pytest.mark.parametrize('model', ['pwc', 'pwl', 'pwl_tsc'])
    def test_the_flag_changes_no_value(self, model):
        figure = plt.figure()
        try:
            X_plot, Y_plot, dt_plot = self._call(model, diagnostic_plot=True)
        finally:
            plt.close(figure)
        X_quiet, Y_quiet, dt_quiet = self._call(model)
        assert X_plot.tobytes() == X_quiet.tobytes()
        assert Y_plot.tobytes() == Y_quiet.tobytes()
        assert dt_plot == dt_quiet

    def test_the_flag_must_be_true_or_false(self):
        with pytest.raises(ValueError, match='diagnostic_plot must be True or False.'):
            self._call('pwl', diagnostic_plot=1)


class TestThePlotRestransMDrew:
    """The six curves of `restrans.m`'s no-output call, as R2025b handed them to `plot`.

    Stand-ins for the plotting functions printed what each call received: `X_user` and `Y_user` as below, `dt_user`
    1e-6, omega 2*pi*8e6, Q 10, up_factor 16.
    """

    OMEGA = 2 * np.pi * 8e6
    X_USER = np.array([1.0, 2.0, 1.0, 0.0, -1.0])
    Y_USER = np.array([0.0, 0.5, 0.0, -0.5, 0.0])

    # Every model's curves agree with the .m's to rounding, 'pwc' on its unequal slices included
    VALUE_TOLERANCE = {'pwl': 1e-11, 'pwl_tsc': 1e-11, 'pwc': 1e-11}

    # Each curve is its point count, first and last time, and first and last value
    # fmt: off
    CURVES = {
        'pwl': [(5, 0.0, 3.9999999999999998e-06, 1.0, -1.0),
                (5, 0.0, 3.9999999999999998e-06, 0.0, 0.0),
                (1025, 0.0, 3.9999999999999998e-06, 1.0, -1.0),
                (1025, 0.0, 3.9999999999999998e-06, 0.0, 0.0),
                (86, 0.0, 3.9843749999999994e-06, -0.13144982115317932, -0.40166095601538465),
                (86, 0.0, 3.9843749999999994e-06, -0.028816049396799305, -0.24768337836654913)],
        'pwl_tsc': [(5, 0.0, 3.9999999999999998e-06, 1.0, -1.0),
                    (5, 0.0, 3.9999999999999998e-06, 0.0, 0.0),
                    (1025, 0.0, 3.9999999999999998e-06, 1.0, -1.0),
                    (1025, 0.0, 3.9999999999999998e-06, 0.0, 0.0),
                    (86, -3.9788735772973838e-07, 3.5864876422702613e-06, -0.13144982115317932, -0.40166095601538465),
                    (86, -3.9788735772973838e-07, 3.5864876422702613e-06, -0.028816049396799305, -0.24768337836654913)],
        'pwc': [(5, 4.9999999999999998e-07, 4.5000000000000001e-06, 1.0, -1.0),
                (5, 4.9999999999999998e-07, 4.5000000000000001e-06, 0.0, 0.0),
                (1281, 0.0, 4.9999999999999996e-06, 1.0, -1.0),
                (1281, 0.0, 4.9999999999999996e-06, 0.0, 0.0),
                (81, 0.0, 4.9999999999999996e-06, -0.12845427107498791, -0.57173447698741819),
                (81, 0.0, 4.9999999999999996e-06, -0.03117465367241945, -0.050696766497669167)],
    }
    # fmt: on

    # The colour of each curve, with its line style, as the same calls received them
    # fmt: off
    STYLES = [('None', [1, 0.71621621621621612, 0.59351351351351356]),
              ('None', [0.57438253877082135, 0.83113153360137848, 1]),
              ('-', [1, 0.71621621621621612, 0.59351351351351356]),
              ('-', [0.57438253877082135, 0.83113153360137848, 1]),
              ('-', [0.84999999999999998, 0.32500000000000001, 0.098000000000000004]),
              ('-', [0, 0.44700000000000001, 0.74099999999999999])]
    # fmt: on

    @pytest.mark.parametrize('model', ['pwl', 'pwl_tsc', 'pwc'])
    def test_the_six_curves_are_those_the_mfile_plots(self, model):
        figure = plt.figure()
        try:
            restrans(self.X_USER, self.Y_USER, 1e-6, self.OMEGA, 10, model, 16, diagnostic_plot=True)
            lines = figure.gca().get_lines()
            assert len(lines) == 6
            for line, curve, style in zip(lines, self.CURVES[model], self.STYLES):
                x_data, y_data = line.get_xdata(), line.get_ydata()
                assert x_data.size == y_data.size == curve[0]
                np.testing.assert_allclose([x_data[0], x_data[-1]], curve[1:3], rtol=0, atol=1e-18)
                np.testing.assert_allclose(
                    [y_data[0], y_data[-1]], curve[3:5], rtol=0, atol=self.VALUE_TOLERANCE[model]
                )
                assert line.get_linestyle() == style[0]
                np.testing.assert_allclose(line.get_color(), style[1], rtol=1e-15)
        finally:
            plt.close(figure)

    @pytest.mark.parametrize('model', ['pwl', 'pwl_tsc', 'pwc'])
    def test_the_x_limits_are_tight_on_all_six_curves(self, model):
        """restrans's `xlim('tight')` spans all six curves. MATLAB's limits were not measured: nothing was drawn."""
        figure = plt.figure()
        try:
            restrans(self.X_USER, self.Y_USER, 1e-6, self.OMEGA, 10, model, 16, diagnostic_plot=True)
            axis = figure.gca()
            lowest = min(curve[1] for curve in self.CURVES[model])
            highest = max(curve[2] for curve in self.CURVES[model])
            np.testing.assert_allclose(axis.get_xlim(), [lowest, highest], rtol=0, atol=1e-18)
        finally:
            plt.close(figure)

    @pytest.mark.parametrize('model', ['pwl', 'pwl_tsc', 'pwc'])
    def test_in_a_kfigure_only_the_time_axis_is_tight(self, model):
        """`xlim('tight')` reaches the time axis alone; the amplitude axis keeps the figure's automatic limits.

        The amplitudes are scaled so that their extremes fall between ticks, where tick-aligned, tight and padded
        limits all differ. The second panel holds the same curves, drawn with no limit statement.
        """
        figure = kfigure()
        try:
            # The diagnostic plot in the first panel, as restrans_test draws it
            panel = plt.subplot(1, 2, 1)
            restrans(1.3 * self.X_USER, 1.3 * self.Y_USER, 1e-6, self.OMEGA, 10, model, 16, diagnostic_plot=True)

            # The same curves in the second panel, left to the figure's automatic limits
            reference = plt.subplot(1, 2, 2)
            for line in panel.get_lines():
                reference.plot(line.get_xdata(), line.get_ydata())

            # The amplitude axis ends where the figure ends it, and the time axis on the data
            np.testing.assert_array_equal(panel.get_ylim(), reference.get_ylim())
            lowest = min(curve[1] for curve in self.CURVES[model])
            highest = max(curve[2] for curve in self.CURVES[model])
            np.testing.assert_allclose(panel.get_xlim(), [lowest, highest], rtol=0, atol=1e-18)
        finally:
            plt.close(figure)

    @pytest.mark.parametrize('model', ['pwl', 'pwl_tsc', 'pwc'])
    def test_the_default_opens_no_figure(self, model):
        figures_before = plt.get_fignums()
        restrans(self.X_USER, self.Y_USER, 1e-6, self.OMEGA, 10, model, 16)
        assert plt.get_fignums() == figures_before
