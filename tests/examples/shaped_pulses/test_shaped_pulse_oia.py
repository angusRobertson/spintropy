"""Tests for examples/shaped_pulses/shaped_pulse_oia.py.

The example makes the six offset-independent adiabaticity pulses of Tannus and Garwood's
Table 1 (2 ms, 50 kHz sweep, 1000 points), runs each over 121 offsets of a single proton,
and plots the amplitude and frequency modulation and the inversion profile of each. The
726 pulse simulations take minutes, which is the example corpus's job; here parfor() is
replaced by a stand-in that returns a marked profile, spinach_capture() by a recorder and
plt.show() by a hook that keeps the figure. oia_pulse() and the spin system are real.

What each check fails on:

- **The six amplitude functions are Table 1's at the ends and the centre**, each truncated
  at 1% at the ends of the pulse or vanishing there, and each 1 at the centre: the values
  at tau = -1, 0 and 1 are the paper's design, not the port's output.
- **Each pulse's amplitude is MATLAB's at twelve points from end to end**, to 1e-13 of its
  peak. It is the amplitude oia_pulse() returns for the example's own function: the
  function's value at each point over its peak, times a calibration that depends on its
  square integrated over the whole pulse (MATLAB R2025b, 2026-11-27). The example's one
  capture holds only the last pass, Sin40, so a comparison of the capture with MATLAB's
  sees none of the other five.
- **Each pulse's amplitude and frequency follow from Table 1's function at all 1000
  points**: the function, written out in the test, over its peak and calibrated by its
  integrated square, and the sweep as the running trapezoidal integral of that square,
  the offset-independent adiabaticity construction, computed here without oia_pulse().
- **Every pulse is made with the paper's parameters and all seven outputs**: 1000
  points, 2 ms, 50 kHz, and cartesian_only=False, which a call for seven outputs means.
- **The profile is the body's, over 121 offsets from -30 to 30 kHz, from the normalised
  Lz, with this pass's waveform.**
- **The figure has three panels of six lines** with the axes the .m sets: the amplitude
  in kHz and the frequency in kHz against the time in ms, and the profile against the
  offset in kHz, with the legends, titles, tight x limits and padded y limits.
- **One capture, of the last pass**, under the five names the plots use.
- **Seven points of the real inversion profile agree with MATLAB's**, run through the body
  with the real waveform: every pulse at 25 kHz, the edge of the sweep, and Sin40 at 0 as
  well (MATLAB R2025b, 2026-11-27).
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.sparse.linalg import norm as spnorm

from spintropy import oia_pulse, state
from spintropy.examples.shaped_pulses import shaped_pulse_oia as module
from spintropy.examples.shaped_pulses.shaped_pulse_oia_point import shaped_pulse_oia_point

# The names of the six amplitude functions, in the order of the paper's table
NAMES = ['Lorentz', 'HS', 'Gauss', 'Hanning', 'HS8', 'Sin40']

# The value of each amplitude function at the ends of the pulse: 1% truncation, or zero
EDGE_VALUES = [0.01, 0.01, 0.01, 0.0, 0.01, 0.0]

# The points of each pulse whose amplitude is pinned, zero-based: both ends, every 50th
# point through the left edge, where HS8 and Sin40 fall, then more sparsely to the point
# beside the centre, and three points of the right half
AMPLITUDE_POINTS = [0, 50, 100, 150, 200, 300, 400, 499, 600, 800, 900, 999]

# The amplitudes in rad/s that MATLAB R2025b's oia_pulse gave at those points for the six
# functions of the example, on the Spinach version ported; the largest of each row is the
# pulse's peak
# fmt: off
MATLAB_AMPS = {
    'Lorentz': [1118.4232554962773, 1377.8408903214795, 1738.6179801596272,  2260.884812300186,
                3056.4318796048665,  6660.267245514564,  22693.65715987679, 111831.23208180944,
                22334.024199302483,  3036.674821349299, 1730.0807195190998, 1118.4232554962773],
    'HS':      [ 723.1504998722198, 1228.9675991912961,  2088.398925649259, 3547.9272338858564,
                6023.0073695307565, 17178.002770378516, 44899.214150234686,  72314.03295557365,
                  44526.4643477349,  5959.675141120953,  2066.372994318937,  723.1504998722198],
    'Gauss':   [ 581.3667224954308, 1395.7592329641263, 3055.5593911581113,  6099.452162980577,
                11102.245062696717, 27887.552995436796,  48427.21870451463,  58136.40398462949,
                 48248.77843675805, 10979.971048208958,  3010.772290206775,  581.3667224954308],
    'Hanning': [               0.0,  1257.943046119465,  4908.391348110622,  10593.30376412334,
                17755.096029332693,  33623.60689313434,  46440.95432854508, 51301.866370439166,
                 46346.04425698615, 17601.755441401794,  4813.892007230889,                0.0],
    'HS8':     [ 352.5968336776553,  7147.341049525417, 24830.914332646604,  33686.99820110107,
                 35121.99857991215,  35259.47585890731,  35259.68336472378, 35259.683367765516,
                35259.683364196004,  35114.48192558355, 24515.042618754534,  352.5968336776553],
    'Sin40':   [               0.0, 13429.200222459505,  29723.12629371441, 33978.494269415176,
                34307.635420388535, 34314.647401390655, 34314.647420517664, 34314.647420517664,
                34314.647420517664,  34306.96577851261,  29532.41233786324,                0.0],
}
# fmt: on

# Inversion profile values that MATLAB R2025b gave on the Spinach version ported (every
# pulse at 25 kHz, the edge of the sweep, and Sin40 at 0 as well), from the same pulses
# and spin system
MATLAB_POINTS = [
    ('Lorentz', 110, -0.013069736685870649),
    ('HS', 110, -0.02494317034156502),
    ('Gauss', 110, -0.025198005180260198),
    ('Hanning', 110, -0.022360509192268393),
    ('HS8', 110, -0.02935942877252598),
    ('Sin40', 60, -0.9999071487721537),
    ('Sin40', 110, -0.024967781469243795),
]


@pytest.fixture(scope='module')
def run():
    """One run of the example with the profile loop replaced by a stand-in."""
    record: dict = {'pulses': [], 'parfor': [], 'captures': [], 'figure': None}
    real_oia_pulse = module.oia_pulse

    def recording_oia_pulse(npts, dur, bwidth, am_fun, cartesian_only=True):
        outputs = real_oia_pulse(npts, dur, bwidth, am_fun, cartesian_only=cartesian_only)
        record['pulses'].append(
            {
                'npts': npts,
                'dur': dur,
                'bwidth': bwidth,
                'am_fun': am_fun,
                'cartesian_only': cartesian_only,
                'outputs': outputs,
            }
        )
        return outputs

    def fake_parfor(body, items, broadcast):
        # A profile that marks the pass it belongs to
        call = len(record['parfor'])
        record['parfor'].append({'body': body, 'items': list(items), 'broadcast': broadcast})
        return list((call + 1) * broadcast[1] / 1e5)

    def recorder(**outputs):
        record['captures'].append(dict(outputs))

    def recording_show(*args, **kwargs):
        record['figure'] = plt.gcf()

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'oia_pulse', recording_oia_pulse)
        patcher.setattr(module, 'parfor', fake_parfor)
        patcher.setattr(module, 'spinach_capture', recorder)
        patcher.setattr(plt, 'show', recording_show)
        module.shaped_pulse_oia()
    yield record
    plt.close('all')


def test_the_six_amplitude_functions_are_table_1s(run):
    """1 at the centre, 1% or zero at both ends, and even in tau."""
    assert len(run['pulses']) == 6
    for pulse, edge in zip(run['pulses'], EDGE_VALUES):
        values = pulse['am_fun'](np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))
        np.testing.assert_allclose(values[[0, 2, 4]], [edge, 1.0, edge], rtol=1e-12, atol=1e-15)
        assert values[1] == pytest.approx(values[3], rel=1e-15)


@pytest.mark.parametrize('name', NAMES)
def test_every_pulse_has_matlabs_amplitude_from_end_to_end(run, name):
    """oia_pulse's amplitude for the example's function, at twelve points, to 1e-13 of the peak."""
    amps = run['pulses'][NAMES.index(name)]['outputs'][4]
    matlab_amps = np.array(MATLAB_AMPS[name])

    np.testing.assert_allclose(amps[AMPLITUDE_POINTS], matlab_amps, rtol=0, atol=1e-13 * np.max(matlab_amps))


def test_every_pulse_is_table_1s_function_through_the_oia_formulae_at_every_point(run):
    """Table 1's six functions, written out here, through the OIA amplitude and sweep formulae."""
    # Table 1's six functions of tau in [-1, 1], and the time grid of the pulse
    asech_of_one_percent = np.arccosh(1 / 0.01)
    table_1 = [
        lambda tau: 1 / (1 + 99 * tau**2),
        lambda tau: 1 / np.cosh(asech_of_one_percent * tau),
        lambda tau: np.exp(-np.log(100) * tau**2),
        lambda tau: (1 + np.cos(np.pi * tau)) / 2,
        lambda tau: 1 / np.cosh(asech_of_one_percent * tau**8),
        lambda tau: 1 - np.abs(np.sin(np.pi * tau / 2)) ** 40,
    ]
    time_grid = np.linspace(-0.5, 0.5, 1000)

    # The amplitude is the function over its peak, calibrated by its integrated square;
    # the frequency sweeps the bandwidth as the running trapezoidal integral of that square
    for pulse, function, name in zip(run['pulses'], table_1, NAMES):
        shape = function(2 * time_grid)
        shape = shape / np.max(shape)
        slices = (shape[1:] ** 2 + shape[:-1] ** 2) / 2 * np.diff(time_grid)
        squared_integral = np.concatenate(([0.0], np.cumsum(slices)))
        expected_amps = 2 * np.pi * np.sqrt(50e3 / (2e-3 * squared_integral[-1])) * shape
        expected_frqs = 50e3 * (squared_integral / squared_integral[-1] - 0.5)
        _, _, _, _, amps, _, frqs = pulse['outputs']
        np.testing.assert_allclose(amps, expected_amps, rtol=0, atol=1e-13 * np.max(expected_amps), err_msg=name)
        np.testing.assert_allclose(frqs, expected_frqs, rtol=0, atol=1e-13 * 25e3, err_msg=name)


def test_every_pulse_is_made_with_the_papers_parameters_and_all_seven_outputs(run):
    """1000 points, 2 ms, 50 kHz, and no refusal of coarse Cartesian sampling."""
    for pulse in run['pulses']:
        assert pulse['npts'] == 1000
        assert pulse['dur'] == 2e-3
        assert pulse['bwidth'] == 50e3
        assert pulse['cartesian_only'] is False


def test_the_profile_is_the_bodys_over_121_offsets_from_the_normalised_lz(run):
    """The body, 121 items, the offset grid, this pass's waveform and a unit-norm Lz."""
    assert len(run['parfor']) == 6
    for call, pulse in zip(run['parfor'], run['pulses']):
        spin_system, offsets, Lz, Lx, Ly, Cx, Cy, durs, rho0 = call['broadcast']
        assert call['body'] is shaped_pulse_oia_point
        assert call['items'] == list(range(121))
        np.testing.assert_allclose(offsets, np.linspace(-30e3, 30e3, 121), rtol=0, atol=1e-9)
        assert Cx is pulse['outputs'][0] and Cy is pulse['outputs'][1] and durs is pulse['outputs'][2]
        assert spnorm(rho0) == pytest.approx(1.0, rel=1e-15)
        lz_state = state(spin_system, 'Lz', '1H')
        assert spnorm(rho0 - lz_state / spnorm(lz_state)) == 0
        assert Lz.shape == Lx.shape == Ly.shape == (rho0.shape[0], rho0.shape[0])


def test_the_figure_has_three_panels_of_six_lines(run):
    """Amplitude and frequency in kHz against ms, the profile against kHz."""
    axes = run['figure'].axes
    assert len(axes) == 3
    for ax in axes:
        assert len(ax.get_lines()) == 6
        assert [text.get_text() for text in ax.get_legend().get_texts()] == NAMES
        assert ax.margins() == (0.0, 0.07)
    assert [ax.get_title() for ax in axes] == ['amplitude modulation', 'frequency modulation', 'inversion profile']
    assert [ax.get_xlabel() for ax in axes] == ['time, ms', 'time, ms', 'offset, kHz']
    assert [ax.get_ylabel() for ax in axes] == ['amplitude, kHz', 'frequency, kHz', 'Mz/M0']
    for n, pulse in enumerate(run['pulses']):
        _, _, durs, _, amps, _, frqs = pulse['outputs']
        time_axis = 1e3 * np.cumsum(durs)
        np.testing.assert_allclose(axes[0].get_lines()[n].get_xdata(), time_axis, rtol=1e-15)
        np.testing.assert_allclose(axes[0].get_lines()[n].get_ydata(), amps / (2 * np.pi * 1e3), rtol=1e-15)
        np.testing.assert_allclose(axes[1].get_lines()[n].get_ydata(), frqs / 1e3, rtol=1e-15)
        offsets = run['parfor'][n]['broadcast'][1]
        np.testing.assert_allclose(axes[2].get_lines()[n].get_xdata(), offsets / 1e3, rtol=1e-15)
        np.testing.assert_allclose(axes[2].get_lines()[n].get_ydata(), (n + 1) * offsets / 1e5, rtol=1e-15)


def test_one_capture_of_the_last_pass(run):
    """time_axis, amps, frqs, offsets and mz of the Sin40 pulse."""
    (capture,) = run['captures']
    assert set(capture) == {'time_axis', 'amps', 'frqs', 'offsets', 'mz'}
    _, _, durs, _, amps, _, frqs = run['pulses'][-1]['outputs']
    offsets = run['parfor'][-1]['broadcast'][1]
    np.testing.assert_array_equal(capture['time_axis'], 1e3 * np.cumsum(durs))
    np.testing.assert_array_equal(capture['amps'], amps)
    np.testing.assert_array_equal(capture['frqs'], frqs)
    np.testing.assert_array_equal(capture['offsets'], offsets)
    np.testing.assert_allclose(capture['mz'], 6 * offsets / 1e5, rtol=1e-15)


@pytest.mark.parametrize(('name', 'k', 'matlab_value'), MATLAB_POINTS)
def test_real_profile_points_agree_with_matlab(run, name, k, matlab_value):
    """The body with the real waveform gives MATLAB's inversion profile."""
    pulse = run['pulses'][NAMES.index(name)]
    Cx, Cy, durs, _, _, _, _ = oia_pulse(1000, 2e-3, 50e3, pulse['am_fun'], cartesian_only=False)
    spin_system, offsets, Lz, Lx, Ly, _, _, _, rho0 = run['parfor'][0]['broadcast']

    value = shaped_pulse_oia_point(k, spin_system, offsets, Lz, Lx, Ly, Cx, Cy, durs, rho0)

    assert value == pytest.approx(matlab_value, rel=1e-10, abs=1e-12)
