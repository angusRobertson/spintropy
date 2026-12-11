"""Tests for src/spintropy/examples/optimal_control/distortions/rlc_response_1.py.

rlc_response_1.m passes its argument to MATLAB's interp1 and its non-integer point
count to MATLAB's linspace. scipy's interp1d gives the same method names other
meanings or raises on them, and linspace takes the floor of the point count, not its
nearest integer. The example draws unseeded random waveforms, so these tests pin the
two translations themselves and the time grid of a whole run.

Ground truth measured in MATLAB R2025b by interp1(x,v,q,method) on the knots and the
queries below, and by numel(linspace(0,tmax,tmax/dt+1)) with the example's own
constants, which gave tmax/dt+1 = 17338.902788124433, 17338 points and a second point of
2.884005306569764e-09. Every method named here agreed with interp1 on all 58 queries to
3.4e-15 in the interp1 measurement, which sizes ATOL.

lowpass(x,0.1) was measured in MATLAB R2025b on a signal of 17346 points, the formula
x(n)=sin(0.37*n)+0.1*cos(1.9*n) for n=1:17346. It designed an FIR filter of order 52, and
those are the outputs below. On the example's own heterodyned output, of 17338 points, it
designs the same filter, coefficient for coefficient.

Three more things were measured in MATLAB R2025b. Within an ulp of half way between two
knots, interp1's 'nearest' takes the knot whose difference from the query is smaller,
which comparing the query with the computed midpoint gets wrong. On linspace's grids of
17346 points and 21 knots, which the example had before the isotope table moved the 14N
magnetogyric ratio, linspace puts grid points 3470, 6939 and 13877 exactly on knots 5, 9
and 17, and point 10408 two ulps below knot 13, so 'previous' takes knots 5, 9, 12 and 17
there. And on the example's own grids, 17338 points and 21 knots, no grid point comes
nearer an interior knot than a twentieth of a grid step: point 6069 lies that far past
knot 8 and point 11270 that far short of knot 14, and 'previous' takes knots 7, 8, 13 and
14 at points 6068, 6069, 11270 and 11271.

The .m heterodynes and draws its output against the time vector lsim returns. Handed the
example's 17338-point linspace grid, MATLAB R2025b's lsim returned a vector equal bit for
bit to np.linspace(0,tmax,17338), not the grid it was handed; scipy's lsim returns the
array it is given.

Coverage: the two translations, the time grid, the lowpass filter, the time vector the
output is drawn against and the figure's size, panels and limits. The kernel response is
not covered here.
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.signal import TransferFunction, lsim  # noqa: E402

from spintropy import mlinspace, spin  # noqa: E402
from spintropy.examples.optimal_control.distortions.rlc_response_1 import rlc_response_1  # noqa: E402
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES  # noqa: E402

# The worst absolute difference from interp1 was 3.4e-15
ATOL = 1e-13

# numel(linspace(0,tmax,tmax/dt+1)) with the example's constants, and its second point
MATLAB_POINT_COUNT = 17338
MATLAB_SECOND_POINT = 2.884005306569764e-09

# The knots of the measurement, shaped as the example's, zeros at both ends
KNOT_TIMES = np.linspace(0, 50e-6, 21)
# fmt: off
KNOT_VALUES = np.array([0, 0, 0.5, 0.2, 0.9, 0.1, 0.7, 0.3, 0.8, 0.4, 0.6,
                        0.25, 0.95, 0.15, 0.55, 0.35, 0.75, 0.05, 0, 0, 0])
# fmt: on

# Elements 1, 2, 9, 20, 33, 50, 53 and 56 of the 58 queries, zero-based
QUERY_TIMES = np.linspace(0, 50e-6, 58)[[1, 2, 9, 20, 33, 50, 53, 56]]

# fmt: off
MATLAB_INTERP1 = {
    'previous': [0, 0, 0.2, 0.3, 0.25, 0.05, 0, 0],
    'next':     [0, 0, 0.9, 0.8, 0.95, 0, 0, 0],
    'nearest':  [0, 0, 0.2, 0.3, 0.95, 0, 0, 0],
    'linear':   [0, 0, 0.3105263157894738, 0.3087719298245614, 0.6552631578947355, 0.022807017543859637, 0, 0],
    'cubic':    [-0.05694059710680209, -0.05232379193598031, 0.2702872138795745, 0.3012878456529134,
                 0.7072240851436051, -0.01734217816008164, -0.002428007538081911, 0],
    'v5cubic':  [-0.05694059710680209, -0.05232379193598031, 0.2702872138795745, 0.3012878456529134,
                 0.7072240851436051, -0.01734217816008164, -0.002428007538081911, 0],
    'pchip':    [0, 0, 0.246843563201633, 0.30045628074495256, 0.6822058609126678, 0.011157585149906661, 0, 0],
    'spline':   [-0.21834634968868474, -0.16908540018670387, 0.289507549852687, 0.3004168672773721,
                 0.7252027432815362, -0.05788813673141249, 0.019924078821346013, -0.02215343546695694],
    'makima':   [-0.045883950060943784, -0.04508441561947904, 0.25368456757247304, 0.30186603553267966,
                 0.6772508810473008, 0.011897735651404557, 0, 0],
}
# fmt: on

# interp1(0:4,[1 2 4 8 16],[0 0.5 1 1.5 2.5 3.5 4],'nearest'): a query half way takes the upper knot
MATLAB_NEAREST_AT_TIES = [1, 2, 2, 4, 8, 16, 16]

# y=lowpass(sin(0.37*n)+0.1*cos(1.9*n),0.1) for the column n=1:17346, by one-based index of y
# fmt: off
MATLAB_LOWPASS = {
    1: 0.47601050808978423, 2: 0.65667440979854719, 3: 0.79797468049465092,
    26: -0.18915069661459047, 27: -0.52218173230466725, 28: -0.78455445573510518,
    100: -0.62740841514128376, 8000: 0.56624623014243003, 17319: -0.71216626583490472,
    17320: -0.42319074453002697, 17344: 0.77340638827697494, 17345: 0.61851555423438997,
    17346: 0.43331329437798172,
}
# fmt: on


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _interp1(*arguments: object) -> np.ndarray:
    """The example's private interp1, imported here so that a module without it fails one test at a time."""
    from spintropy.examples.optimal_control.distortions.rlc_response_1 import _interp1 as example_interp1

    return example_interp1(*arguments)


@pytest.mark.parametrize('interp_type', sorted(MATLAB_INTERP1))
def test_each_method_name_means_what_interp1_means_by_it(interp_type):
    """Every method name gives interp1's numbers, those scipy's interp1d names differently included."""
    answer = _interp1(KNOT_TIMES, KNOT_VALUES, QUERY_TIMES, interp_type)
    np.testing.assert_allclose(answer, MATLAB_INTERP1[interp_type], rtol=0, atol=ATOL)


def test_a_tie_in_nearest_goes_to_the_upper_knot():
    """scipy's kind='nearest' takes the lower knot at a tie, and interp1's takes the upper."""
    answer = _interp1(
        np.arange(5.0), np.array([1.0, 2.0, 4.0, 8.0, 16.0]), np.array([0, 0.5, 1, 1.5, 2.5, 3.5, 4]), 'nearest'
    )
    np.testing.assert_array_equal(answer, MATLAB_NEAREST_AT_TIES)


@pytest.mark.parametrize(
    ('knots', 'query'),
    [
        ([0.003728966424510045, 0.004462916667601209], 0.004095941546055627),
        ([0.0015104847493174827, 0.004086906348616576], 0.0027986955489670293),
    ],
)
def test_a_near_tie_in_nearest_takes_the_knot_interp1_takes(knots, query):
    """interp1(knots,[1 2],query,'nearest') took knot 1, where comparing with the computed midpoint takes knot 2."""
    answer = _interp1(np.array(knots), np.array([1.0, 2.0]), np.array([query]), 'nearest')
    np.testing.assert_array_equal(answer, [1.0])


@pytest.mark.parametrize('interp_type', ['quadratic', 'zero', 'slinear', 'bogus'])
def test_a_name_interp1_refuses_is_refused(interp_type):
    """scipy's own method names are not interp1's, and interp1 raises on them."""
    with pytest.raises(ValueError, match='invalid interpolation method'):
        _interp1(KNOT_TIMES, KNOT_VALUES, QUERY_TIMES, interp_type)


def _lowpass(signal: np.ndarray) -> np.ndarray:
    """The example's private lowpass, imported here so that a module without it fails one test at a time."""
    from spintropy.examples.optimal_control.distortions.rlc_response_1 import _lowpass as example_lowpass

    return example_lowpass(signal)


def test_the_lowpass_gives_matlabs_lowpass():
    """MATLAB's outputs, both ends of the signal among them, where the zeros beyond it show."""
    points = np.arange(1, 17347, dtype=float)
    answer = _lowpass(np.sin(0.37 * points) + 0.1 * np.cos(1.9 * points))
    assert answer.size == points.size
    for index, value in MATLAB_LOWPASS.items():
        assert answer[index - 1] == pytest.approx(value, rel=0, abs=1e-14)


def test_the_lowpass_of_an_impulse_is_a_symmetric_filter_of_unit_gain_with_no_delay():
    """Identities of a zero-phase lowpass: the response is centred on the impulse, mirrored, and sums to one."""
    impulse = np.zeros(201)
    impulse[100] = 1.0
    response = _lowpass(impulse)
    assert response == pytest.approx(response[::-1], rel=0, abs=0)
    assert np.argmax(response) == 100
    assert np.flatnonzero(response)[[0, -1]].tolist() == [74, 126]
    assert np.sum(response) == pytest.approx(1.0, rel=1e-14)


def test_a_run_draws_the_lowpass_of_the_heterodyned_output(monkeypatch):
    """The output panel of a whole run is twice the lowpass of the output times the carrier, as the .m writes it."""
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    rlc_response_1()
    time_grid = _time_grid()
    out_signal = plt.gcf().axes[2].lines[0].get_ydata()
    real_line, imag_line = plt.gcf().axes[3].lines[:2]

    # omega=14.09*spin('14N'), printed by MATLAB
    omega = 272343140.13912857
    np.testing.assert_allclose(
        real_line.get_ydata(), +2 * _lowpass(out_signal * np.cos(omega * time_grid)), rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(
        imag_line.get_ydata(), -2 * _lowpass(out_signal * np.sin(omega * time_grid)), rtol=0, atol=1e-9
    )


def test_the_output_is_heterodyned_and_drawn_against_the_time_vector_lsim_returns(monkeypatch):
    """[out_signal,time_grid]=lsim(sys,inp_signal,time_grid): what follows uses the vector lsim hands back.

    lsim is made to hand back np.linspace's grid, as MATLAB's does, in place of the grid it is given.
    """
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    example_module = sys.modules[rlc_response_1.__module__]
    scipy_lsim = example_module.lsim

    def lsim_returning_numpy_linspace(system, inputs, times):
        _, outputs, states = scipy_lsim(system, inputs, times)
        return np.linspace(times[0], times[-1], times.size), outputs, states

    monkeypatch.setattr(example_module, 'lsim', lsim_returning_numpy_linspace)
    rlc_response_1()
    returned_grid = np.linspace(0, 50e-6, MATLAB_POINT_COUNT)

    # The output panels are drawn against the returned vector
    out_line = plt.gcf().axes[2].lines[0]
    real_line, imag_line = plt.gcf().axes[3].lines[:2]
    for line in (out_line, real_line, imag_line):
        np.testing.assert_array_equal(line.get_xdata(), 1e6 * returned_grid)

    # The carrier is taken out on the returned vector, sample for sample
    omega = 14.09 * spin('14N')[1]
    out_signal = out_line.get_ydata()
    np.testing.assert_array_equal(real_line.get_ydata(), +2 * _lowpass(out_signal * np.cos(omega * returned_grid)))
    np.testing.assert_array_equal(imag_line.get_ydata(), -2 * _lowpass(out_signal * np.sin(omega * returned_grid)))


def test_the_output_panels_are_tight_on_the_time_vector_lsim_returns(monkeypatch):
    """axis tight after plot(1e6*time_grid,...): the output panels span lsim's vector, the input panels the grid given.

    lsim is made to hand back a vector twice as long in time, so that the two spans cannot coincide.
    """
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    example_module = sys.modules[rlc_response_1.__module__]
    scipy_lsim = example_module.lsim

    def lsim_returning_a_stretched_vector(system, inputs, times):
        _, outputs, states = scipy_lsim(system, inputs, times)
        return 2 * times, outputs, states

    monkeypatch.setattr(example_module, 'lsim', lsim_returning_a_stretched_vector)
    rlc_response_1()
    axes = plt.gcf().axes

    # The input panels end at tmax, the output panels at twice tmax, both in microseconds
    for panel in axes[:2]:
        np.testing.assert_allclose(panel.get_xlim(), [0.0, 50.0], rtol=1e-12, atol=0)
    for panel in axes[2:]:
        np.testing.assert_allclose(panel.get_xlim(), [0.0, 100.0], rtol=1e-12, atol=0)
        for line in panel.lines:
            np.testing.assert_allclose(line.get_xdata()[[0, -1]], [0.0, 100.0], rtol=1e-12, atol=0)


def test_an_unaltered_run_draws_input_and_output_on_one_time_axis(monkeypatch):
    """With scipy's lsim the vector handed back is the grid handed in, so the four panels share their x data exactly."""
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    rlc_response_1()
    axes = plt.gcf().axes
    input_times = axes[0].lines[0].get_xdata()
    assert input_times.size == MATLAB_POINT_COUNT
    for panel in axes[1:]:
        for line in panel.lines:
            np.testing.assert_array_equal(line.get_xdata(), input_times)
        assert panel.get_xlim() == axes[0].get_xlim()


def test_scipys_lsim_returns_the_grid_it_is_given():
    """So taking lsim's time vector, as the .m does, moves no number the example computes."""
    time_grid = mlinspace(0, 50e-6, 1001)
    returned_grid, _, _ = lsim(TransferFunction([1.0, 0.0], [1.0, 1.0, 1.0]), np.sin(1e5 * time_grid), time_grid)
    assert returned_grid.dtype == time_grid.dtype
    np.testing.assert_array_equal(returned_grid, time_grid)


def test_a_run_draws_one_figure_of_four_panels_scaled_as_the_m_scales_it(monkeypatch):
    """kfigure(); scale_figure([1.75 1.2]); subplot(2,2,k): one figure, the default size so scaled, a 2x2 grid."""
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    rlc_response_1()
    assert len(plt.get_fignums()) == 1
    figure = plt.gcf()

    # The figure's size is the default size scaled by the .m's factors
    default_width, default_height = _MATLAB_FIGURE_INCHES
    np.testing.assert_allclose(
        figure.get_size_inches(), [1.75 * default_width, 1.2 * default_height], rtol=1e-12, atol=0
    )

    # Four panels on one 2x2 grid, in the .m's subplot order
    geometry = [axes.get_subplotspec().get_geometry() for axes in figure.axes]
    assert geometry == [(2, 2, 0, 0), (2, 2, 1, 1), (2, 2, 2, 2), (2, 2, 3, 3)]

    # Wall clock panels draw one line, heterodyne panels two with a legend
    assert [len(axes.lines) for axes in figure.axes] == [1, 2, 1, 2]
    assert [axes.get_legend() is not None for axes in figure.axes] == [False, True, False, True]

    # axis tight on the time grid in microseconds, then ylim([-1.1 1.1])
    for axes in figure.axes:
        np.testing.assert_allclose(axes.get_xlim(), [0.0, 50.0], rtol=0, atol=1e-9)
        np.testing.assert_allclose(axes.get_ylim(), [-1.1, 1.1], rtol=0, atol=0)


def _time_grid() -> np.ndarray:
    """The time axis of the input panel of the figure a run leaves open, in seconds."""
    return plt.gcf().axes[0].lines[0].get_xdata() / 1e6


def test_previous_takes_the_knot_a_grid_point_sits_on():
    """interp1's 'previous' on linspace's grids of 17346 points and 21 knots, against MATLAB's.

    Grid points 3470, 6939 and 13877 sit exactly on knots 5, 9 and 17 and take them, and point 10408 sits two ulps
    below knot 13 and takes knot 12, counted from one as MATLAB counts them.
    """
    knot_times = mlinspace(0, 50e-6, 21)
    time_grid = mlinspace(0, 50e-6, 17346)
    answer = _interp1(knot_times, np.arange(1.0, 22.0), time_grid, 'previous')
    assert [answer[point - 1] for point in (3470, 6939, 10408, 13877)] == [5, 9, 12, 17]


def test_a_default_run_takes_matlabs_knot_where_the_grid_comes_nearest_one(monkeypatch):
    """The drawn heterodyne traces either side of the two knots the grid comes nearest, against MATLAB's 'previous'.

    Grid point 6069 lies a twentieth of a grid step past knot 8 and takes it, and point 6068 takes knot 7; point
    11270 lies as far short of knot 14 and takes knot 13, and point 11271 takes knot 14, counted from one as MATLAB
    counts them.
    """
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    np.random.seed(20261116)
    rlc_response_1()
    real_line, imag_line = plt.gcf().axes[1].lines[:2]

    # The example's own draws: amplitudes first, then phases, each zeroed at its two ends
    np.random.seed(20261116)
    amplitudes = np.random.rand(21)
    amplitudes[:2] = 0
    amplitudes[-3:] = 0
    phases = 2 * np.pi * np.random.rand(21)
    phases[:2] = 0
    phases[-3:] = 0

    # Each grid point holds the amplitude and the phase of MATLAB's knot
    for grid_point, knot in ((6068, 7), (6069, 8), (11270, 13), (11271, 14)):
        assert real_line.get_ydata()[grid_point - 1] == amplitudes[knot - 1] * np.cos(phases[knot - 1])
        assert imag_line.get_ydata()[grid_point - 1] == amplitudes[knot - 1] * np.sin(phases[knot - 1])


def test_the_time_grid_takes_the_floor_of_the_point_count(monkeypatch):
    """linspace takes the floor of 17338.903, so a run has 17338 points and not 17339."""
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    rlc_response_1()
    time_grid = _time_grid()
    assert time_grid.size == MATLAB_POINT_COUNT
    np.testing.assert_allclose(time_grid[1], MATLAB_SECOND_POINT, rtol=1e-12, atol=0)
    np.testing.assert_allclose(time_grid[-1], 50e-6, rtol=1e-12, atol=0)


def _keys_by_convolution(knot_values: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Keys' 1981 sum of his kernel over the extended knots, at positions in units of the knot spacing."""
    values = np.asarray(knot_values, dtype=float)

    # His boundary knots, c(-1)=3c(0)-3c(1)+c(2) and its mirror
    head = 3 * values[0] - 3 * values[1] + values[2]
    tail = 3 * values[-1] - 3 * values[-2] + values[-3]
    extended = np.concatenate(([head], values, [tail]))
    centres = np.arange(-1, values.size + 1)

    # The kernel, on the two unit intervals either side of its centre
    distance = np.abs(position[:, None] - centres)
    inner = 1.5 * distance**3 - 2.5 * distance**2 + 1
    outer = -0.5 * distance**3 + 2.5 * distance**2 - 4 * distance + 2
    kernel = np.where(distance <= 1, inner, np.where(distance < 2, outer, 0.0))
    return kernel @ extended


def test_keys_sum_reproduces_interp1s_cubic_at_the_ties():
    """The sum this file checks the example against gives interp1's own 'cubic' row, edges included."""
    answer = _keys_by_convolution(np.array([1.0, 2.0, 4.0, 8.0, 16.0]), np.array([0, 0.5, 1, 1.5, 2.5, 3.5, 4]))
    np.testing.assert_allclose(answer, [1, 1.375, 2, 2.8125, 5.625, 11.5, 16], rtol=1e-14, atol=0)


def test_cubic_is_exact_on_a_quadratic_up_to_the_edges():
    """Keys' boundary knots continue a quadratic exactly, so the edge intervals have no error of their own."""
    knot_times = np.linspace(0.0, 10.0, 11)
    query_times = np.linspace(0.0, 10.0, 137)
    answer = _interp1(knot_times, 2 - knot_times + 0.5 * knot_times**2, query_times, 'cubic')
    np.testing.assert_allclose(answer, 2 - query_times + 0.5 * query_times**2, rtol=0, atol=1e-12)


def test_a_seeded_cubic_run_draws_keys_waveform_on_the_floor_grid(monkeypatch):
    """The drawn heterodyne traces of a whole run, against the waveform computed here from the same draws."""
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    np.random.seed(20261104)
    rlc_response_1('cubic')
    real_line, imag_line = plt.gcf().axes[1].lines[:2]

    # The example's own draws: amplitudes first, then phases, each zeroed at its two ends
    np.random.seed(20261104)
    amplitudes = np.random.rand(21)
    amplitudes[:2] = 0
    amplitudes[-3:] = 0
    phases = 2 * np.pi * np.random.rand(21)
    phases[:2] = 0
    phases[-3:] = 0

    # The whole grid, in units of the knot spacing
    position = np.linspace(0, 50e-6, MATLAB_POINT_COUNT) / (50e-6 / 20)
    amplitude = _keys_by_convolution(amplitudes, position)
    phase = _keys_by_convolution(phases, position)
    np.testing.assert_allclose(real_line.get_ydata(), amplitude * np.cos(phase), rtol=0, atol=1e-11)
    np.testing.assert_allclose(imag_line.get_ydata(), amplitude * np.sin(phase), rtol=0, atol=1e-11)


@pytest.mark.parametrize('interp_type', ['cubic', 'spline', 'pchip', 'makima'])
def test_a_run_accepts_the_methods_the_header_invites(monkeypatch, interp_type):
    """The whole example runs on the methods that interp1d would raise on or read differently."""
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    rlc_response_1(interp_type)
    assert _time_grid().size == MATLAB_POINT_COUNT


def test_the_lowpass_passes_below_its_edge_and_stops_by_60_db_well_above_it():
    """lowpass(x,0.1) of a unit impulse, read in frequency: flat to 0.1 of Nyquist, and the 60 dB of its public page."""
    impulse = np.zeros(201)
    impulse[100] = 1.0
    gain = np.abs(np.fft.rfft(_lowpass(impulse), 8192))
    nyquist_fraction = np.arange(gain.size) / (gain.size - 1)
    assert np.max(np.abs(20 * np.log10(gain[nyquist_fraction <= 0.1]))) < 0.1
    assert 20 * np.log10(np.max(gain[nyquist_fraction >= 0.3])) < -60
