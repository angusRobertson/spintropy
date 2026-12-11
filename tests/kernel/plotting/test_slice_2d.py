"""Click tests for src/spintropy/kernel/plotting/slice_2d.py: the two traces, and one-element fields.

slice_2d.m computes the two traces of a click with

    S_int=griddedInterpolant(F1,F2,transpose(S),'spline');
    trace_f1=transpose(S_int({x,f2}));
    trace_f2=S_int({f1,y});

which, until upstream's d7b1b602 (#683), read `trace_f1=S_int(ones(size(f2))*x,f2)` and
`trace_f2=S_int(f1,ones(size(f1))*y)`: the same interpolant at the same points, asked for point by
point. griddedInterpolant extrapolates with its method when no extrapolation method is named,
so a click beyond the data gives the spline's continuation.

Ground truth from MATLAB R2025b, by building the same interpolant on the
spectrum of _spectrum() below with no figure drawn, with the point-by-point form. slice_2d
agrees to 3.0e-13 relative on these traces, which sizes RTOL.

slice_2d.m doubles a one-element offset or sweep when isscalar is true, which it is for any
1 x 1, and its grumble counts with numel. slice_2d counts the elements the same way, so a
0-d array and a 1 x 1 array are each one element. Since d7b1b602 it doubles a one-element
zerofill too. Without that doubling slice_2d drew the contour panel of a homonuclear spectrum
given one point count and then failed at the first click, where the count of each trace is read.

The traces of a one-count click are checked against an identity that needs no MATLAB: on a
spectrum that is linear in both indices the spline is the spectrum itself, so in 'points' units
a click at (x, y) must return row x for F1 and column y for F2, which is what upstream's own
test asserts for a click at (3, 2).

Coverage: SCOPE31-PARTIAL -- this pins the two traces of a click and the count of the offset,
the sweep and the zerofill. The rest of the grumbler and the plotting of the traces are not
covered here.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402

from spintropy import slice_2d  # noqa: E402

# Worst relative disagreement with griddedInterpolant, measured 3.0e-13
RTOL = 1e-11

# S_int(ones(size(f2))*(-600),f2), with f1 running from -400 to 300 and f2 from -500 to 400
# fmt: off
MATLAB_TRACE_F1 = [-0.010473928820966703, -0.050863019495568686, -0.16638790420150334, -0.36666879972600086,
                   -0.54444176886118667, -0.54597242536999446, -0.37578944277891935, -0.18902863070792891,
                   -0.07635267678156954, -0.023496288586398323]

# S_int(f1,ones(size(f1))*600)
MATLAB_TRACE_F2 = [-0.00043384061867404234, -0.0030775865413865504, -0.011402948394109727, -0.025586745906850943,
                   -0.11399048181806297, -0.62377518204159133, -1.1053873508674434, -0.53786238392483676]
# fmt: on


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _spectrum() -> np.ndarray:
    """A small positive peak in one corner and a larger negative peak in the middle."""
    rows, cols = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 10), indexing='ij')
    return 0.5 * np.exp(-8 * ((rows - 0.7) ** 2 + (cols - 0.7) ** 2)) - np.exp(-4 * (rows**2 + cols**2))


def _click(x: float, y: float, spectrum: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Draw the three panels, click at (x, y) on the contour panel, and return the two traces."""
    spectrum = _spectrum() if spectrum is None else spectrum
    spin_system = {
        'sys': {'output': 'hush', 'disable': []},
        'inter': {'magnet': 14.1},
        'comp': {'isotopes': ['1H', '13C']},
    }
    parameters = {
        'spins': ['1H', '13C'],
        'offset': [0, 0],
        'sweep': [1000, 800],
        'zerofill': [10, 8],
        'axis_units': 'Hz',
    }
    slice_2d(spin_system, spectrum, parameters, 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'both')
    figure = plt.gcf()
    contour_axes, trace_f1_axes, trace_f2_axes = figure.axes[:3]

    # Zoom out past the data, as the matplotlib toolbar does, so that the click lands on the axes
    contour_axes.set_xlim(-800, 800)
    contour_axes.set_ylim(-800, 800)
    figure.canvas.draw()

    # Press the mouse button at the data point
    pixel_x, pixel_y = contour_axes.transData.transform((x, y))
    figure.canvas.callbacks.process(
        'button_press_event', MouseEvent('button_press_event', figure.canvas, pixel_x, pixel_y, 1)
    )
    return trace_f1_axes.lines[-1].get_ydata(), trace_f2_axes.lines[-1].get_ydata()


def test_a_click_beyond_the_horizontal_axis_gives_the_splines_continuation():
    """The F1 trace at x=-600, beyond the grid's -400, is the spline's and not a row of zeros."""
    trace_f1, _ = _click(-600.0, 0.0)
    np.testing.assert_allclose(trace_f1, MATLAB_TRACE_F1, rtol=RTOL, atol=0)


def test_a_click_beyond_the_vertical_axis_gives_the_splines_continuation():
    """The F2 trace at y=600, beyond the grid's 400, is the spline's and not a row of zeros."""
    _, trace_f2 = _click(0.0, 600.0)
    np.testing.assert_allclose(trace_f2, MATLAB_TRACE_F2, rtol=RTOL, atol=0)


def _bicubic(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
    """A separable cubic in each direction, which a not-a-knot spline reproduces exactly."""
    return (1 + x / 400 - 2 * (x / 400) ** 3) * (3 - y / 500 + (y / 500) ** 3)


@pytest.mark.parametrize('x, y', [(-600.0, 650.0), (500.0, -700.0)])
def test_a_click_past_a_corner_of_a_bicubic_reads_the_polynomial_itself(x, y):
    """Both traces of a click past the grid continue the polynomial, whatever the spline's digits."""
    f1 = -400.0 + 100.0 * np.arange(8)
    f2 = -500.0 + 100.0 * np.arange(10)
    trace_f1, trace_f2 = _click(x, y, _bicubic(*np.meshgrid(f1, f2, indexing='ij')))
    np.testing.assert_allclose(trace_f1, _bicubic(x, f2), rtol=1e-10, atol=0)
    np.testing.assert_allclose(trace_f2, _bicubic(f1, y), rtol=1e-10, atol=0)


def _draw_homonuclear(sweep, offset) -> dict:
    """Draw the spectrum of _spectrum() with one working spin, and return what the contour panel shows."""
    spin_system = {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}, 'comp': {'isotopes': ['1H']}}
    parameters = {'spins': ['1H'], 'offset': offset, 'sweep': sweep, 'zerofill': [10, 8], 'axis_units': 'Hz'}
    slice_2d(spin_system, _spectrum(), parameters, 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'both')
    contour_axes = plt.gcf().axes[0]
    return {'x': contour_axes.get_xlim(), 'y': contour_axes.get_ylim(), 'sweep': parameters['sweep']}


@pytest.mark.parametrize(
    'form',
    [np.float64, lambda x: [x], lambda x: np.array([x]), np.array, lambda x: np.array([[x]])],
    ids=['numpy-float', 'list-of-one', 'one-element-array', '0-d-array', '1x1-array'],
)
def test_one_element_of_either_field_draws_what_the_number_draws(form):
    """isscalar is true for any 1 x 1, so slice_2d.m doubles each form the same way."""
    expected = _draw_homonuclear(1000.0, 10.0)
    for sweep, offset in [(form(1000.0), form(10.0)), (form(1000.0), 10.0), (1000.0, form(10.0))]:
        drawn = _draw_homonuclear(sweep, offset)
        assert drawn['x'] == expected['x']
        assert drawn['y'] == expected['y']
        assert drawn['sweep'] == [1000.0, 1000.0]


def _click_homonuclear(zerofill, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Draw an 8 x 8 spectrum that is linear in both indices with one working spin, in points, and click once.

    The click is given its data coordinates exactly, as a stand-in for ginput returns them, so that the
    traces are the interpolant's at (x, y) and not at the nearest pixel.
    """
    spin_system = {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}, 'comp': {'isotopes': ['1H']}}
    parameters = {'spins': ['1H'], 'offset': 0, 'sweep': 1000, 'zerofill': zerofill, 'axis_units': 'points'}
    slice_2d(spin_system, _linear_spectrum(), parameters, 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'positive')
    figure = plt.gcf()
    contour_axes, trace_f1_axes, trace_f2_axes = figure.axes[:3]
    figure.canvas.draw()
    pixel_x, pixel_y = contour_axes.transData.transform((x, y))
    click = MouseEvent('button_press_event', figure.canvas, pixel_x, pixel_y, 1)
    assert click.inaxes is contour_axes
    click.xdata, click.ydata = x, y
    figure.canvas.callbacks.process('button_press_event', click)
    (line_f1,) = trace_f1_axes.lines
    (line_f2,) = trace_f2_axes.lines
    return np.asarray(line_f1.get_ydata()), np.asarray(line_f2.get_ydata())


def _linear_spectrum() -> np.ndarray:
    """reshape(1:64,8,8): element (r, c), counted from one, is r + 8*(c - 1), so no row equals a column."""
    return np.arange(1.0, 65.0).reshape((8, 8), order='F')


# Every form of one point count that MATLAB's isscalar answers true for
ONE_COUNT_FORMS = {
    'int': 8,
    'numpy-int': np.int64(8),
    'float': 8.0,
    'list-of-one': [8],
    'one-element-array': np.array([8]),
    '0-d-array': np.array(8),
    '1x1-array': np.array([[8]]),
}


@pytest.mark.parametrize('form', list(ONE_COUNT_FORMS))
def test_one_point_count_gives_the_row_and_the_column_of_the_click(form):
    """A click at (3, 6) in points: F1 is row three and F2 is column six of the linear spectrum, eight points each.

    The spline of data linear in each index is that data, so the expected traces are the spectrum's own elements.
    The largest is 64, and the tolerance is twelve digits of it.
    """
    trace_f1, trace_f2 = _click_homonuclear(ONE_COUNT_FORMS[form], 3.0, 6.0)
    spectrum = _linear_spectrum()
    assert trace_f1.shape == (8,) and trace_f2.shape == (8,)
    np.testing.assert_allclose(trace_f1, spectrum[2, :], rtol=0, atol=64e-12)
    np.testing.assert_allclose(trace_f2, spectrum[:, 5], rtol=0, atol=64e-12)


@pytest.mark.parametrize('form', list(ONE_COUNT_FORMS))
def test_one_point_count_draws_the_traces_two_equal_counts_draw(form):
    """isscalar is true for any 1 x 1, so slice_2d.m doubles each form into the pair, and the pair's traces follow."""
    expected_f1, expected_f2 = _click_homonuclear([8, 8], 2.5, 7.25)
    trace_f1, trace_f2 = _click_homonuclear(ONE_COUNT_FORMS[form], 2.5, 7.25)
    np.testing.assert_array_equal(trace_f1, expected_f1)
    np.testing.assert_array_equal(trace_f2, expected_f2)


@pytest.mark.parametrize('count', [0, 3, 4])
@pytest.mark.parametrize('field', ['sweep', 'offset'])
def test_any_other_count_is_refused(field, count):
    """numel must be one or two; np.ones((2, 2)) counts four, as MATLAB's numel does, where len() would count two."""
    spin_system = {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}, 'comp': {'isotopes': ['1H']}}
    parameters = {'spins': ['1H'], 'offset': 10.0, 'sweep': 1000.0, 'zerofill': [10, 8], 'axis_units': 'Hz'}
    parameters[field] = np.ones((2, 2)) if count == 4 else np.ones(count)

    with pytest.raises(ValueError, match=f'{field}.* should have one or two elements'):
        slice_2d(spin_system, _spectrum(), parameters, 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'both')
