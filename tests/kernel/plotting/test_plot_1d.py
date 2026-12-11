"""Line-spec and matrix tests for kernel/plotting/plot_1d.py.

plot_1d.m draws its spectrum with

    plot(ax,spectrum,varargin{:});

so whatever follows the parameters, a line spec such as 'r-' included,
reaches MATLAB's plot() after the axis and the spectrum, and a matrix of
spectra reaches it whole, where plot(vector, matrix) draws one line per
column. Two groups of examples depend on that:

- holeburn_gd_dota_powder, holeburn_nitroxide_powder and kbr_mas_fitting
  pass a line spec as a fourth positional argument. A plot_1d that took
  keyword arguments only would raise "plot_1d() takes 3 positional arguments
  but 4 were given" at their first plot.
- sat_rec_strychnine and inv_rec_strychnine plot a 4096 x 11 matrix of
  spectra. Flattened into one vector of 45056 points, it would make
  matplotlib raise "x and y must have same first dimension, but have shapes
  (4096,) and (45056,)" once the simulation had finished.

Each test below is one of those calls reduced to a one-proton spin system,
or a check that the vector path they share is unchanged. The figures are
drawn on the Agg backend and never shown.

The last four tests take none of their expectations from the code under test.
Their inputs are those of a probe that ran plot_1d.m itself in MATLAB R2025b,
and what they expect is what MATLAB drew: each line spec's
colour, line style and marker; sat_rec_strychnine.m's own call, with 64
points, whose axis is also worked by hand from ft_axis.m and axis_1d.m; a
matrix drawn as its columns, one line each and in order, a square matrix
included, which must also equal what its columns draw one call at a time;
and a complex matrix drawn as its real columns and then its imaginary ones,
as the two recursive calls of plot_1d.m draw them.

The defaults of plot_1d.m set a zero offset when

    (~isfield(parameters,'offset'))&&isscalar(parameters.sweep)

and MATLAB's isscalar is true for any 1 x 1 array. np.isscalar is true for a
Python or numpy number and false for a list of one, a 0-d array and a
one-element array, so a sweep tested with it would make a one-element sweep
given as any of those, with no offset, raise "offset should be specified in
parameters['offset'] variable." where plot_1d.m plots at zero offset. The
last five tests pin the element count: each form of a one-element sweep is
drawn on the axis that ft_axis.m gives at zero offset, worked by hand; a
two-element sweep takes no offset, since isscalar is false for it; a call
with no sweep at all is refused by the grumble; each form of a one-element
sweep, with no offset, draws the same line as a numeric sweep with the zero
offset that the defaults of plot_1d.m write, zeros(size(parameters.spins)),
given explicitly; and an empty sweep, for which isscalar is false, takes no
offset, so the grumble of plot_1d.m refuses it for want of one.

The grumble of plot_1d.m indexes a two-element sweep linearly and refuses a
non-numeric one, so the last tests draw a 1 x 2 row and a 2 x 1 column as the
list they hold, a 1 x 1 array as the number it holds, and refuse what MATLAB
R2025b refused: a char, a logical, a cell and a complex sweep,
each with 'elements of parameters.sweep must be real numbers.'.

The last tests pin the direction of the axis against what plot_1d.m drew in
MATLAB R2025b. xlim tight makes the limits increasing whichever
way the axis vector runs, and XDir reverse puts the larger limit on the left,
however often it is set.

xlim tight and ylim padded set how the limits of the axes are fitted, not the
limits themselves: tight fits x to all the data on the axes, and padded widens
the range of y by about 7% of it on each side, as MATLAB's documentation of
ylim says and most of its figures of plot_1d's callers show. The limit tests check the
padding of one spectrum and of a complex one, a second call on a narrower axis
that must not crop the first, and a line held on the axes afterwards, which
refits both limits as it would on MATLAB's axes.

The lines plot_1d draws are 0.5 pt wide, the width MATLAB R2025b gives a line
that plot() draws with no LineWidth named, unless the caller's keywords give a
width, as linewidth or as its alias lw, which then reaches every line as given.
The width tests draw under matplotlib's own default width of 1.5 pt, which the
lines must not take: one spectrum, a matrix of them, and a complex spectrum
with a line spec, whose two recursive calls each draw a line.

plot_1d.m labels its axis with kxlabel, and so does plot_1d: the label test
compares the axes it draws with axes that kxlabel labelled with the same text,
the label and every tick label alike.

plot_1d.m draws box on; kgrid; and so does plot_1d: the grid test reads the
colour of every grid line, which is kgrid.m's [0.85 0.85 0.85] and not
matplotlib's default grey, the grid under the data, and the box, for a real
and a complex spectrum.

Coverage: SCOPE31-PARTIAL -- this pins the line spec, the matrix of spectra,
the derivative path that follows them, the default offset of a sweep of none,
one or two elements, the shape and the type of the sweep, the direction of the
axis, how its limits are fitted, the width of the lines, the label of the
axis and its grid. The other grumble branches and the axis units are not
covered here.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgb, to_rgba

from spintropy import axis_1d, fdvec, kxlabel, plot_1d, spin

# The matrix that sat_rec_strychnine and inv_rec_strychnine plot
ZEROFILL = 4096
N_SPECTRA = 11

# What MATLAB R2025b's plot_1d.m drew for each line spec used below, as its
# plot() documents them: the colour's RGB triple, the
# line style and the marker, MATLAB's 'none' written as matplotlib reports it
MATLAB_LINE_SPECS = {
    'r-': ((1.0, 0.0, 0.0), '-', 'None'),
    'b-': ((0.0, 0.0, 1.0), '-', 'None'),
    'k-': ((0.0, 0.0, 0.0), '-', 'None'),
    'r.': ((1.0, 0.0, 0.0), 'None', '.'),
    'k--': ((0.0, 0.0, 0.0), '--', 'None'),
}


@pytest.fixture
def spin_system():
    """The fields that plot_1d and axis_1d read, for one proton at 14.1 T."""
    return {'sys': {'output': 'hush'}, 'comp': {'isotopes': ['1H']}, 'inter': {'magnet': 14.1}}


@pytest.fixture
def parameters():
    """An offset and sweep axis in Hz, as the strychnine examples use."""
    return {
        'spins': ['1H'],
        'sweep': 2500.0,
        'offset': 0.0,
        'zerofill': ZEROFILL,
        'axis_units': 'Hz',
        'invert_axis': 0,
    }


@pytest.fixture
def figure():
    """A fresh figure, current while the test draws, closed after it."""
    fig = plt.figure()
    yield fig
    plt.close(fig)


def _spectrum(n_points: int) -> np.ndarray:
    """A positive line with a negative shoulder, so that its scaled copies all differ."""
    grid = np.linspace(-3.0, 3.0, n_points)
    return np.exp(-(grid**2)) - 0.5 * np.exp(-((grid - 1.0) ** 2))


def test_a_line_spec_reaches_the_line(spin_system, parameters, figure):
    """kbr_mas_fitting's call: the fourth positional argument is the line spec."""
    spectrum = _spectrum(ZEROFILL)
    plot_1d(spin_system, spectrum, parameters, 'r.')

    lines = figure.axes[0].get_lines()
    assert len(lines) == 1
    assert to_rgba(lines[0].get_color()) == to_rgba('r')
    assert lines[0].get_marker() == '.'
    assert lines[0].get_linestyle() == 'None'
    np.testing.assert_array_equal(lines[0].get_ydata(), spectrum)


def test_a_line_spec_reaches_both_lines_of_a_complex_spectrum(spin_system, parameters, figure):
    """The recursion that draws the real and the imaginary part passes the line spec on to both."""
    spectrum = _spectrum(ZEROFILL)
    plot_1d(spin_system, spectrum + 2j * spectrum, parameters, 'b--')

    lines = figure.axes[0].get_lines()
    assert len(lines) == 2
    for line in lines:
        assert to_rgba(line.get_color()) == to_rgba('b')
        assert line.get_linestyle() == '--'
    np.testing.assert_array_equal(lines[0].get_ydata(), spectrum)
    np.testing.assert_array_equal(lines[1].get_ydata(), 2.0 * spectrum)
    assert [text.get_text() for text in figure.axes[0].get_legend().get_texts()] == ['real', 'imag']


def test_a_line_spec_and_keywords_reach_the_same_line(spin_system, parameters, figure):
    """varargin can carry a line spec and line properties; the properties come as keywords."""
    plot_1d(spin_system, _spectrum(ZEROFILL), parameters, 'k-', linewidth=3.0)

    line = figure.axes[0].get_lines()[0]
    assert to_rgba(line.get_color()) == to_rgba('k')
    assert line.get_linestyle() == '-'
    assert line.get_linewidth() == 3.0


def test_a_matrix_of_spectra_draws_one_line_per_column(spin_system, parameters, figure):
    """sat_rec_strychnine's call: a 4096 x 11 matrix is eleven lines, each a column against the axis."""
    spectra = np.outer(_spectrum(ZEROFILL), np.linspace(-1.0, 1.0, N_SPECTRA))
    plot_1d(spin_system, spectra, parameters)

    lines = figure.axes[0].get_lines()
    assert len(lines) == N_SPECTRA
    axis, _ = axis_1d(spin_system, parameters)
    for column, line in enumerate(lines):
        np.testing.assert_array_equal(line.get_xdata(), axis)
        np.testing.assert_array_equal(line.get_ydata(), spectra[:, column])


def test_a_column_vector_draws_one_line(spin_system, parameters, figure):
    """An (N, 1) column, MATLAB's shape for one spectrum, is one line of N points."""
    spectrum = _spectrum(ZEROFILL)
    plot_1d(spin_system, spectrum[:, np.newaxis], parameters)

    lines = figure.axes[0].get_lines()
    assert len(lines) == 1
    np.testing.assert_array_equal(lines[0].get_ydata(), spectrum)


def test_the_derivative_of_a_matrix_is_refused_as_fdvec_refuses_it(spin_system, parameters, figure):
    """fdvec.m refuses anything that is not a vector, so plot_1d.m cannot differentiate a matrix."""
    parameters['derivative'] = 1
    spectra = np.outer(_spectrum(ZEROFILL), np.ones(3))

    with pytest.raises(ValueError, match='x argument must be a vector'):
        plot_1d(spin_system, spectra, parameters)


def test_the_derivative_of_a_vector_is_drawn(spin_system, parameters, figure):
    """parameters['derivative'] draws fdvec(spectrum, 5, 1), as plot_1d.m does."""
    parameters['derivative'] = 1
    spectrum = _spectrum(ZEROFILL)
    plot_1d(spin_system, spectrum, parameters)

    line = figure.axes[0].get_lines()[0]
    np.testing.assert_array_equal(line.get_ydata(), fdvec(spectrum, 5, 1))


@pytest.mark.parametrize(
    'line_specs',
    [('r-', 'b-', 'k-'), ('r-', 'b-'), ('r.', 'b-')],
    ids=['holeburn_nitroxide_powder', 'holeburn_gd_dota_powder', 'kbr_mas_fitting'],
)
def test_each_line_spec_example_draws_what_matlab_draws(spin_system, parameters, figure, line_specs):
    """One example's plot_1d calls, in order, onto held axes: a line per call, in MATLAB's colour, style and marker."""
    spectra = [(n + 1) * _spectrum(ZEROFILL) for n in range(len(line_specs))]
    for spectrum, line_spec in zip(spectra, line_specs):
        plot_1d(spin_system, spectrum, parameters, line_spec)

    lines = figure.axes[0].get_lines()
    assert len(lines) == len(line_specs)
    for line, spectrum, line_spec in zip(lines, spectra, line_specs):
        colour, line_style, marker = MATLAB_LINE_SPECS[line_spec]
        assert to_rgb(line.get_color()) == colour
        assert line.get_linestyle() == line_style
        assert line.get_marker() == marker
        np.testing.assert_array_equal(line.get_ydata(), spectrum)


def test_the_strychnine_call_draws_each_column_on_the_axis_of_ft_axis_m(figure):
    """sat_rec_strychnine.m's call with 64 points: eleven lines, the matrix's columns, on the hand-worked ppm axis."""
    spin_system = {'sys': {'output': 'hush'}, 'comp': {'isotopes': ['1H']}, 'inter': {'magnet': 5.9}}
    parameters = {
        'spins': ['1H'],
        'offset': 1250,
        'sweep': 2500,
        'npoints': 64,
        'max_delay': 0.5,
        'n_delays': 10,
        'axis_units': 'ppm',
        'invert_axis': 1,
    }
    # MATLAB's reshape(1:704,64,11), which fills the columns in turn
    spectra = np.arange(1.0, 705.0).reshape(64, 11, order='F')
    plot_1d(spin_system, spectra, parameters)

    # ft_axis.m for an even count: npoints+1 points across the sweep, the last dropped, the offset added
    offset_axis = np.linspace(-1250.0, 1250.0, 65)[:-1] + 1250.0
    # axis_1d.m's ppm case, with the magnetogyric ratio that spin() gives for 1H
    carrier_frequency = -spin('1H')[1] * 5.9 / (2 * np.pi)
    ppm_axis = -1e6 * offset_axis / carrier_frequency

    lines = figure.axes[0].get_lines()
    assert len(lines) == 11
    for column, line in enumerate(lines):
        np.testing.assert_allclose(line.get_xdata(), ppm_axis, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(line.get_ydata(), spectra[:, column])

    # The first three points and the last of the axis MATLAB drew for this call
    matlab_points = [0.0, 0.15549917353609619, 0.31099834707219237, 9.7964479327740595]
    np.testing.assert_allclose(lines[0].get_xdata()[[0, 1, 2, -1]], matlab_points, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(('n_rows', 'n_columns'), [(4, 4), (8, 3)], ids=['square', 'tall'])
def test_a_matrix_draws_what_its_columns_draw_one_at_a_time(spin_system, parameters, figure, n_rows, n_columns):
    """MATLAB's plot(x, Y) draws column k of Y as line k, a square Y included: a matrix is its columns in turn."""
    parameters['zerofill'] = n_rows
    # MATLAB's reshape(1:n_rows*n_columns,n_rows,n_columns), which fills the columns in turn
    spectra = np.arange(1.0, n_rows * n_columns + 1.0).reshape(n_rows, n_columns, order='F')
    whole_axes, column_axes = figure.subplots(1, 2)

    # The matrix in one call on the left, and its columns one call each on the right
    plt.sca(whole_axes)
    plot_1d(spin_system, spectra, parameters)
    plt.sca(column_axes)
    for column in range(n_columns):
        plot_1d(spin_system, spectra[:, column], parameters)

    whole_lines = whole_axes.get_lines()
    column_lines = column_axes.get_lines()
    assert len(whole_lines) == len(column_lines) == n_columns
    for k, (whole_line, column_line) in enumerate(zip(whole_lines, column_lines)):
        np.testing.assert_array_equal(whole_line.get_xdata(), column_line.get_xdata())
        np.testing.assert_array_equal(whole_line.get_ydata(), column_line.get_ydata())
        # MATLAB drew line k as the k-th run of n_rows integers, the k-th column
        np.testing.assert_array_equal(whole_line.get_ydata(), np.arange(k * n_rows + 1.0, (k + 1) * n_rows + 1.0))


def test_a_complex_matrix_draws_its_real_columns_then_its_imaginary_columns(spin_system, parameters, figure):
    """plot_1d.m recurses on real(spectrum), then imag(spectrum), with varargin: six lines for 4 x 3, all 'k--'."""
    parameters['zerofill'] = 4
    # MATLAB's reshape(1:12,4,3)+1i*reshape(101:112,4,3)
    spectra = np.arange(1.0, 13.0).reshape(4, 3, order='F') + 1j * np.arange(101.0, 113.0).reshape(4, 3, order='F')
    plot_1d(spin_system, spectra, parameters, 'k--')

    lines = figure.axes[0].get_lines()
    assert len(lines) == 6
    # The six runs of four integers MATLAB drew, in order: the real columns, then the imaginary ones
    matlab_lines = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [101, 102, 103, 104],
        [105, 106, 107, 108],
        [109, 110, 111, 112],
    ]
    colour, line_style, marker = MATLAB_LINE_SPECS['k--']
    for line, matlab_line in zip(lines, matlab_lines):
        np.testing.assert_array_equal(line.get_ydata(), matlab_line)
        assert to_rgb(line.get_color()) == colour
        assert line.get_linestyle() == line_style
        assert line.get_marker() == marker
    assert [text.get_text() for text in figure.axes[0].get_legend().get_texts()] == ['real', 'imag']


# A sweep of one element as a number, a list of one, a 0-d array and a one-element array
ONE_ELEMENT_SWEEPS = [2500.0, [2500.0], np.array(2500.0), np.array([2500.0])]
ONE_ELEMENT_SWEEP_IDS = ['float', 'list-of-one', '0-d-array', 'one-element-array']


@pytest.mark.parametrize('sweep', ONE_ELEMENT_SWEEPS, ids=ONE_ELEMENT_SWEEP_IDS)
def test_a_one_element_sweep_without_an_offset_is_drawn_at_zero_offset(spin_system, figure, sweep):
    """isscalar(parameters.sweep) is true for any 1 x 1, so plot_1d.m sets a zero offset and plots."""
    parameters = {'spins': ['1H'], 'sweep': sweep, 'zerofill': 64, 'axis_units': 'Hz', 'invert_axis': 0}
    spectrum = _spectrum(64)
    plot_1d(spin_system, spectrum, parameters)

    # ft_axis.m for an even count at zero offset: 65 points across the sweep, the last dropped
    lines = figure.axes[0].get_lines()
    assert len(lines) == 1
    np.testing.assert_allclose(lines[0].get_xdata(), np.linspace(-1250.0, 1250.0, 65)[:-1], rtol=1e-12, atol=1e-9)
    np.testing.assert_array_equal(lines[0].get_ydata(), spectrum)

    # The default goes into plot_1d's own copy of the parameters, as into the .m's copy of the struct
    assert 'offset' not in parameters


def test_a_two_element_sweep_takes_no_default_offset(spin_system, figure):
    """isscalar is false for two elements, so plot_1d.m sets no offset and draws across the two extents."""
    parameters = {'spins': ['1H'], 'sweep': [-1000.0, 3000.0], 'zerofill': 64, 'axis_units': 'Hz', 'invert_axis': 0}
    plot_1d(spin_system, _spectrum(64), parameters)

    # axis_1d.m's two-element case: linspace from the first extent to the second
    lines = figure.axes[0].get_lines()
    assert len(lines) == 1
    np.testing.assert_allclose(lines[0].get_xdata(), np.linspace(-1000.0, 3000.0, 64), rtol=1e-12, atol=1e-9)


def test_a_call_without_a_sweep_is_refused(spin_system, figure):
    """With neither a sweep nor an offset there is nothing to default from, and the call is refused."""
    parameters = {'spins': ['1H'], 'zerofill': 64, 'axis_units': 'Hz', 'invert_axis': 0}

    with pytest.raises(ValueError, match='sweep width should be specified'):
        plot_1d(spin_system, _spectrum(64), parameters)


# Each one-element sweep beside the plain number it stands for: the containers np.isscalar refused, then numbers
DEFAULTED_SWEEPS = [[2500.0], [2500], np.array(2500.0), np.array([2500.0]), np.float64(2500.0), 2500]
DEFAULTED_SWEEP_IDS = ['list-of-one', 'list-of-one-int', '0-d-array', 'one-element-array', 'numpy-float', 'int']


@pytest.mark.parametrize('sweep', DEFAULTED_SWEEPS, ids=DEFAULTED_SWEEP_IDS)
def test_a_one_element_sweep_draws_what_an_explicit_zero_offset_draws(spin_system, figure, sweep):
    """The defaults of plot_1d.m write parameters.offset=zeros(size(parameters.spins)) for any 1 x 1 sweep."""
    defaulted_axes, explicit_axes = figure.subplots(1, 2)
    spectrum = _spectrum(64)

    # The sweep in its own form with no offset, and as a number with that zero offset written in, units defaulted
    plt.sca(defaulted_axes)
    plot_1d(spin_system, spectrum, {'spins': ['1H'], 'sweep': sweep, 'zerofill': 64})
    plt.sca(explicit_axes)
    plot_1d(spin_system, spectrum, {'spins': ['1H'], 'sweep': 2500.0, 'offset': [0.0], 'zerofill': 64})

    # The same one line on both, on the same inverted ppm axis
    (defaulted_line,) = defaulted_axes.get_lines()
    (explicit_line,) = explicit_axes.get_lines()
    np.testing.assert_array_equal(defaulted_line.get_xdata(), explicit_line.get_xdata())
    np.testing.assert_array_equal(defaulted_line.get_ydata(), explicit_line.get_ydata())
    assert defaulted_axes.get_xlim() == explicit_axes.get_xlim()
    assert defaulted_axes.xaxis_inverted() and explicit_axes.xaxis_inverted()


@pytest.mark.parametrize('sweep', [[], np.array([])], ids=['empty-list', 'empty-array'])
def test_an_empty_sweep_without_an_offset_is_refused_for_want_of_an_offset(spin_system, figure, sweep):
    """isscalar([]) is false, so plot_1d.m writes no offset, and its grumble stops at 'offset should be specified'."""
    parameters = {'spins': ['1H'], 'sweep': sweep, 'zerofill': 64}

    with pytest.raises(ValueError, match=r"offset should be specified in parameters\['offset'\] variable"):
        plot_1d(spin_system, _spectrum(64), parameters)

    # The refusal leaves the caller's parameters as they were
    assert 'offset' not in parameters


@pytest.mark.parametrize(
    'sweep',
    [np.array([[-1000.0, 3000.0]]), np.array([[-1000.0], [3000.0]])],
    ids=['1x2-row', '2x1-column'],
)
def test_a_two_element_sweep_in_two_dimensions_draws_what_the_list_draws(spin_system, figure, sweep):
    """parameters.sweep(1) and parameters.sweep(2) index linearly, so the shape of the two elements means nothing."""
    row_axes, list_axes = figure.subplots(1, 2)
    common = {'spins': ['1H'], 'zerofill': 64, 'axis_units': 'Hz', 'invert_axis': 0}

    plt.sca(row_axes)
    plot_1d(spin_system, _spectrum(64), {**common, 'sweep': sweep})
    plt.sca(list_axes)
    plot_1d(spin_system, _spectrum(64), {**common, 'sweep': [-1000.0, 3000.0]})

    np.testing.assert_array_equal(row_axes.get_lines()[0].get_xdata(), list_axes.get_lines()[0].get_xdata())
    assert row_axes.get_lines()[0].get_xdata()[-1] == 3000.0


def test_a_row_in_the_wrong_order_is_refused_as_the_list_is(spin_system, figure):
    """The grumble compares the two elements, whatever holds them."""
    parameters = {'spins': ['1H'], 'sweep': np.array([[3000.0, -1000.0]]), 'zerofill': 64, 'axis_units': 'Hz'}

    with pytest.raises(ValueError, match='must be smaller than the second'):
        plot_1d(spin_system, _spectrum(64), parameters)


def test_a_one_by_one_sweep_draws_what_the_number_draws_with_no_numpy_warning(spin_system, figure):
    """isscalar is true for a 1 x 1, and numpy 2.3 deprecates the float() of an array with ndim > 0."""
    array_axes, number_axes = figure.subplots(1, 2)
    common = {'spins': ['1H'], 'zerofill': 64, 'axis_units': 'Hz', 'invert_axis': 0}

    plt.sca(array_axes)
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        plot_1d(spin_system, _spectrum(64), {**common, 'sweep': np.array([[2500.0]])})
    plt.sca(number_axes)
    plot_1d(spin_system, _spectrum(64), {**common, 'sweep': 2500.0})

    np.testing.assert_array_equal(array_axes.get_lines()[0].get_xdata(), number_axes.get_lines()[0].get_xdata())


@pytest.mark.parametrize(
    'sweep',
    ['abc', True, None, [None], (None, None), [1.0 + 2.0j, 3.0]],
    ids=['string', 'bool', 'none', 'list-of-none', 'tuple-of-none', 'complex'],
)
def test_a_sweep_that_is_not_real_numbers_is_refused_as_plot_1d_m_refuses_it(spin_system, figure, sweep):
    """(~isnumeric(parameters.sweep))||(~isreal(parameters.sweep)) is the grumble's first look at the sweep."""
    parameters = {'spins': ['1H'], 'sweep': sweep, 'zerofill': 64, 'axis_units': 'Hz'}

    with pytest.raises(ValueError, match=r"elements of parameters\['sweep'\] must be real numbers"):
        plot_1d(spin_system, _spectrum(64), parameters)


# What plot_1d.m drew in MATLAB R2025b, for a 1000 Hz sweep, zero offset, 64 points and a
# magnet of 14.1 T: the spin, the units, the first and the last element of the axis, each rounded to 12 digits
MATLAB_AXES = [
    ('15N', 'ppm', 8.21755947833, -7.96076074463),
    ('1H', 'GHz-labframe', -0.600341946294, -0.600342930669),
    ('1H', 'ppm', -0.832857984783, 0.806831172759),
]
MATLAB_AXIS_IDS = ['15N-ppm-descending', '1H-labframe-descending', '1H-ppm-ascending']

# The margin that ylim padded adds on each side, as a fraction of the data range. MATLAB's documentation of ylim
# gives it as approximately 7%, and most of MATLAB's own figures of plot_1d's callers show 7% on each side
MATLAB_PADDING = 0.07


def _axis_parameters(spin: str, units: str, invert_axis: int) -> dict:
    """The parameters of the probe that gave MATLAB_AXES."""
    return {
        'spins': [spin],
        'sweep': 1000.0,
        'offset': 0.0,
        'zerofill': 64,
        'axis_units': units,
        'invert_axis': invert_axis,
    }


@pytest.fixture
def two_isotopes():
    """The fields that plot_1d and axis_1d read, for the two isotopes of MATLAB_AXES."""
    return {'sys': {'output': 'hush'}, 'comp': {'isotopes': ['15N', '1H']}, 'inter': {'magnet': 14.1}}


@pytest.mark.parametrize('spin, units, first, last', MATLAB_AXES, ids=MATLAB_AXIS_IDS)
def test_an_inverted_axis_has_its_maximum_on_the_left_whichever_way_it_runs(
    two_isotopes, figure, spin, units, first, last
):
    """xlim tight makes the limits increasing, and XDir reverse then puts the larger one on the left."""
    plot_1d(two_isotopes, _spectrum(64), _axis_parameters(spin, units, 1))

    # The axis is the one MATLAB drew, in the order MATLAB's axis_1d returned it
    (line,) = plt.gca().get_lines()
    np.testing.assert_allclose(line.get_xdata()[[0, -1]], [first, last], rtol=1e-11, atol=0)

    # The limits are the two ends, and the left one is the larger
    assert plt.gca().get_xlim() == (max(line.get_xdata()[[0, -1]]), min(line.get_xdata()[[0, -1]]))
    assert plt.gca().xaxis_inverted()


@pytest.mark.parametrize('spin, units, first, last', MATLAB_AXES, ids=MATLAB_AXIS_IDS)
def test_an_axis_left_alone_has_its_maximum_on_the_right_whichever_way_it_runs(
    two_isotopes, figure, spin, units, first, last
):
    """XDir stays normal without invert_axis, and xlim tight still makes the limits increasing."""
    plot_1d(two_isotopes, _spectrum(64), _axis_parameters(spin, units, 0))

    (line,) = plt.gca().get_lines()
    assert plt.gca().get_xlim() == (min(line.get_xdata()[[0, -1]]), max(line.get_xdata()[[0, -1]]))
    assert not plt.gca().xaxis_inverted()


def test_setting_the_direction_again_does_not_toggle_it(two_isotopes, figure):
    """XDir reverse sets a direction: four calls on one axes leave the maximum on the left, as one call does."""
    for _ in range(4):
        plot_1d(two_isotopes, _spectrum(64), _axis_parameters('15N', 'ppm', 1))
        assert plt.gca().get_xlim()[0] > plt.gca().get_xlim()[1]


def test_a_complex_spectrum_on_a_descending_axis_has_its_maximum_on_the_left(two_isotopes, figure):
    """The two recursive calls of the complex branch each set the direction, and it stays set."""
    plot_1d(two_isotopes, _spectrum(64) * (1.0 + 1.0j), _axis_parameters('15N', 'ppm', 1))
    assert len(plt.gca().get_lines()) == 2
    assert plt.gca().get_xlim()[0] > plt.gca().get_xlim()[1]


def _padded(values: np.ndarray) -> tuple[float, float]:
    """The limits that ylim padded gives: the data range, widened on each side by MATLAB_PADDING of it."""
    data_range = np.max(values) - np.min(values)
    return (np.min(values) - MATLAB_PADDING * data_range, np.max(values) + MATLAB_PADDING * data_range)


def test_the_y_axis_is_padded_by_seven_percent_of_the_data_range(spin_system, parameters, figure):
    """ylim padded: the y limits are the range of the spectrum, widened by 7% of it above and below."""
    spectrum = _spectrum(ZEROFILL)
    plot_1d(spin_system, spectrum, parameters)

    assert figure.axes[0].get_ylim() == pytest.approx(_padded(spectrum), rel=1e-12, abs=1e-15)


def test_the_padding_of_a_complex_spectrum_spans_both_of_its_lines(spin_system, parameters, figure):
    """The two recursive calls draw on one axes, and the padding is 7% of the range of both lines together."""
    spectrum = _spectrum(ZEROFILL)
    plot_1d(spin_system, spectrum - 3j * spectrum, parameters)

    both_lines = np.concatenate([spectrum, -3.0 * spectrum])
    assert figure.axes[0].get_ylim() == pytest.approx(_padded(both_lines), rel=1e-12, abs=1e-15)


@pytest.mark.parametrize('invert_axis', [0, 1], ids=['left-alone', 'inverted'])
def test_held_calls_on_different_axes_fit_the_x_axis_to_every_line(spin_system, parameters, figure, invert_axis):
    """xlim tight fits the x limits to all the data on the axes, so a narrower second call does not crop the first."""
    parameters['invert_axis'] = invert_axis
    plot_1d(spin_system, _spectrum(ZEROFILL), parameters)
    plot_1d(spin_system, _spectrum(ZEROFILL), {**parameters, 'offset': 1000.0, 'sweep': 1000.0})

    # ft_axis.m for an even count: npoints+1 points across the sweep, the last dropped, the offset added
    wide_axis = np.linspace(-1250.0, 1250.0, ZEROFILL + 1)[:-1]
    narrow_axis = np.linspace(-500.0, 500.0, ZEROFILL + 1)[:-1] + 1000.0
    ends = (min(wide_axis[0], narrow_axis[0]), max(wide_axis[-1], narrow_axis[-1]))

    # The two ends of the two axes together, the larger on the left when inverted
    expected = ends[::-1] if invert_axis else ends
    assert figure.axes[0].get_xlim() == pytest.approx(expected, rel=1e-12)


def test_a_line_held_on_the_axes_later_is_fitted_and_padded_with_the_spectrum(spin_system, parameters, figure):
    """The limit methods stay set on the axes, so a line plotted onto them afterwards refits both limits, inverted."""
    parameters['invert_axis'] = 1
    plot_1d(spin_system, _spectrum(ZEROFILL), parameters)
    plt.plot([-2000.0, 3000.0], [-4.0, 6.0])

    axes = figure.axes[0]
    assert axes.get_xlim() == pytest.approx((3000.0, -2000.0), rel=1e-12)
    assert axes.get_ylim() == pytest.approx((-4.7, 6.7), rel=1e-12)
    assert axes.xaxis_inverted()


@pytest.mark.parametrize('invert_axis', [0, 1], ids=['left-alone', 'inverted'])
@pytest.mark.parametrize(
    'units', ['ppm', 'Gauss', 'mT', 'Hz', 'kHz', 'MHz', 'MHz-labframe', 'GHz', 'GHz-labframe', 'gtensor', 'points']
)
@pytest.mark.parametrize('spin', ['1H', '15N'])
def test_where_the_two_ends_are_drawn_depends_on_invert_axis_alone(two_isotopes, figure, spin, units, invert_axis):
    """Read off the screen and not the limits: the line spans the axes, and only invert_axis says which way."""
    # The gtensor axis also reads the free electron g-factor, whose size says nothing about the direction
    spin_system = {**two_isotopes, 'tols': {'freeg': 2.0023}}
    plot_1d(spin_system, _spectrum(64), _axis_parameters(spin, units, invert_axis))
    axes = plt.gca()
    (line,) = axes.get_lines()
    ends = line.get_xdata()[[0, -1]]

    # Draw the figure, which fits the limits the axes were left to compute, as saving it does
    figure.canvas.draw()

    # The place of each end on the screen, as a fraction of the width of the axes
    to_fraction = axes.transAxes.inverted().transform
    place_of_smaller = to_fraction(axes.transData.transform((min(ends), 0.0)))[0]
    place_of_larger = to_fraction(axes.transData.transform((max(ends), 0.0)))[0]

    expected = (1.0, 0.0) if invert_axis else (0.0, 1.0)
    assert (place_of_smaller, place_of_larger) == pytest.approx(expected, abs=1e-6)


# matplotlib's own default width of a line, in points, which the spectrum's lines must not take
MATPLOTLIB_LINE_WIDTH = 1.5

# The width MATLAB R2025b gives a line that plot() draws with no LineWidth named, in points
LINE_WIDTH = 0.5


@pytest.mark.parametrize(
    'spectrum, line_spec, n_lines',
    [
        (_spectrum(ZEROFILL), (), 1),
        (np.outer(_spectrum(ZEROFILL), [1.0, -0.5, 0.25]), (), 3),
        (_spectrum(ZEROFILL) * (1.0 - 2.0j), ('k--',), 2),
    ],
    ids=['vector', 'matrix', 'complex-with-line-spec'],
)
def test_each_line_of_a_spectrum_is_half_a_point_wide(spin_system, parameters, figure, spectrum, line_spec, n_lines):
    """With no width from the caller, every line plot_1d draws is 0.5 pt wide, not matplotlib's 1.5 pt."""
    with matplotlib.rc_context({'lines.linewidth': MATPLOTLIB_LINE_WIDTH}):
        plot_1d(spin_system, spectrum, parameters, *line_spec)

    widths = [line.get_linewidth() for line in figure.axes[0].get_lines()]
    assert widths == [LINE_WIDTH] * n_lines


@pytest.mark.parametrize('width_keyword', ['linewidth', 'lw'])
def test_a_width_the_caller_gives_reaches_every_line(spin_system, parameters, figure, width_keyword):
    """A width in the keywords, by its name or by its alias, reaches both lines of a complex spectrum as given."""
    with matplotlib.rc_context({'lines.linewidth': MATPLOTLIB_LINE_WIDTH}):
        plot_1d(spin_system, _spectrum(ZEROFILL) * (1.0 + 1.0j), parameters, **{width_keyword: 2.5})

    widths = [line.get_linewidth() for line in figure.axes[0].get_lines()]
    assert widths == [2.5, 2.5]


def _label_sizes(axes):
    """The x label's text and size, and the sizes of the x and the y tick labels, as the axes hold them."""
    return (
        axes.get_xlabel(),
        axes.xaxis.label.get_fontsize(),
        sorted({label.get_fontsize() for label in axes.get_xticklabels()}),
        sorted({label.get_fontsize() for label in axes.get_yticklabels()}),
    )


@pytest.mark.parametrize('spectrum', [_spectrum(ZEROFILL), _spectrum(ZEROFILL) * (1.0 - 2.0j)], ids=['real', 'complex'])
def test_the_axis_is_labelled_as_kxlabel_labels_it(spin_system, parameters, figure, spectrum):
    """plot_1d.m calls kxlabel(ax_label): the text is axis_1d's label, and it and the tick labels are kxlabel's size."""
    plot_1d(spin_system, spectrum, parameters)
    drawn = figure.axes[0]
    _, axis_label = axis_1d(spin_system, parameters)

    # Axes labelled by kxlabel itself with the same text, in a figure of their own
    reference_figure = plt.figure()
    try:
        reference = reference_figure.add_subplot()
        kxlabel(axis_label, ax=reference)
        assert drawn.get_xlabel() == axis_label
        assert _label_sizes(drawn) == _label_sizes(reference)
    finally:
        plt.close(reference_figure)


# The colour kgrid.m gives the grid lines, [0.85 0.85 0.85]
KGRID_COLOUR = (0.85, 0.85, 0.85)


def _grid(axes):
    """The colours of the visible grid lines of both axes, whether they are under the data, and whether the box is."""
    gridlines = [line for line in axes.xaxis.get_gridlines() + axes.yaxis.get_gridlines() if line.get_visible()]
    return (
        {to_rgb(line.get_color()) for line in gridlines},
        axes.get_axisbelow(),
        all(spine.get_visible() for spine in axes.spines.values()),
    )


@pytest.mark.parametrize('spectrum', [_spectrum(ZEROFILL), _spectrum(ZEROFILL) * (1.0 - 2.0j)], ids=['real', 'complex'])
def test_the_grid_is_the_one_kgrid_draws(spin_system, parameters, figure, spectrum):
    """plot_1d.m draws box on; kgrid;: the box, and kgrid's light grey grid lines under the data."""
    plot_1d(spin_system, spectrum, parameters)

    assert _grid(figure.axes[0]) == ({KGRID_COLOUR}, True, True)
