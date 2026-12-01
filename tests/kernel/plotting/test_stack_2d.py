"""Element-count tests for src/spintropy/kernel/plotting/stack_2d.py.

stack_2d.m doubles a one-element offset or sweep when isscalar(parameters.offset) or isscalar(parameters.sweep) is
true, which it is for any 1 x 1, and its grumble counts with numel. stack_2d counts the elements the same way, so a
0-d array and a 1 x 1 array are each one element.

Ground truth from MATLAB R2025b, with no figure drawn:
ft_axis(10,1000,4) is -490, -240, 10, 260. stack_2d.m itself draws, so it was not run. Each form of the one element
is compared with the plain number, whose axis is that one.

The stack lines are 0.5 pt wide, the width MATLAB R2025b gives a patch edge when none is named, along either stacking
dimension, the two halves of a complex spectrum's stack included. The width test draws under matplotlib's own default
width of 1.5 pt, which the lines must not take.

stack_2d.m labels its axes with kxlabel and kylabel, and so does stack_2d: the label test compares the 3-D axes it
draws with 3-D axes that kxlabel and kylabel labelled with the same text, the labels and every tick label alike.

Coverage: SCOPE31-PARTIAL -- this pins the count of the offset and the sweep, and the axis they give, the frequency
axes' limits tight to the stack (xlim tight; ylim tight) along either stacking dimension, the width of the stack lines
and the labels of the axes. The units, the opacity and the camera are not covered here.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes._base import _AxesBase

from spintropy import kxlabel, kylabel, stack_2d


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


# The same one element as a number, a numpy number, a list of one, a one-element array, a 0-d array and a 1 x 1 array
ONE_ELEMENT_FORMS = [
    lambda x: x,
    np.float64,
    lambda x: [x],
    lambda x: np.array([x]),
    np.array,
    lambda x: np.array([[x]]),
]
ONE_ELEMENT_IDS = ['float', 'numpy-float', 'list-of-one', 'one-element-array', '0-d-array', '1x1-array']


def _lines(sweep, offset) -> list:
    """Stack a 4 x 3 spectrum along dimension 1, and return the x, y and z data of each line."""
    spin_system = {'sys': {'output': 'hush'}}
    parameters = {'spins': ['1H'], 'sweep': sweep, 'offset': offset, 'axis_units': 'Hz'}
    plt.figure()
    stack_2d(spin_system, np.outer(np.arange(1.0, 5.0), np.arange(1.0, 4.0)), parameters, 1)
    return [line.get_data_3d() for line in plt.gca().lines]


@pytest.mark.parametrize('form', ONE_ELEMENT_FORMS, ids=ONE_ELEMENT_IDS)
def test_one_element_of_either_field_draws_what_the_number_draws(form):
    """isscalar is true for any 1 x 1, so stack_2d.m doubles each form the same way."""
    expected = _lines(1000.0, 10.0)
    for sweep, offset in [(form(1000.0), form(10.0)), (form(1000.0), 10.0), (1000.0, form(10.0))]:
        for line, expected_line in zip(_lines(sweep, offset), expected, strict=True):
            np.testing.assert_array_equal(line, expected_line)


def test_the_axis_of_a_doubled_one_element_is_the_axis_of_ft_axis_m():
    """Line n stands at element n of ft_axis(10,1000,4), as MATLAB gives it; each line ends in a NaN."""
    lines = _lines(np.array(1000.0), np.array(10.0))

    assert len(lines) == 4
    positions = [line[0][0] for line in lines]
    np.testing.assert_array_equal(positions, [-490.0, -240.0, 10.0, 260.0])
    for line in lines:
        assert np.isnan(line[0][-1]) and np.isnan(line[1][-1]) and np.isnan(line[2][-1])


def test_two_elements_are_used_in_their_own_order():
    """A two-element sweep and offset are not doubled: the first goes to F1 and the second to F2."""
    lines = _lines([300.0, 1000.0], [0.0, 10.0])

    np.testing.assert_array_equal([line[0][0] for line in lines], [-490.0, -240.0, 10.0, 260.0])

    # ft_axis.m for an odd count: linspace(-150,150,4), the first point dropped, shifted down by half a step
    np.testing.assert_array_equal(lines[0][1][:3], [-100.0, 0.0, 100.0])


@pytest.mark.parametrize('count', [0, 3, 4])
@pytest.mark.parametrize('field', ['sweep', 'offset'])
def test_any_other_count_is_refused(field, count):
    """numel must be one or two; np.ones((2, 2)) counts four, as MATLAB's numel does, where len() would count two."""
    parameters = {'spins': ['1H'], 'sweep': 1000.0, 'offset': 10.0, 'axis_units': 'Hz'}
    parameters[field] = np.ones((2, 2)) if count == 4 else np.ones(count)
    plt.figure()

    with pytest.raises(ValueError, match=f'{field}.* should have one or two elements'):
        stack_2d({'sys': {'output': 'hush'}}, np.ones((4, 3)), parameters, 1)


def test_the_callers_parameters_come_back_as_they_went_in():
    """stack_2d.m fills its defaults and expands a homonuclear entry on its own copy of the structure."""
    parameters = {'spins': ['1H'], 'sweep': 5000.0}
    plt.figure()
    spin_system = {'sys': {'output': 'hush'}, 'inter': {'magnet': 14.1}}
    stack_2d(spin_system, np.outer(np.arange(1.0, 5.0), np.arange(1.0, 4.0)), parameters, 1)
    assert parameters == {'spins': ['1H'], 'sweep': 5000.0}


def test_a_homonuclear_entry_and_a_number_come_back_as_they_were():
    """stack_2d.m doubles spins, sweep and offset on its own copy of the structure."""
    parameters = {'spins': ['1H'], 'sweep': 5000.0, 'offset': 1000.0}
    plt.figure()
    spin_system = {'sys': {'output': 'hush'}, 'inter': {'magnet': 14.1}}
    stack_2d(spin_system, np.outer(np.arange(1.0, 5.0), np.arange(1.0, 4.0)), parameters, 1)
    assert parameters == {'spins': ['1H'], 'sweep': 5000.0, 'offset': 1000.0}


def _complex_spectrum() -> np.ndarray:
    """A 6 x 6 spectrum whose imaginary part is a hundredth of its real part."""
    real = np.outer(np.arange(1.0, 7.0), np.arange(1.0, 7.0))
    return real + 0.01j * real


def test_a_complex_spectrum_keeps_both_stacks_in_one_axes():
    """The real and imaginary stacks share the current axes, so they share one z scale."""
    parameters = {'spins': ['1H'], 'sweep': 1000.0, 'offset': 0.0, 'axis_units': 'Hz'}
    plt.figure()
    stack_2d({'sys': {'output': 'hush'}}, _complex_spectrum(), parameters, 1)
    figure = plt.gcf()
    assert len(figure.axes) == 1
    assert len(figure.axes[0].lines) == 12


def test_a_real_spectrum_is_drawn_into_the_current_three_d_axes():
    """With a 3-D axes already current, the stack goes into it and no new axes is added."""
    parameters = {'spins': ['1H'], 'sweep': 1000.0, 'offset': 0.0, 'axis_units': 'Hz'}
    figure = plt.figure()
    first = figure.add_subplot(1, 2, 1, projection='3d')
    second = figure.add_subplot(1, 2, 2, projection='3d')
    stack_2d({'sys': {'output': 'hush'}}, np.outer(np.arange(1.0, 5.0), np.arange(1.0, 4.0)), parameters, 1)
    assert len(figure.axes) == 2
    assert len(first.lines) == 0
    assert len(second.lines) > 0


def test_the_axes_end_reversed_when_the_stack_is_drawn_twice():
    """Reversal is idempotent in MATLAB, so a second stack into the same axes leaves it reversed."""
    parameters = {'spins': ['1H'], 'sweep': 1000.0, 'offset': 0.0, 'axis_units': 'Hz'}
    plt.figure()
    stack_2d({'sys': {'output': 'hush'}}, _complex_spectrum(), parameters, 1)
    axes = plt.gca()
    assert axes.xaxis.get_inverted()
    assert axes.yaxis.get_inverted()


def test_the_imaginary_stack_is_a_hundred_times_flatter_on_the_one_z_scale():
    """The imaginary part is a hundredth of the real part, so in one frame its lines are a hundredth as tall."""
    parameters = {'spins': ['1H'], 'sweep': 1000.0, 'offset': 0.0, 'axis_units': 'Hz'}
    plt.figure()
    stack_2d({'sys': {'output': 'hush'}}, _complex_spectrum(), parameters, 1)
    lines = plt.gca().lines
    heights = [np.ptp(line.get_data_3d()[2]) for line in lines]
    np.testing.assert_allclose(heights[6:], 0.01 * np.array(heights[:6]))


def test_a_two_d_panel_of_a_subplot_layout_is_where_the_stack_goes():
    """MATLAB's patch draws into gca, so subplot(1,2,2) holds the stack and no axes is laid over the whole figure."""
    parameters = {'spins': ['1H'], 'sweep': 1000.0, 'offset': 0.0, 'axis_units': 'Hz'}
    figure = plt.figure()
    left = plt.subplot(1, 2, 1)
    right = plt.subplot(1, 2, 2)
    panel = right.get_subplotspec()
    stack_2d({'sys': {'output': 'hush'}}, np.outer(np.arange(1.0, 5.0), np.arange(1.0, 4.0)), parameters, 1)
    drawn = figure.axes[-1]
    assert drawn.name == '3d'
    assert len(drawn.lines) > 0
    assert drawn.get_subplotspec() == panel
    assert figure.axes == [left, drawn]


def test_a_panel_that_was_drawn_on_gives_way_and_its_neighbour_keeps_its_drawing():
    """A 2-D axes cannot become 3-D, so the current panel is replaced; both halves of a complex stack land in it."""
    parameters = {'spins': ['1H'], 'sweep': 1000.0, 'offset': 0.0, 'axis_units': 'Hz'}
    figure = plt.figure()
    left = plt.subplot(1, 2, 1)
    left.plot([1.0, 2.0])
    right = plt.subplot(1, 2, 2)
    right.plot([3.0, 4.0])
    panel = right.get_subplotspec()
    stack_2d({'sys': {'output': 'hush'}}, _complex_spectrum(), parameters, 1)
    drawn = figure.axes[-1]
    assert figure.axes == [left, drawn]
    assert len(left.lines) == 1
    assert drawn.get_subplotspec() == panel
    assert len(drawn.lines) == 2 * _complex_spectrum().shape[1]


@pytest.mark.parametrize('stack_dim', [1, 2])
def test_the_frequency_axes_are_tight_to_the_stack(stack_dim):
    """xlim tight; ylim tight: no 5 % margin past the outermost lines on either frequency axis.

    What is left is the 1/48 view margin matplotlib's 3-D axes add to every automatic limit, from release 3.9. A 3-D
    axes refits its limits when it is drawn, not when they are read, so the figure is drawn first, as saving it does.
    """
    parameters = {'spins': ['1H'], 'sweep': [300.0, 1000.0], 'offset': [0.0, 10.0], 'axis_units': 'Hz'}
    figure = plt.figure()
    stack_2d({'sys': {'output': 'hush'}}, np.outer(np.arange(1.0, 5.0), np.arange(1.0, 4.0)), parameters, stack_dim)
    figure.canvas.draw()
    axes = plt.gca()
    for limits, values in [
        (axes.get_xlim(), np.concatenate([line.get_data_3d()[0] for line in axes.lines])),
        (axes.get_ylim(), np.concatenate([line.get_data_3d()[1] for line in axes.lines])),
    ]:
        low, high = np.nanmin(values), np.nanmax(values)
        view_margin = (high - low) / 48
        assert low - view_margin - 1e-9 <= min(limits) <= low
        assert high <= max(limits) <= high + view_margin + 1e-9


def test_the_reversal_does_not_need_a_setter_that_matplotlib_gained_in_3_11(monkeypatch):
    """The package declares matplotlib>=3.7, and Axis.set_inverted is what every release of that range offers."""
    monkeypatch.delattr(_AxesBase, 'set_xinverted', raising=False)
    monkeypatch.delattr(_AxesBase, 'set_yinverted', raising=False)
    parameters = {'spins': ['1H'], 'sweep': 1000.0, 'offset': 0.0, 'axis_units': 'Hz'}
    plt.figure()
    stack_2d({'sys': {'output': 'hush'}}, _complex_spectrum(), parameters, 1)
    axes = plt.gca()
    assert axes.xaxis.get_inverted()
    assert axes.yaxis.get_inverted()


@pytest.mark.parametrize('stack_dim', [1, 2])
def test_every_stack_line_is_half_a_point_wide(stack_dim):
    """Each line of the real and the imaginary stack is drawn 0.5 pt wide, not at matplotlib's default 1.5 pt."""
    parameters = {'spins': ['1H'], 'sweep': 1000.0, 'offset': 0.0, 'axis_units': 'Hz'}
    plt.figure()
    with matplotlib.rc_context({'lines.linewidth': 1.5}):
        stack_2d({'sys': {'output': 'hush'}}, _complex_spectrum(), parameters, stack_dim)

    widths = [line.get_linewidth() for line in plt.gca().lines]
    assert widths == [0.5] * 12


def _label_sizes(axes):
    """Both labels' text and size, and the sizes of the x and the y tick labels, as the axes hold them."""
    return (
        (axes.get_xlabel(), axes.xaxis.label.get_fontsize()),
        (axes.get_ylabel(), axes.yaxis.label.get_fontsize()),
        sorted({label.get_fontsize() for label in axes.get_xticklabels()}),
        sorted({label.get_fontsize() for label in axes.get_yticklabels()}),
    )


def test_the_axes_are_labelled_as_kxlabel_and_kylabel_label_them():
    """kxlabel(axis_f2_label); kylabel(axis_f1_label): the .m's text, and kxlabel's and kylabel's sizes."""
    parameters = {'spins': ['1H', '13C'], 'sweep': [1000.0, 800.0], 'offset': [0.0, 0.0], 'axis_units': 'Hz'}
    plt.figure()
    stack_2d({'sys': {'output': 'hush'}}, _complex_spectrum(), parameters, 1)
    drawn = plt.gca()

    # A 3-D axes labelled by kxlabel and kylabel themselves, in a figure of its own
    reference = plt.figure().add_subplot(projection='3d')
    kxlabel(drawn.get_xlabel(), ax=reference)
    kylabel(drawn.get_ylabel(), ax=reference)

    assert (drawn.get_xlabel(), drawn.get_ylabel()) == ('F2: 13C linear frequency / Hz', 'F1: 1H linear frequency / Hz')
    assert _label_sizes(drawn) == _label_sizes(reference)
