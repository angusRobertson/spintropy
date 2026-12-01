"""Tests for ctrl_trajan: which panels it draws, where, and what each holds.

Target: src/spintropy/kernel/optimcon/ctrl_trajan.py

`ctrl_trajan.m` computes the maximum nutation angle of the pulse and writes it on
the controls panel as 'alpha_max = <3 significant digits> deg.'. For the
rectangle integrator the angle is 180 * average power * max|pulse_dt .* waveform| / pi,
and for the trapezium integrator the waveform is replaced by the medians of
neighbouring points.

The .m draws its panels in a fixed order (spectrograms, controls, phases, moduli,
instantaneous frequencies, the five trajectory analyses, the fidelity histogram)
into a subplot grid of one row for up to three panels and two rows above that,
in a figure scaled by [0.90*columns 0.70*rows]. The later tests read the drawn
state of each panel: the cell it sits in, its limits, its artists and its text.

Each panel's title, axis labels, legend, grid and tick labels go through the
house-style helpers (ktitle, kxlabel, kylabel, klegend, kgrid, kxtickfix,
kytickfix) at the places and in the order the .m calls them, which two tests
record call by call.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import ctrl_trajan
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES


def _spin_system(integrator: str, pulse_dt, pwr_levels=1) -> dict:
    """A control block that asks for the xy_controls panel only."""
    return {
        'control': {
            'plotting': ['xy_controls'],
            'pulse_dt': np.asarray(pulse_dt, dtype=float),
            'pwr_levels': pwr_levels,
            'integrator': integrator,
            'l_bound': -10,
            'u_bound': 10,
            'freeze': np.array([], dtype=bool),
        }
    }


def _panel_texts() -> list[str]:
    """The text objects drawn on the first panel of the figure ctrl_trajan draws on."""
    return [text.get_text() for text in plt.figure(1).axes[0].texts]


@pytest.mark.parametrize(
    ('integrator', 'waveform', 'expected'),
    [
        # 180 * 0.09 / pi = 5.1566 degrees: the largest of pulse_dt .* waveform is 0.09
        ('rectangle', [[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], '5.16'),
        # Medians [[1.5, 2.5], [-0.5, 0.5]] times [0.01, 0.02] have the largest entry 0.05
        ('trapezium', [[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], '2.86'),
    ],
)
def test_the_maximum_nutation_angle_is_written_on_the_controls_panel(integrator, waveform, expected):
    """The annotation the .m draws is there, to three significant digits."""
    plt.close('all')
    spin_system = _spin_system(integrator, [0.01, 0.02] if integrator == 'trapezium' else [0.01, 0.02, 0.03])
    ctrl_trajan(spin_system, np.array(waveform), [{}], np.array([0.5]))
    texts = _panel_texts()
    assert len(texts) == 1
    assert texts[0].endswith(f' = {expected} deg.')
    plt.close('all')


def test_the_angle_scales_with_the_average_power_level():
    """The .m multiplies by the mean of control.pwr_levels before printing."""
    plt.close('all')
    spin_system = _spin_system('rectangle', [0.01, 0.02, 0.03], pwr_levels=[2.0, 4.0])
    ctrl_trajan(spin_system, np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]), [{}], np.array([0.5]))
    assert _panel_texts()[0].endswith(' = 15.5 deg.')
    plt.close('all')


def _all_panels_system(integrator: str) -> dict:
    """A control block asking for every panel ctrl_trajan draws, over eight equal slices."""
    spin_system = _spin_system(integrator, np.full(8, 0.01))
    spin_system['control']['plotting'] = ['xy_controls', 'frq_controls', 'robustness']
    return spin_system


def _all_panels_waveform(integrator: str) -> np.ndarray:
    """Four channels over eight slices, smooth enough for the instantaneous frequency fit."""
    slices = np.arange(9 if integrator == 'trapezium' else 8, dtype=float)
    return np.array([np.cos(slices / 3), np.sin(slices / 3), np.cos(slices / 2), np.sin(slices / 2)])


@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
def test_the_controls_take_the_predictable_hue_ladder(integrator):
    """The .m sets each line to hsv2rgb([n/numel(p) 0.75 0.75]), n counting from one."""
    from matplotlib.colors import hsv_to_rgb, to_rgb

    plt.close('all')
    spin_system = _spin_system(integrator, [0.01, 0.02, 0.03] if integrator == 'rectangle' else [0.01, 0.02])
    ctrl_trajan(spin_system, np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0], [0.5, 0.5, 0.5]]), [{}], np.array([0.5]))
    lines = plt.figure(1).axes[0].get_lines()
    colours = [to_rgb(line.get_color()) for line in lines if line.get_label() in {'1', '2', '3'}]
    assert len(colours) == 3
    for n, colour in enumerate(colours, start=1):
        assert colour == pytest.approx(hsv_to_rgb([n / 3, 0.75, 0.75]))
    plt.close('all')


def _recorded_tickfixes(monkeypatch) -> list[tuple[str, object]]:
    """Replace both tick fixers with recorders that note the axes they were pointed at."""
    import importlib

    module = importlib.import_module('spintropy.kernel.optimcon.ctrl_trajan')
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(module, 'kxtickfix', lambda: calls.append(('x', plt.gca())))
    monkeypatch.setattr(module, 'kytickfix', lambda ax=None: calls.append(('y', plt.gca() if ax is None else ax)))
    return calls


@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
def test_each_drawn_panel_gets_the_tick_fixes_the_m_applies(monkeypatch, integrator):
    """xy_controls takes both fixes, frq_controls and robustness the vertical one only."""
    calls = _recorded_tickfixes(monkeypatch)
    plt.close('all')
    ctrl_trajan(_all_panels_system(integrator), _all_panels_waveform(integrator), [{}], np.linspace(0.1, 0.9, 20))
    axes = plt.figure(1).axes
    assert [(kind, axes.index(ax)) for kind, ax in calls] == [('x', 0), ('y', 0), ('y', 1), ('y', 2)]
    plt.close('all')


@pytest.mark.parametrize(
    ('n_controls', 'expected'),
    [
        # Worked by hand from the definition of HSV: the largest channel is the value
        # 0.75, the smallest is 0.75 * (1 - 0.75) = 0.1875, and a hue halfway between
        # two primaries and a secondary gives 0.75 * (1 - 0.75 / 2) = 0.46875
        (1, [(0.75, 0.1875, 0.1875)]),
        (2, [(0.1875, 0.75, 0.75), (0.75, 0.1875, 0.1875)]),
        (3, [(0.1875, 0.75, 0.1875), (0.1875, 0.1875, 0.75), (0.75, 0.1875, 0.1875)]),
        (4, [(0.46875, 0.75, 0.1875), (0.1875, 0.75, 0.75), (0.46875, 0.1875, 0.75), (0.75, 0.1875, 0.1875)]),
    ],
)
def test_the_control_colours_are_the_values_worked_from_the_hue_ladder(n_controls, expected):
    """hsv2rgb([n/numel(p) 0.75 0.75]) counts n from one, so the last control is always the red."""
    from matplotlib.colors import to_rgb

    plt.close('all')
    waveform = np.arange(1.0, 3 * n_controls + 1).reshape(n_controls, 3)
    ctrl_trajan(_spin_system('rectangle', [0.01, 0.02, 0.03]), waveform, [{}], np.array([0.5]))
    lines = plt.figure(1).axes[0].get_lines()
    colours = [to_rgb(line.get_color()) for line in lines if line.get_label().isdigit()]
    assert colours == pytest.approx(expected, abs=1e-12)
    plt.close('all')


@pytest.mark.parametrize('integrator', ['rectangle', 'trapezium'])
def test_the_real_tick_fixes_put_engineering_exponents_on_each_panel(integrator):
    """A 1.6 ms pulse of 5 kHz amplitude, 2 kHz off resonance, with a fidelity histogram near 1000 per unit.

    The axes hold thousandths of a second, thousands of hertz and thousands of
    probability density, all of which matplotlib alone labels with no exponent.
    The tick fixes write each exponent as MATLAB writes it, a times sign and a
    raised power of ten; the empty additive part matplotlib appends is dropped
    before the comparison.
    """
    plt.close('all')
    times = 1e-4 * np.arange(17 if integrator == 'trapezium' else 16)
    waveform = 2 * np.pi * 5000 * np.array([np.cos(2 * np.pi * 2000 * times), np.sin(2 * np.pi * 2000 * times)])
    spin_system = _spin_system(integrator, np.full(16, 1e-4))
    spin_system['control']['plotting'] = ['xy_controls', 'frq_controls', 'robustness']
    ctrl_trajan(spin_system, waveform, [{}], np.linspace(0.999, 1.0, 20))
    figure = plt.figure(1)
    figure.canvas.draw()
    panels = figure.axes
    assert len(panels) == 3
    times_ten_to_minus_three = r'$\times\mathdefault{10^{' + '\N{MINUS SIGN}' + '3}}$'
    times_ten_to_three = r'$\times\mathdefault{10^{3}}$'
    offsets_x = [panel.xaxis.get_offset_text().get_text().replace(r'\mathdefault{}', '') for panel in panels]
    offsets_y = [panel.yaxis.get_offset_text().get_text().replace(r'\mathdefault{}', '') for panel in panels]
    assert offsets_x[0] == times_ten_to_minus_three
    assert offsets_y == [times_ten_to_three] * 3
    plt.close('all')


def test_the_angle_sits_where_the_m_puts_it():
    """5% along and 7.5% up the axes, as ctrl_trajan.m computes from the axis limits."""
    plt.close('all')
    spin_system = _spin_system('rectangle', [0.01, 0.02, 0.03])
    ctrl_trajan(spin_system, np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]), [{}], np.array([0.5]))
    axes = plt.figure(1).axes[0]
    annotation = axes.texts[0]
    assert annotation.get_transform() == axes.transAxes
    assert annotation.get_position() == (0.05, 0.075)
    plt.close('all')


def _panel_cells(figure) -> list[tuple[str, tuple[int, int], int]]:
    """Each panel's title, the grid it was placed on, and its cell, counted from zero along the rows."""
    cells = []
    for axes in figure.axes:
        n_rows, n_cols, start, _ = axes.get_subplotspec().get_geometry()
        cells.append((axes.get_title(), (n_rows, n_cols), start))
    return cells


def _two_channel_system(plotting: list[str], n_slices: int = 8) -> dict:
    """One channel pair over equal 1 ms slices, rectangle integrator, bounds of +/-10."""
    spin_system = _spin_system('rectangle', np.full(n_slices, 1e-3))
    spin_system['control']['plotting'] = plotting
    spin_system['control']['penalties'] = ['SNS']
    return spin_system


def _two_channel_waveform(n_slices: int = 8) -> np.ndarray:
    """A smooth channel pair over the given number of slices."""
    slices = np.arange(n_slices, dtype=float)
    return np.array([np.cos(slices / 3), np.sin(slices / 3)])


def test_the_panels_land_in_the_cells_the_m_puts_them():
    """Spectrogram, controls, moduli and ensemble fill a 2 x 2 grid in the .m's order, whatever the key order."""
    plt.close('all')
    spin_system = _two_channel_system(['xy_controls', 'amp_controls', 'robustness', 'spectrogram'])
    ctrl_trajan(spin_system, _two_channel_waveform(), [{}], np.linspace(0.9, 1.0, 9))
    assert _panel_cells(plt.figure(1)) == [
        ('channels 1,2', (2, 2), 0),
        ('controls', (2, 2), 1),
        ('control moduli', (2, 2), 2),
        ('ensemble', (2, 2), 3),
    ]
    plt.close('all')


def test_a_new_figure_is_sized_to_the_panel_grid_and_an_open_one_is_reused():
    """A new figure 1 is scaled by [0.90*columns 0.70*rows]; an open figure 1 is cleared and keeps its size."""
    plt.close('all')
    default_width, default_height = _MATLAB_FIGURE_INCHES
    ctrl_trajan(
        _two_channel_system(['xy_controls', 'phi_controls', 'amp_controls', 'robustness']),
        _two_channel_waveform(),
        [{}],
        np.array([0.5]),
    )
    first_figure = plt.figure(1)
    assert tuple(first_figure.get_size_inches()) == pytest.approx((0.90 * 2 * default_width, 0.70 * 2 * default_height))
    ctrl_trajan(_two_channel_system(['xy_controls']), _two_channel_waveform(), [{}], np.array([0.5]))
    assert plt.figure(1) is first_figure
    assert len(first_figure.axes) == 1
    assert tuple(first_figure.get_size_inches()) == pytest.approx((0.90 * 2 * default_width, 0.70 * 2 * default_height))
    plt.close('all')
    ctrl_trajan(_two_channel_system(['xy_controls']), _two_channel_waveform(), [{}], np.array([0.5]))
    assert tuple(plt.figure(1).get_size_inches()) == pytest.approx((0.90 * default_width, 0.70 * default_height))
    plt.close('all')


def test_the_spectrogram_puts_a_tone_at_its_frequency():
    """A 125 Hz tone on 32 slices of 1 ms is brightest at +125 Hz in the middle of the pulse.

    The .m's settings give a window of min(32, ceil(sqrt(64))) = 8 slices, a step of 2
    and 2*8 = 16 frequency bins of 1000/16 = 62.5 Hz. MATLAB's 'centered' range runs
    over (-fs/2, fs/2], so the pixel centres run from -437.5 Hz to +500 Hz and the
    image edges sit half a bin further out. x - 1i*y of x = cos(wt), y = -sin(wt)
    is exp(+iwt), a positive frequency.
    """
    plt.close('all')
    times = 1e-3 * np.arange(32)
    waveform = np.array([np.cos(2 * np.pi * 125 * times), -np.sin(2 * np.pi * 125 * times)])
    ctrl_trajan(_two_channel_system(['spectrogram'], n_slices=32), waveform, [{}], np.array([0.5]))
    panel = plt.figure(1).axes[0]
    assert panel.get_title() == 'channels 1,2'
    assert panel.get_xlabel() == 'time, seconds'
    assert panel.get_ylabel() == 'frequency offset, Hz'
    assert panel.get_xlim() == pytest.approx((0.0, 0.032))
    assert panel.get_ylim() == pytest.approx((-468.75, 531.25))
    image = panel.images[0]
    rgb = np.asarray(image.get_array())
    left, right, bottom, top = image.get_extent()
    assert (bottom, top) == pytest.approx((-468.75, 531.25))
    assert np.max(rgb[:, :, 0]) == pytest.approx(1.0)
    assert np.all(rgb[:, :, 1:] == 0)
    column = int((0.016 - left) / ((right - left) / rgb.shape[1]))
    row = int((125.0 - bottom) / 62.5)
    assert int(np.argmax(rgb[:, column, 0])) == row
    plt.close('all')


def test_the_spectrogram_takes_the_symmetric_window_and_the_half_window_segment_times():
    """A lone sample draws the symmetric Hamming window, and each column sits half a window into its segment.

    On 50 slices of 1 ms the .m's settings give a window of 10, a step of 3 and 20 frequency
    bins, and the mirror-padded 150 samples make 47 segments. MATLAB's spectrogram, called
    with an integer window, uses the symmetric hamming(10) and times each segment at its
    first sample plus half a window: the pixel centres run from 5 ms to 143 ms, less the
    50 ms of the leading replica, so from -45 ms to +93 ms. A single nonzero sample at slice
    25, sample 75 of the padded waveform, falls in the segments that start at samples 66, 69,
    72 and 75, at window offsets 9, 6, 3 and 0. Its transform has the same modulus at every
    frequency, so those four columns are flat and in the ratios of hamming(10) at those offsets.
    The periodic window would put them in the ratios 0.18, 1, 0.75 and 0.09.
    """
    plt.close('all')

    # A lone sample at slice 25 of 50 equal 1 ms slices
    waveform = np.zeros((2, 50))
    waveform[0, 25] = 1.0
    ctrl_trajan(_two_channel_system(['spectrogram'], n_slices=50), waveform, [{}], np.array([0.5]))
    image = plt.figure(1).axes[0].images[0]
    red = np.asarray(image.get_array())[:, :, 0]

    # Pixel centres half a window into each segment, less the leading replica; the edges sit half a step out
    left, right, _, _ = image.get_extent()
    assert red.shape == (20, 47)
    assert (left + 0.0015, right - 0.0015) == pytest.approx((-0.045, 0.093))

    # The four columns that hold the sample are flat in frequency and in the symmetric window's ratios
    symmetric_hamming = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(10) / 9)
    lit_columns = red[:, 22:26]
    assert np.ptp(lit_columns, axis=0) == pytest.approx(np.zeros(4), abs=1e-12)
    expected_ratios = symmetric_hamming[[9, 6, 3, 0]] / symmetric_hamming[6]
    assert lit_columns[0, :] / lit_columns[0, 1] == pytest.approx(expected_ratios, rel=1e-12)

    # The segments between the replicas hold nothing
    assert np.all(red[:, 9:22] == 0) and np.all(red[:, 26:39] == 0)
    plt.close('all')


def test_a_spectrogram_over_a_truncated_grid_says_so_and_too_short_a_grid_is_refused():
    """Six equal slices then a longer one: the time label warns; four equal slices are refused."""
    plt.close('all')
    spin_system = _two_channel_system(['spectrogram'], n_slices=7)
    spin_system['control']['pulse_dt'] = np.array([1e-3] * 6 + [2e-3])
    ctrl_trajan(spin_system, _two_channel_waveform(7), [{}], np.array([0.5]))
    panel = plt.figure(1).axes[0]
    assert panel.get_xlabel() == 'time, s (truncated)'
    assert panel.get_xlim() == pytest.approx((0.0, 0.006))
    plt.close('all')
    spin_system['control']['pulse_dt'] = np.array([1e-3] * 4 + [2e-3] * 3)
    with pytest.raises(ValueError, match='spectrograms need at least five equal duration slices.'):
        ctrl_trajan(spin_system, _two_channel_waveform(7), [{}], np.array([0.5]))
    plt.close('all')


def test_the_controls_panel_takes_the_m_limits_and_legend_location():
    """xlim tight over the time axis, ylim from the waveform and the bounds widened by 5 %, legend 'Best'."""
    from matplotlib.legend import Legend

    plt.close('all')
    spin_system = _spin_system('rectangle', [0.01, 0.02, 0.03])
    ctrl_trajan(spin_system, np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]), [{}], np.array([0.5]))
    panel = plt.figure(1).axes[0]
    assert panel.get_xlim() == pytest.approx((0.0, 0.06))
    assert panel.get_ylim() == pytest.approx((-10.5 / (2 * np.pi), 10.5 / (2 * np.pi)))
    assert panel.get_legend()._loc == Legend.codes['best']
    assert [text.get_text() for text in panel.get_legend().get_texts()] == ['1', '2']
    plt.close('all')


def test_the_phase_panel_wraps_into_zero_to_two_pi_with_the_m_ticks():
    """Phases -pi/2, pi/4, pi and 0 are drawn as 3pi/2, pi/4, pi and 0 on [0, 2pi], ticked every pi/2."""
    plt.close('all')
    spin_system = _spin_system('rectangle', [0.01, 0.01, 0.01, 0.01])
    spin_system['control']['plotting'] = ['phi_controls']
    waveform = np.array([[0.0, 1.0, -1.0, 1.0], [-1.0, 1.0, 0.0, 0.0]])
    ctrl_trajan(spin_system, waveform, [{}], np.array([0.5]))
    figure = plt.figure(1)
    figure.canvas.draw()
    panel = figure.axes[0]
    assert panel.get_title() == 'control phases'
    assert panel.get_ylabel() == 'phase, radians'
    assert np.asarray(panel.get_lines()[0].get_ydata()) == pytest.approx([1.5 * np.pi, 0.25 * np.pi, np.pi, 0.0, 0.0])
    assert panel.get_xlim() == pytest.approx((0.0, 0.04))
    assert panel.get_ylim() == pytest.approx((0.0, 2 * np.pi))
    assert np.asarray(panel.get_yticks()) == pytest.approx(np.arange(5) * np.pi / 2)
    assert [label.get_text() for label in panel.get_yticklabels()] == [
        r'$0$',
        r'$0.5\pi$',
        r'$\pi$',
        r'$1.5\pi$',
        r'$2\pi$',
    ]
    assert [text.get_text() for text in panel.get_legend().get_texts()] == ['Ch 1,2']
    plt.close('all')


@pytest.mark.parametrize(
    ('penalties', 'amp_bound'),
    [
        # sqrt(2) times the larger of the two bounds, the modulus a square bound allows
        (['SNS'], np.sqrt(2) * 10),
        # The upper bound itself under the amplitude penalty
        (['SNSA'], 10.0),
    ],
)
def test_the_moduli_panel_draws_the_amplitudes_and_the_bound(penalties, amp_bound):
    """|(3, 4)| = 5 and |(0, 1)| = 1, the bound dashed, ylim from zero to 1.05 times the bound."""
    plt.close('all')
    spin_system = _spin_system('rectangle', [0.01, 0.01])
    spin_system['control']['plotting'] = ['amp_controls']
    spin_system['control']['penalties'] = penalties
    ctrl_trajan(spin_system, np.array([[3.0, 0.0], [4.0, 1.0]]), [{}], np.array([0.5]))
    panel = plt.figure(1).axes[0]
    assert panel.get_title() == 'control moduli'
    modulus_line, bound_line = panel.get_lines()
    assert np.asarray(modulus_line.get_ydata()) == pytest.approx(np.array([5.0, 1.0, 1.0]) / (2 * np.pi))
    assert np.asarray(bound_line.get_ydata()) == pytest.approx([amp_bound / (2 * np.pi)] * 2)
    assert bound_line.get_linestyle() == '--'
    assert panel.get_xlim() == pytest.approx((0.0, 0.02))
    assert panel.get_ylim() == pytest.approx((0.0, 1.05 * amp_bound / (2 * np.pi)))
    assert [text.get_text() for text in panel.get_legend().get_texts()] == ['Ch 1,2']
    plt.close('all')


def test_the_ensemble_panel_is_symmetric_about_zero_and_reports_its_statistics():
    """xlim is +/-1.1 max|f|; mu and the N-1 standard deviation sit at (0.05, 0.875) of the axes."""
    plt.close('all')
    spin_system = _spin_system('rectangle', [0.01, 0.02, 0.03])
    spin_system['control']['plotting'] = ['robustness']
    ctrl_trajan(spin_system, np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]), [{}], np.array([0.9, 0.95, 1.0]))
    panel = plt.figure(1).axes[0]
    assert panel.get_xlim() == pytest.approx((-1.1, 1.1))
    annotation = panel.texts[0]
    assert annotation.get_text() == '$\\mu = 0.95$\n$\\sigma = 0.05$'
    assert annotation.get_transform() == panel.transAxes
    assert annotation.get_position() == (0.05, 0.875)
    assert annotation.get_verticalalignment() == 'center'
    plt.close('all')


def test_each_new_panel_gets_the_tick_fixes_the_m_applies(monkeypatch):
    """The spectrogram takes both fixes, the phase and moduli panels the vertical one only."""
    calls = _recorded_tickfixes(monkeypatch)
    plt.close('all')
    spin_system = _two_channel_system(['spectrogram', 'xy_controls', 'phi_controls', 'amp_controls'])
    ctrl_trajan(spin_system, _two_channel_waveform(), [{}], np.array([0.5]))
    axes = plt.figure(1).axes
    assert [(kind, axes.index(ax)) for kind, ax in calls] == [
        ('x', 0),
        ('y', 0),
        ('x', 1),
        ('y', 1),
        ('y', 2),
        ('y', 3),
    ]
    plt.close('all')


#: The house-style helpers that ctrl_trajan.m calls for its labels, titles, legends, grids and tick labels
HOUSE_STYLE_HELPERS = ('ktitle', 'kxlabel', 'kylabel', 'klegend', 'kgrid', 'kxtickfix', 'kytickfix')


def _recorded_house_style(monkeypatch) -> list[tuple[object, str, object]]:
    """Wrap each house-style helper ctrl_trajan calls, noting the axes, the helper and its text or location.

    Each wrapper then calls the helper itself, so the figure is drawn as it would be.
    """
    import importlib

    from matplotlib.axes import Axes

    module = importlib.import_module('spintropy.kernel.optimcon.ctrl_trajan')
    package = importlib.import_module('spintropy')
    calls: list[tuple[object, str, object]] = []

    def wrapper(name, helper):
        def recorded(*args, **kwargs):
            # The axes the call names, or the current one
            if kwargs.get('ax') is not None:
                axes = kwargs['ax']
            elif args and isinstance(args[0], Axes):
                axes = args[0]
            else:
                axes = plt.gca()

            # A legend is noted by its location, a label or a title by its text
            if name == 'klegend':
                detail = kwargs.get('loc')
            else:
                detail = args[0] if args and isinstance(args[0], str) else None
            calls.append((axes, name, detail))
            return helper(*args, **kwargs)

        return recorded

    for name in HOUSE_STYLE_HELPERS:
        monkeypatch.setattr(module, name, wrapper(name, getattr(package, name)), raising=False)
    return calls


def test_each_panel_labels_itself_with_the_helpers_the_m_calls(monkeypatch):
    """Every title, axis label, legend and grid goes through the helper ctrl_trajan.m calls, in the .m's order.

    The .m names 'Location','Best' in each of its klegend calls, which is loc='best'.
    """
    calls = _recorded_house_style(monkeypatch)
    plt.close('all')
    spin_system = _two_channel_system(
        ['spectrogram', 'xy_controls', 'phi_controls', 'amp_controls', 'frq_controls', 'robustness']
    )
    ctrl_trajan(spin_system, _two_channel_waveform(), [{}], np.linspace(0.9, 1.0, 9))
    axes = plt.figure(1).axes
    assert [(axes.index(ax), name, detail) for ax, name, detail in calls] == [
        # The spectrogram
        (0, 'ktitle', 'channels 1,2'),
        (0, 'kylabel', 'frequency offset, Hz'),
        (0, 'kxtickfix', None),
        (0, 'kytickfix', None),
        (0, 'kxlabel', 'time, seconds'),
        # The controls
        (1, 'klegend', 'best'),
        (1, 'kxlabel', 'time, seconds'),
        (1, 'ktitle', 'controls'),
        (1, 'kylabel', 'ens. average value, Hz'),
        (1, 'kgrid', None),
        (1, 'kxtickfix', None),
        (1, 'kytickfix', None),
        # The control phases
        (2, 'klegend', 'best'),
        (2, 'kxlabel', 'time, seconds'),
        (2, 'ktitle', 'control phases'),
        (2, 'kylabel', 'phase, radians'),
        (2, 'kgrid', None),
        (2, 'kytickfix', None),
        # The control moduli
        (3, 'klegend', 'best'),
        (3, 'kxlabel', 'time, seconds'),
        (3, 'ktitle', 'control moduli'),
        (3, 'kylabel', 'ens. average value, Hz'),
        (3, 'kgrid', None),
        (3, 'kytickfix', None),
        # The instantaneous frequencies
        (4, 'klegend', 'best'),
        (4, 'kxlabel', 'time, seconds'),
        (4, 'ktitle', 'inst. frequencies'),
        (4, 'kylabel', 'frequency, Hz'),
        (4, 'kgrid', None),
        (4, 'kytickfix', None),
        # The ensemble
        (5, 'ktitle', 'ensemble'),
        (5, 'kxlabel', 'fidelity'),
        (5, 'kgrid', None),
        (5, 'kylabel', 'prob. density'),
        (5, 'kytickfix', None),
    ]
    plt.close('all')


@pytest.fixture(scope='module')
def two_spin_system():
    """A hushed proton-carbon pair in the formalism the trajectory analyses require."""
    from spintropy import basis, create

    spin_system = create(
        {'magnet': 14.1, 'isotopes': ['1H', '13C'], 'output': 'hush'},
        {'zeeman': {'scalar': [0.0, 0.0]}, 'coordinates': [[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]]},
    )
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _trajectory_system(two_spin_system, plotting: list[str]) -> dict:
    """The proton-carbon pair with a three-slice rectangle control block attached."""
    import copy

    spin_system = copy.deepcopy(two_spin_system)
    spin_system['control'] = _spin_system('rectangle', [0.01, 0.02, 0.03])['control']
    spin_system['control']['plotting'] = plotting
    return spin_system


def test_the_trajectory_panels_follow_the_controls_with_tight_time_and_padded_values(two_spin_system):
    """Correlation and coherence orders come after the controls, one curve per class and ensemble member."""
    plt.close('all')
    spin_system = _trajectory_system(two_spin_system, ['coherence_order', 'correlation_order', 'xy_controls'])
    rng = np.random.default_rng(20261115)
    n_states = spin_system['bas']['basis'].shape[0]
    traj_data = [{'forward': rng.standard_normal((n_states, 4))} for _ in range(2)]
    ctrl_trajan(spin_system, np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]), traj_data, np.array([0.5, 0.6]))
    figure = plt.figure(1)
    assert _panel_cells(figure) == [
        ('controls', (1, 3), 0),
        ('correlation orders', (1, 3), 1),
        ('coherence orders', (1, 3), 2),
    ]
    correlation_panel = figure.axes[1]
    assert len(correlation_panel.get_lines()) == 2 * 2
    assert correlation_panel.get_xlabel() == 'time, seconds'
    assert correlation_panel.get_xlim() == pytest.approx((0.0, 0.06))
    values = np.concatenate([np.asarray(line.get_ydata()) for line in correlation_panel.get_lines()])
    value_range = np.max(values) - np.min(values)
    assert correlation_panel.get_ylim() == pytest.approx(
        (np.min(values) - 0.07 * value_range, np.max(values) + 0.07 * value_range)
    )
    plt.close('all')


def test_a_trajectory_panel_labels_its_time_axis_with_kxlabel(monkeypatch, two_spin_system):
    """The .m's trajectory panels end with kxlabel(t_axis_label); the rest of each panel is trajan's."""
    calls = _recorded_house_style(monkeypatch)
    plt.close('all')
    spin_system = _trajectory_system(two_spin_system, ['correlation_order'])
    rng = np.random.default_rng(20261116)
    n_states = spin_system['bas']['basis'].shape[0]
    traj_data = [{'forward': rng.standard_normal((n_states, 4))}]
    ctrl_trajan(spin_system, np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]), traj_data, np.array([0.5]))
    axes = plt.figure(1).axes
    assert [(axes.index(ax), name, detail) for ax, name, detail in calls] == [(0, 'kxlabel', 'time, seconds')]
    plt.close('all')


def test_trajectory_panels_are_refused_in_zeeman_formalisms(two_spin_system):
    """The .m refuses all three Zeeman formalisms before it draws a trajectory panel."""
    plt.close('all')
    spin_system = _trajectory_system(two_spin_system, ['level_populations'])
    spin_system['bas']['formalism'] = 'zeeman-liouv'
    with pytest.raises(
        ValueError, match='trajectory analysis is not available in Zeeman formalisms, use sphten-liouv.'
    ):
        ctrl_trajan(spin_system, np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]), [{}], np.array([0.5]))
    plt.close('all')
