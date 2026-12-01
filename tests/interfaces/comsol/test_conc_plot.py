"""Tests for interfaces/comsol/conc_plot.py: the guards of the colour mapping.

Spinach guards the two normalisations of the colour mapping: an amplitude column
whose peak is exactly zero gives zero saturation, and a constant longitudinal
column gives full value. conc_plot tracks Spinach's guards literally.

Every MATLAB colour below was read back from the patches conc_plot.m draws,
under MATLAB R2026a, Spinach at `94507779`, on the same two-cell mesh and the
same observables, except the pixels two tests take from a MATLAB R2025b patch.
matplotlib hands the face colours back depth-sorted, so they are compared as
sorted sets of rows. The tiny-peak, tiny-span and zero-peak tests pin the
guards' predicates as the .m writes them. Both are exact comparisons with
zero: a peak or a z span of order 1e-12 is divided, where a tolerant
comparison would treat it as zero. And the amplitude guard tests the peak, not
the column: [-1, 0] peaks at exactly zero without being all zero, and is
guarded rather than divided by zero.

The axes' data limits are those of the vertices the bars use. Cells of
different vertex counts make ragged faces, which matplotlib pads into one array
whose spare slots it never initialises; the limits must not take those slots
in. The chip mesh of the microfluidics examples has cells of four to eight
vertices, and with the slots taken in, its x limits ran from -21 to 308 mm,
where the mesh lies between 286.9 and 287.4 mm.

Coverage: SCOPE31-PARTIAL -- the two- and three-observable colour mapping and
the data limits. The drawing loops, _grumble and the one-observable branch are
not covered.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import conc_plot
from spintropy.interfaces.comsol.conc_plot import _patch


@pytest.fixture
def spin_system():
    """A triangle and a square, the mesh the MATLAB probe used."""
    vertices = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [3, 0], [3, 1], [2, 1]], dtype=float)
    cells = [np.array([0, 1, 2]), np.array([3, 4, 5, 6])]
    return {
        'mesh': {'zext': [0.0, 1.0], 'vor': {'ncells': 2, 'max_cell_size': 4, 'vertices': vertices, 'cells': cells}}
    }


def _face_colours(spin_system, obs):
    """Draw both bars and return the distinct RGB face colours, sorted."""
    fig = plt.figure()
    try:
        ax = fig.add_subplot(111, projection='3d')
        conc_plot(spin_system, np.array([1.0, 1.0]), np.array(obs, dtype=float), ax=ax)
        fig.canvas.draw()
        rgb = np.vstack([c.get_facecolor()[:, :3] for c in ax.collections])
    finally:
        plt.close(fig)
    return np.unique(rgb, axis=0)


def _sorted(rows):
    return np.unique(np.array(rows, dtype=float), axis=0)


def test_zero_amplitude_and_constant_z_give_white_bars(spin_system):
    """Both guards at once: saturation 0 and value 1 is white."""
    colours = _face_colours(spin_system, [[0.5, 0.0, 0.3], [2.0, 0.0, 0.3]])
    assert np.array_equal(colours, [[1.0, 1.0, 1.0]])


def test_constant_z_gives_full_value(spin_system):
    """A constant longitudinal column maps to value 1 while the amplitude still sets saturation."""
    colours = _face_colours(spin_system, [[0.5, 1.0, 0.7], [2.0, 0.5, 0.7]])
    matlab = _sorted([[0.54507034144862798, 1.0, 0.5], [1.0, 0.47746482927568601, 0.0]])
    assert colours.shape == matlab.shape
    assert colours == pytest.approx(matlab, rel=1e-15, abs=1e-15)


def test_varying_z_is_min_max_normalised(spin_system):
    """A z column that does not start at zero is shifted before it is scaled: black and white."""
    colours = _face_colours(spin_system, [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
    assert np.array_equal(colours, _sorted([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))


def test_zero_amplitude_with_two_observables_is_grey(spin_system):
    """An all-zero amplitude column in the two-observable branch: saturation 0 at value 0.5."""
    colours = _face_colours(spin_system, [[0.5, 0.0], [2.0, 0.0]])
    assert np.array_equal(colours, [[0.5, 0.5, 0.5]])


def test_negative_amplitude_peak_is_divided_not_zeroed(spin_system):
    """Spinach guards only a zero peak: a constant negative column divides to saturation 1, as in MATLAB."""
    colours = _face_colours(spin_system, [[0.5, -1.0], [2.0, -1.0]])
    matlab = _sorted([[0.045070341448627982, 0.5, 0.0], [0.5, 0.238732414637843, 0.0]])
    assert colours.shape == matlab.shape
    assert colours == pytest.approx(matlab, rel=1e-15, abs=1e-15)


def test_negative_amplitude_peak_is_divided_with_three_observables(spin_system):
    """The same zero-only guard in the three-observable branch: saturation 1, value 1 for a constant z."""
    colours = _face_colours(spin_system, [[0.5, -1.0, 0.7], [2.0, -1.0, 0.7]])
    matlab = _sorted([[0.090140682897255964, 1.0, 0.0], [1.0, 0.47746482927568601, 0.0]])
    assert colours.shape == matlab.shape
    assert colours == pytest.approx(matlab, rel=1e-15, abs=1e-15)


TINY_PEAK_CASES = [
    pytest.param(
        [[0.5, 1e-12], [2.0, 5e-13]],
        [[0.27253517072431399, 0.5, 0.25], [0.5, 0.238732414637843, 0.0]],
        id='two_observables',
    ),
    pytest.param(
        [[0.5, 1e-12, 0.7], [2.0, 5e-13, 0.7]],
        [[0.54507034144862798, 1.0, 0.5], [1.0, 0.47746482927568601, 0.0]],
        id='three_observables',
    ),
]


@pytest.mark.parametrize(('obs', 'matlab_rgb'), TINY_PEAK_CASES)
def test_tiny_nonzero_amplitude_peak_is_divided(spin_system, obs, matlab_rgb):
    """The guard is amp_peak == 0, not a tolerance: a 1e-12 peak divides to saturations 1 and 0.5, not to 0."""
    colours = _face_colours(spin_system, obs)
    matlab = _sorted(matlab_rgb)
    assert colours.shape == matlab.shape
    assert colours == pytest.approx(matlab, rel=1e-15, abs=1e-15)


def test_tiny_nonzero_z_span_is_normalised(spin_system):
    """The guard is z_range == 0, not a tolerance: a span of about 1e-12 still maps to values 0 and 1."""
    colours = _face_colours(spin_system, [[0.0, 0.0, 0.7], [0.0, 0.0, 0.7 + 1e-12]])
    assert np.array_equal(colours, _sorted([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))


ZERO_PEAK_CASES = [
    pytest.param([[0.5, -1.0], [2.0, 0.0]], [[0.5, 0.5, 0.5]], id='two_observables'),
    pytest.param([[0.5, -1.0, 0.7], [2.0, 0.0, 0.7]], [[1.0, 1.0, 1.0]], id='three_observables'),
]


@pytest.mark.parametrize(('obs', 'matlab_rgb'), ZERO_PEAK_CASES)
def test_zero_peak_amplitude_column_is_guarded_even_when_not_all_zero(spin_system, obs, matlab_rgb):
    """The guard is amp_peak == 0, not 'column all zero': [-1, 0] peaks at 0, so zero saturation, not a division."""
    colours = _face_colours(spin_system, obs)
    assert np.array_equal(colours, _sorted(matlab_rgb))


SIGNED_CASES = [
    pytest.param(
        [[0.5, 1.0], [2.0, -1.5]],
        [[0.20000000000000001, 0.09549296585513721, 0.0], [0.47295779513082326, 0.20000000000000001, 0.5]],
        id='mixed_sign_two_observables',
    ),
    pytest.param(
        [[0.5, 1.0, 0.0], [2.0, -1.5, 1.0]],
        [[0.0, 0.0, 0.0], [0.94591559026164651, 0.40000000000000002, 1.0]],
        id='mixed_sign_three_observables',
    ),
]


@pytest.mark.parametrize(('obs', 'matlab_rgb'), SIGNED_CASES)
def test_mixed_sign_amplitudes_are_renormalised_globally_as_hsv2rgb_does(spin_system, obs, matlab_rgb):
    """A mixed-sign amplitude column draws, in the colours MATLAB's three-argument hsv2rgb gives it."""
    colours = _face_colours(spin_system, obs)
    matlab = _sorted(matlab_rgb)
    assert colours.shape == matlab.shape
    assert colours == pytest.approx(matlab, rel=1e-14, abs=1e-14)


@pytest.mark.parametrize('column_count', [1, 2, 3])
def test_in_range_observables_keep_matplotlibs_colours(spin_system, column_count):
    """For saturations and values inside [0, 1] the global renormalisation is inert, and the colours are unchanged."""
    import matplotlib.colors as mcolors

    rng = np.random.default_rng(20261105)
    obs = rng.uniform(0.1, 1.0, size=(2, column_count))
    obs[:, 0] = rng.uniform(0.0, 6.0, size=2)
    hue = np.mod(obs[:, 0], 2 * np.pi) / (2 * np.pi)
    if column_count == 1:
        expected = [mcolors.hsv_to_rgb((hue[n], 0.75, 0.5)) for n in range(2)]
    elif column_count == 2:
        expected = [mcolors.hsv_to_rgb((hue[n], obs[n, 1] / obs[:, 1].max(), 0.5)) for n in range(2)]
    else:
        value = (obs[:, 2] - obs[:, 2].min()) / (obs[:, 2].max() - obs[:, 2].min())
        expected = [mcolors.hsv_to_rgb((hue[n], obs[n, 1] / obs[:, 1].max(), value[n])) for n in range(2)]
    colours = _face_colours(spin_system, obs)
    assert np.array_equal(colours, _sorted(expected))


# MATLAB R2026a's face colours for a strictly negative peak, saturations 1 and 2, the second below zero
NEGATIVE_PEAK_OBS = [[0.5, -1.0], [2.0, -2.0]]
NEGATIVE_PEAK_CDATA = [[0.5, 0.238732414637843, 0.0], [-0.40985931710274404, 0.5, -0.5]]


def test_a_negative_channel_is_drawn_at_zero_as_patch_draws_it(spin_system):
    """Pixels of a MATLAB R2025b patch: [-0.4099 0.5 -0.5] drew [0 0.502 0], the nearest end of [0, 1] by channel."""
    colours = _face_colours(spin_system, NEGATIVE_PEAK_OBS)
    matlab = _sorted([[0.5, 0.238732414637843, 0.0], [0.0, 0.5, 0.0]])
    assert colours.shape == matlab.shape
    assert colours == pytest.approx(matlab, rel=1e-14, abs=1e-14)


def test_the_patch_keeps_the_colour_it_was_given(spin_system):
    """FaceVertexCData holds what hsv2rgb returned, negative channels included: only the drawing is clipped."""
    fig = plt.figure()
    try:
        ax = fig.add_subplot(111, projection='3d')
        conc_plot(spin_system, np.array([1.0, 1.0]), np.array(NEGATIVE_PEAK_OBS), ax=ax)
        cdata = np.unique(ax.collections[0].face_vertex_cdata, axis=0)
    finally:
        plt.close(fig)
    assert cdata == pytest.approx(_sorted(NEGATIVE_PEAK_CDATA), rel=1e-14, abs=1e-14)


def _ragged_spin_system(ncells: int) -> dict:
    """A row of cells around x 287 and y 577 mm, alternately of three and of eight vertices."""
    vertices: list[np.ndarray] = []
    cells: list[np.ndarray] = []
    for n in range(ncells):
        nvert = 3 if n % 2 == 0 else 8
        angles = 2 * np.pi * np.arange(nvert) / nvert
        centre = np.array([286.9 + 0.5 * n / ncells, 576.0 + 3.0 * (n % 10) / 10])
        cells.append(len(vertices) + np.arange(nvert))
        vertices.extend(centre + 1e-3 * np.column_stack([np.cos(angles), np.sin(angles)]))
    mesh = {'zext': [-0.02, 0.02]}
    mesh['vor'] = {'ncells': ncells, 'max_cell_size': 8, 'vertices': np.array(vertices), 'cells': cells}
    return {'mesh': mesh}


def test_the_data_limits_are_those_of_the_vertices_the_bars_use():
    """Ragged faces leave spare slots in matplotlib's padded array; the limits take in the real vertices only."""
    spin_system = _ragged_spin_system(4000)
    vertices = spin_system['mesh']['vor']['vertices']
    fig = plt.figure()
    try:
        ax = fig.add_subplot(111, projection='3d')
        conc_plot(spin_system, np.full(4000, 0.01), ax=ax)
        x_limits = np.array(ax.xy_dataLim.intervalx)
        y_limits = np.array(ax.xy_dataLim.intervaly)
        z_limits = np.array(ax.zz_dataLim.intervalx)
    finally:
        plt.close(fig)
    assert np.array_equal(x_limits, [vertices[:, 0].min(), vertices[:, 0].max()])
    assert np.array_equal(y_limits, [vertices[:, 1].min(), vertices[:, 1].max()])
    assert np.array_equal(z_limits, [0.0, 0.01])


def test_the_data_limits_take_in_what_the_axes_held_before():
    """Bars drawn after the mesh widen the axes' data limits from the mesh's, as a patch added to an axes does."""
    spin_system = _ragged_spin_system(40)
    vertices = spin_system['mesh']['vor']['vertices']
    fig = plt.figure()
    try:
        ax = fig.add_subplot(111, projection='3d')
        ax.plot([280.0, 287.0], [577.0, 590.0], [0.0, 0.0])
        conc_plot(spin_system, np.full(40, -0.01), ax=ax)
        x_limits = np.array(ax.xy_dataLim.intervalx)
        y_limits = np.array(ax.xy_dataLim.intervaly)
        z_limits = np.array(ax.zz_dataLim.intervalx)
    finally:
        plt.close(fig)
    assert np.array_equal(x_limits, [280.0, vertices[:, 0].max()])
    assert np.array_equal(y_limits, [vertices[:, 1].min(), 590.0])
    assert np.array_equal(z_limits, [-0.01, 0.0])


@pytest.mark.parametrize(
    ('asked', 'matlab_pixel'),
    [
        ([-0.4099, 0.5, -0.5], [0.0, 0.50196, 0.0]),
        ([1.4, 0.5, 0.2], [1.0, 0.50196, 0.2]),
        ([0.5, 1.7, -3.0], [0.50196, 1.0, 0.0]),
        ([0.5, 0.2387, 0.0], [0.50196, 0.23922, 0.0]),
    ],
)
def test_the_pixel_at_a_faces_centre_is_the_pixel_patch_drew(asked, matlab_pixel):
    """The centre pixel of one flat face seen from above, against print -RGBImage of MATLAB R2025b's patch."""
    fig = plt.figure(figsize=(3, 3), dpi=96)
    try:
        ax = fig.add_subplot(111, projection='3d')
        ax.view_init(elev=90, azim=-90)
        ax.set_axis_off()
        faces = np.array([[1.0, 2.0, 3.0, 4.0, 1.0]])
        vertices = np.array([[0, 0, 0.5], [1, 0, 0.5], [1, 1, 0.5], [0, 1, 0.5]], dtype=float)
        _patch(ax, faces, vertices, np.array([asked]), 0.25)
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())
        centre = pixels[pixels.shape[0] // 2, pixels.shape[1] // 2, :3] / 255
    finally:
        plt.close(fig)
    assert centre == pytest.approx(matlab_pixel, abs=1.5 / 255)
