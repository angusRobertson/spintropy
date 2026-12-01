"""Tests for kernel/plotting/volplot.py.

The behaviours of volplot.m, and how volplot follows them:

- no colour calibration voxels are written into the working copy, so every
  voxel drawn is in the data;
- ``colormap(bwr_cmap()); clim([-1 1])`` colours each face from the 255
  colours of bwr_cmap, with the scale pinned to [-1, 1];
- the default alpha map, interpolated, divided by five and floored at 0.01,
  is spread linearly between the smallest and the largest magnitude drawn;
- ``'EdgeAlpha',0`` draws every plane's faces with no edges;
- ``axis([xmin xmax ymin ymax zmin zmax]); daspect([1 1 1])`` sets the axes.
  volplot sets the three limits and then an equal data aspect, in that order,
  and does not force a cubic box;
- ``CameraPosition`` at ``5*[xmax ymax zmax]``, ``camorbit(15,0)`` and the
  perspective projection set the view; on a small box the up vector the orbit
  leaves rolls it, and the box corners land where MATLAB's saved figures put them;
- ``box on; kgrid`` gives the axes a grid at the major ticks, whatever the
  defaults say, and no minor ticks;
- ``kxlabel('X'); kylabel('Y'); kzlabel('Z')`` label the axes as those
  functions do, and nothing lays the figure out afresh, so a figure opened
  with kfigure() keeps its own layout;
- a NaN voxel is a hole, as a value under 1/64 is;
- the grumbler refuses a cube with fewer than two points along any dimension.

Coverage: SCOPE31-PARTIAL -- the behaviours above and the printed report
lines. The value scaling and the clipping are not covered here.
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from mpl_toolkits.mplot3d import proj3d

from spintropy import bwr_cmap, kfigure, kxlabel, kylabel, kzlabel, volplot

MESSAGE = 'data_cube must be a real 3D array with at least two points along each dimension.'


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure after each test."""
    yield
    plt.close('all')


def _surfaces():
    """The 3D surfaces volplot drew on the current figure."""
    return plt.gcf().axes[0].collections


@pytest.mark.parametrize(
    'cube',
    [
        np.ones((1, 4, 4)),
        np.ones((4, 1, 4)),
        np.ones((4, 4, 1)),
        np.ones((4, 4, 4)) + 1j * np.ones((4, 4, 4)),
        np.ones((4, 4)),
    ],
    ids=['x_singleton', 'y_singleton', 'z_singleton', 'complex', 'two_dimensional'],
)
def test_volplot_refuses_bad_cube_with_the_new_message(cube):
    """A singleton axis, a complex cube and a 2D array all get the one message."""
    with pytest.raises(ValueError, match=re.escape(MESSAGE) + '$'):
        volplot(cube)


def test_volplot_accepts_two_points_per_dimension():
    """Two points along every dimension is the smallest cube allowed."""
    cube = np.zeros((2, 2, 2))
    cube[1, 0, 1] = 1.0
    volplot(cube)
    assert len(_surfaces()) > 0


def test_volplot_all_zero_cube_draws_nothing():
    """With no calibration spots, a cube of zeros has nothing to draw."""
    volplot(np.zeros((4, 4, 4)))
    assert len(_surfaces()) == 0


def test_volplot_draws_no_fabricated_voxels():
    """A single non-zero voxel gives exactly one plane in each of the three orientations."""
    cube = np.zeros((4, 4, 4))
    cube[2, 2, 2] = 1.0
    volplot(cube)
    assert len(_surfaces()) == 3


def test_volplot_axis_limits_and_equal_data_aspect():
    """The axes span exactly the requested ranges, at one unit per unit on every axis.

    The ranges are 4 by 0.5 by 4, so an equal data aspect gives box ratios of
    1 : 0.125 : 1, where a cubic box would give 1 : 1 : 1.
    """
    cube = np.zeros((4, 4, 4))
    cube[1, 2, 3] = 1.0
    volplot(cube, [-1, 3, 0.5, 1.0, -2, 2])
    ax = plt.gcf().axes[0]

    assert ax.get_xlim() == (-1, 3)
    assert ax.get_ylim() == (0.5, 1.0)
    assert ax.get_zlim() == (-2, 2)
    assert ax.get_aspect() == 'equal'
    box = np.asarray(ax.get_box_aspect())
    np.testing.assert_allclose(box / box[0], [1.0, 0.125, 1.0], rtol=1e-12)


def _drawn_faces():
    """RGBA of every face volplot drew on the current figure."""
    return np.vstack([surface.get_facecolor() for surface in _surfaces()])


def test_volplot_colours_faces_from_bwr_cmap_pinned_to_unit_interval():
    """A voxel at a quarter of the maximum takes bwr_cmap's colour 160 of 255.

    clim([-1 1]) maps 0.25 to fix((0.25+1)/2*255)+1 = 160, which is
    [1, (95/127)^2, (95/127)^2] in bwr_cmap. A colour scale normalised to the
    data range would map 0.25 towards the blue end, and a linear blue-white-red
    ramp would give [1, 0.75, 0.75].
    """
    cube = np.zeros((4, 4, 4))
    cube[1, 1, 1] = 1.0
    cube[2, 2, 2] = 0.25
    cube[1, 2, 1] = 0.1
    volplot(cube)

    faces = _drawn_faces()
    drawn = faces[faces[:, 3] > 0]
    assert len(drawn) > 0
    assert np.all(drawn[:, 0] == pytest.approx(1.0))
    quarter = bwr_cmap()[159]
    np.testing.assert_allclose(quarter, [1.0, (95 / 127) ** 2, (95 / 127) ** 2], rtol=1e-12)
    assert np.any(np.all(np.isclose(drawn[:, :3], quarter, rtol=0, atol=1e-12), axis=1))


def test_volplot_alpha_follows_the_scaled_alpha_map():
    """Alpha is the .m's alpha map, spread linearly over [smallest, largest] drawn magnitude.

    The default alpha map is 64 values from 0 to 1. Interpolated at a quarter
    step it is 253 values from 0 to 1, divided by five it ends at 0.2, and the
    0.01 floor hides its first 13 entries. With magnitudes 1, 0.5, 0.06 and
    0.02 the limits are [0.02, 1]: 1 takes entry 253 (alpha 0.2), 0.5 takes
    entry fix(0.48/0.98*253)+1 = 124 (alpha 0.2*123/252), and 0.06 takes
    entry 11, under the floor. abs(v)/5 would give 0.2, 0.1, 0.012 and 0.004.
    """
    cube = np.zeros((6, 6, 6))
    cube[1, 1, 1] = 1.0
    cube[2, 2, 2] = 0.5
    cube[3, 3, 3] = 0.06
    cube[4, 4, 4] = 0.02
    volplot(cube)

    alphas = np.unique(np.round(_drawn_faces()[:, 3], 12))
    shown = alphas[alphas > 0]
    np.testing.assert_allclose(shown, [0.2 * 123 / 252, 0.2], rtol=1e-9)


def test_volplot_draws_a_nan_voxel_as_it_draws_a_zero():
    """A NaN voxel is a hole, as a value under 1/64 is: the .m makes both NaN before surf.

    The NaN sits in one drawn plane of each family, and the magnitudes 1, 0.5
    and 0.02 put the alpha limits at [0.02, 1], so the faces are alpha-mapped
    through the scaled branch with the NaN in the cube.
    """
    cube = np.zeros((4, 4, 4))
    cube[1, 1, 1] = 1.0
    cube[2, 2, 2] = 0.5
    cube[0, 0, 3] = 0.02
    plt.figure()
    volplot(cube)
    alphas_with_zero = _drawn_faces()[:, 3]

    cube[1, 2, 2] = np.nan
    plt.figure()
    volplot(cube)
    alphas_with_nan = _drawn_faces()[:, 3]

    np.testing.assert_array_equal(alphas_with_nan, alphas_with_zero)
    shown = np.unique(np.round(alphas_with_nan[alphas_with_nan > 0], 12))
    np.testing.assert_allclose(shown, [0.2 * 123 / 252, 0.2], rtol=1e-9)


def _rendered_pixels():
    """RGBA pixels of the current figure, drawn afresh."""
    figure = plt.gcf()
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba()).copy()


def test_volplot_draws_faces_without_edges():
    """surf(...,'EdgeAlpha',0) draws no edges, so stroking none must leave every pixel as it is.

    plot_surface given face colours outlines each face in that face's own
    colour and alpha, a point wide, unless told otherwise; an outline adds
    opacity to every plane, twice over along each shared edge.
    """
    cube = np.zeros((8, 8, 8))
    cube[2:6, 2:6, 2:6] = 1.0
    cube[3, 3, 3] = 0.5
    cube[4, 4, 4] = 0.05
    plt.figure(figsize=(3, 3), dpi=100)
    volplot(cube)
    as_drawn = _rendered_pixels()

    for surface in _surfaces():
        surface.set_linewidth(0)
    without_edges = _rendered_pixels()

    assert len(_surfaces()) > 0
    np.testing.assert_array_equal(as_drawn, without_edges)


def _ticks_in_view(axis, locations):
    """The tick locations a drawn axis keeps, its view interval's ends included."""
    low, high = sorted(axis.get_view_interval())
    tolerance = 1e-10 * (high - low)
    return [loc for loc in locations if low - tolerance <= loc <= high + tolerance]


def test_volplot_draws_the_grid_at_the_major_ticks_whatever_the_defaults():
    """box on; kgrid: a grid line at each labelled tick of the three axes, and no minor mesh.

    volplot.m turns XGrid, YGrid and ZGrid on and ends with kgrid, so its figure
    has a grid whatever the defaults say; kgrid.m adds no minor ticks, so the
    lines sit at the labelled ticks only. The defaults here turn the 3-D grid off.
    """
    cube = np.zeros((6, 6, 6))
    cube[1:5, 1:5, 1:5] = 1.0
    with matplotlib.rc_context({'axes3d.grid': False}):
        volplot(cube, [-10, 10, -10, 10, -10, 10])
        axes = plt.gcf().axes[0]
        plt.gcf().canvas.draw()

    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        major_in_view = _ticks_in_view(axis, axis.get_majorticklocs())
        assert len(axis.get_minorticklocs()) == 0
        assert len(major_in_view) > 0
        assert len(axis.gridlines.get_segments()) == len(major_in_view)


def test_volplot_one_drawn_magnitude_takes_the_top_of_the_alpha_map():
    """With every drawn magnitude equal, the alpha limits have no width; the faces take alpha 0.2."""
    cube = np.zeros((4, 4, 4))
    cube[1, 1, 1] = 1.0
    cube[2, 2, 2] = -0.5
    volplot(cube)

    alphas = np.unique(np.round(_drawn_faces()[:, 3], 12))
    np.testing.assert_allclose(alphas[alphas > 0], [0.2], rtol=1e-12)


def test_volplot_view_on_a_large_box_is_the_corner_orbited_by_15_degrees():
    """Far from the origin the camera at 5*[xmax ymax zmax] looks down the box diagonal, orbited by 15 degrees.

    The diagonal of a cube is 45 degrees in azimuth and atan(1/sqrt(2)) in
    elevation; camorbit(15,0) adds 15 degrees of azimuth. The pivot of the orbit
    sits half a unit from the origin, which moves a box of 2000 by under 0.01
    degrees.
    """
    cube = np.zeros((4, 4, 4))
    cube[1, 1, 1] = 1.0
    volplot(cube, [-1000, 1000, -1000, 1000, -1000, 1000])
    ax = plt.gcf().axes[0]

    assert ax.azim == pytest.approx(60.0, abs=0.01)
    assert ax.elev == pytest.approx(np.degrees(np.arctan(1 / np.sqrt(2))), abs=0.01)
    assert ax.roll == pytest.approx(0.0, abs=0.01)


def test_volplot_view_on_a_small_box_orbits_about_the_empty_axes_target():
    """On a box of 0.3 by 0.25 by 0.27 the azimuth is 44 degrees, as MATLAB draws it.

    In MATLAB's figure of that box the X and Y edges span 145 and 150 pixels
    for 0.2 units each, a ratio of tan(44 degrees). An orbit about the box
    centre would give 54.8 degrees; camorbit runs on the empty axes, whose
    target is at (0.5, 0.5).
    """
    cube = np.zeros((4, 4, 4))
    cube[1, 1, 1] = 1.0
    volplot(cube, [-0.15, 0.15, -0.125, 0.125, -0.135, 0.135])
    ax = plt.gcf().axes[0]

    assert ax.azim == pytest.approx(44.0, abs=1.5)
    assert ax.elev == pytest.approx(34.4, abs=1.5)


# Box corners, as (x, y, z) signs, at the pixels (right, down) where MATLAB's figure of each example draws them
# fmt: off
MATLAB_CORNERS = {
    'flow_test_3': (
        [-0.01, 0.01, -0.01, 0.01, -0.01, 0.01],
        {'---': (108, 283), '--+': (268, 41), '+--': (114, 401), '++-': (384, 549),
         '-++': (515, 190), '+++': (563, 297), '-+-': (354, 425)},
    ),
    'phase_encoding_3d': (
        [-0.108, 0.108, -0.09, 0.09, -0.09, 0.09],
        {'+--': (71, 237), '+-+': (236, 35), '++-': (134, 487), '-+-': (411, 514),
         '--+': (497, 131), '-++': (608, 354)},
    ),
    'press_3d_example': (
        [-0.15, 0.15, -0.125, 0.125, -0.135, 0.135],
        {'+-+': (108, 115), '+--': (140, 359), '++-': (328, 486), '-+-': (538, 322),
         '-++': (557, 80), '--+': (348, 2), '---': (351, 229)},
    ),
}
# fmt: on


@pytest.mark.parametrize('example', list(MATLAB_CORNERS))
def test_volplot_draws_the_box_corners_where_matlab_draws_them(example):
    """The drawn box corners match MATLAB's, up to a shift and a scale, to within three of its pixels.

    The corners were read from MATLAB's saved figure of each example. There
    the camera is rolled about the line of sight, by 34 degrees for the 0.02
    box of flow_test_3 and by 45 degrees for the phase_encoding_3d phantom,
    so that the y axis runs down the screen, while the press_3d_example box
    is within 1.3 degrees of upright. Keeping +z upright misplaces the
    corners by 127, 186 and 5.5 pixels in turn. The fit allows no rotation,
    and its scale must be positive, so a half turn cannot pass either.
    """
    box, pixels = MATLAB_CORNERS[example]
    cube = np.zeros((4, 4, 4))
    cube[1, 1, 1] = 1.0
    volplot(cube, box)
    ax = plt.gcf().axes[0]
    plt.gcf().canvas.draw()

    bounds = np.reshape(box, (3, 2))
    labels = list(pixels)
    points = np.array(
        [[bounds[k, 1] if sign == '+' else bounds[k, 0] for k, sign in enumerate(label)] for label in labels]
    )
    screen_x, screen_y, _ = proj3d.proj_transform(points[:, 0], points[:, 1], points[:, 2], ax.get_proj())
    drawn = ax.transData.transform(np.column_stack([screen_x, screen_y]))
    measured = np.array([pixels[label] for label in labels], dtype=float) * [1, -1]

    drawn_centred = drawn - drawn.mean(axis=0)
    measured_centred = measured - measured.mean(axis=0)
    scale = np.sum(drawn_centred * measured_centred) / np.sum(drawn_centred**2)
    misfit = np.sqrt(np.mean(np.sum((measured_centred - scale * drawn_centred) ** 2, axis=1)))
    assert scale > 0
    assert misfit < 3.0


def test_volplot_perspective_is_as_strong_as_the_camera_distance_makes_it():
    """The camera is five box half-diagonals from a large box, so the sight line's near end looks 6/4 its far end.

    A segment across the line of sight, at the box half-diagonal in front of the
    centre and behind it, is seen at distances 5 - 1 and 5 + 1 half-diagonals.
    An orthographic projection draws the two the same size.
    """
    cube = np.zeros((4, 4, 4))
    cube[1, 1, 1] = 1.0
    volplot(cube, [-1000, 1000, -1000, 1000, -1000, 1000])
    ax = plt.gcf().axes[0]

    elevation = np.radians(ax.elev)
    azimuth = np.radians(ax.azim)
    sight = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    across = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    half_diagonal = 1000 * np.sqrt(3)
    projection = ax.get_proj()

    def drawn_length(centre):
        ends = np.array([centre, centre + across])
        screen_x, screen_y, _ = proj3d.proj_transform(ends[:, 0], ends[:, 1], ends[:, 2], projection)
        return np.hypot(screen_x[1] - screen_x[0], screen_y[1] - screen_y[0])

    ratio = drawn_length(half_diagonal * sight) / drawn_length(-half_diagonal * sight)
    assert ratio == pytest.approx(6 / 4, rel=1e-3)


def test_every_plane_has_one_face_per_grid_cell():
    """surf draws (ny-1)*(nx-1) faces per plane; plot_surface's default stride of 50 would halve a 52-point axis."""
    plt.figure()
    volplot(np.ones((52, 2, 2)))
    counts = [len(surface.get_facecolor()) for surface in _surfaces()]
    assert max(counts) == 51


def test_the_scale_factor_prints_as_num2str_prints_it(capsys):
    """num2str gives pi as 3.1416, where the float repr has sixteen digits."""
    cube = np.ones((3, 3, 3))
    cube[0, 0, 0] = np.pi
    plt.figure()
    volplot(cube)
    assert 'Positive values divided by 3.1416 to map them into [0,1].' in capsys.readouterr().out


def test_an_integral_maximum_prints_without_a_decimal_point(capsys):
    """num2str(5) is '5', where a float prints as '5.0'."""
    plt.figure()
    volplot(5.0 * np.ones((3, 3, 3)))
    assert 'Positive values divided by 5 to map them into [0,1].' in capsys.readouterr().out


def test_the_clip_and_negative_lines_print_as_num2str_prints_them(capsys):
    """Each of the four report lines goes through num2str."""
    cube = np.ones((3, 3, 3))
    cube[0, 0, 0] = np.pi
    cube[1, 1, 1] = -2.5
    plt.figure()
    volplot(cube, clip_ranges=[0.5, 0.25])
    printed = capsys.readouterr().out
    assert 'Positive values clipped at 0.5 and remapped into [0,1].' in printed
    assert 'Negative values divided by 2.5 to map them into [-1,0].' in printed
    assert 'Negative values clipped at -0.25 and remapped into [-1,0].' in printed


def test_each_of_the_three_plane_families_has_one_face_per_grid_cell():
    """One voxel lights one plane per family, each of (a-1)*(b-1) faces, as surf draws it, on its own two extents."""
    cube = np.zeros((52, 54, 57))
    cube[7, 9, 11] = 1.0
    plt.figure()
    volplot(cube)
    counts = sorted(len(surface.get_facecolor()) for surface in _surfaces())
    assert counts == sorted([51 * 53, 51 * 56, 53 * 56])


def test_volplot_labels_its_axes_as_kxlabel_kylabel_and_kzlabel_label_them():
    """kxlabel('X'); kylabel('Y'); kzlabel('Z'): each label and each axis' tick labels as those functions draw them."""
    cube = np.zeros((4, 4, 4))
    cube[1, 1, 1] = 1.0
    plt.figure()
    volplot(cube)
    ax = plt.gcf().axes[0]

    reference = plt.figure().add_subplot(1, 1, 1, projection='3d')
    kxlabel('X', ax=reference)
    kylabel('Y', ax=reference)
    kzlabel('Z', ax=reference)

    for name in 'xyz':
        drawn, expected = getattr(ax, f'{name}axis'), getattr(reference, f'{name}axis')
        assert drawn.label.get_text() == expected.label.get_text()
        assert drawn.label.get_fontsize() == expected.label.get_fontsize()
        assert drawn.get_major_ticks()[0].label1.get_fontsize() == expected.get_major_ticks()[0].label1.get_fontsize()


def test_volplot_keeps_the_layout_of_the_figure_it_draws_in():
    """volplot.m has no tight layout, so a kfigure() figure keeps its own layout, MATLAB's, after the call."""
    cube = np.zeros((4, 4, 4))
    cube[1, 1, 1] = 1.0
    fig = kfigure()
    engine = fig.get_layout_engine()
    volplot(cube)
    assert engine is not None
    assert fig.get_layout_engine() is engine
