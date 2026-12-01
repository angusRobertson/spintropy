"""NaN tests for src/spintropy/kernel/plotting/plot_3d.py.

plot_3d.m takes its data extents with max(spectrum,[],'all') and min(spectrum,[],'all'), which omit NaN, so a cube
holding a NaN is drawn. Once the levels are finite, the isosurface must leave a gap at the NaN: MATLAB's isosurface
returns no vertex there, where skimage's marching_cubes returns vertices with NaN coordinates.

Ground truth from MATLAB R2025b, with no figure drawn, on the cube of _cube():

    isosurface(cube,0.5)                 24 vertices, 44 faces, no NaN
    the same, cube(3,3,3)=NaN            21 vertices, 33 faces, no NaN
    max(cube,[],'all'), the same cube    0.61878339180614084
    min(cube,[],'all'), the same cube    6.1442123533282098e-06

marching_cubes triangulates differently, which a clean cube does not show and this one does: with the NaN it has 24
vertices, 3 of them NaN, and 44 faces, 10 of which touch those 3, so plot_3d draws 21 vertices and 34 faces.

The 3-D panel's isosurfaces are red patches with no edges and the default FaceAlpha of 1, lit by camlight() with
lighting('gouraud'). Where that camlight stands for one cube was read back with get() in MATLAB R2025b, after the .m's
own calls; the lighting itself is lit_patch's, whose test works its formula by hand.

plot_3d.m labels the 3-D panel with kxlabel, kylabel and kzlabel, and so does plot_3d: the label test compares the panel
with a 3-D axes that the three helpers labelled with the same texts, the labels and every tick label alike.

plot_3d.m resizes its figure last, and MATLAB lays the projections' labels and colour bars out again at the new size;
plot_2d cuts a colour bar's room from its panel when the bar is drawn, so plot_3d sizes the figure first. The layout
tests draw the figure in a new kfigure, with the long ppm labels of the protein examples, and read each projection's
box against its grid cell and its two axis labels against each other.

Coverage: SCOPE31-PARTIAL -- this pins the NaN handling, the isosurface of a clean cube, which axis carries which
dimension and which way each runs, the 3-D panel's camera and projection, its light, colour and opacity, its labels,
the size of each projection's box, the clearance of its two axis labels and that of its colour bar's tick labels. The
grumble, the units and the texts of the three projections' labels are not covered here.
"""

from __future__ import annotations

import importlib

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes._base import _AxesBase
from mpl_toolkits.mplot3d import Axes3D, proj3d

from spintropy import ft_axis, kfigure, kxlabel, kylabel, kzlabel, plot_3d

plot_3d_module = importlib.import_module('spintropy.kernel.plotting.plot_3d')


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


@pytest.fixture
def spin_system():
    """The fields that plot_3d reads."""
    return {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}}


@pytest.fixture
def parameters():
    """A 6 x 6 x 6 cube in Hz."""
    return {
        'sweep': [1000.0, 1000.0, 1000.0],
        'spins': ['1H', '1H', '1H'],
        'offset': [0.0, 0.0, 0.0],
        'npoints': [6, 6, 6],
        'zerofill': [6, 6, 6],
        'axis_units': 'Hz',
    }


def _cube() -> np.ndarray:
    """MATLAB's [g1,g2,g3]=ndgrid(linspace(-2,2,6)); exp(-(g1.^2+g2.^2+g3.^2))."""
    grid = np.linspace(-2, 2, 6)
    first, second, third = np.meshgrid(grid, grid, grid, indexing='ij')
    return np.exp(-(first**2 + second**2 + third**2))


def _meshes(monkeypatch, spin_system, parameters, cube) -> list:
    """Draw the cube at the single level 0.5 of the measurement, and return each mesh's array of triangles."""
    meshes = []
    real_lit_patch = plot_3d_module.lit_patch

    def recording_lit_patch(ax, vertices, faces, *args, **kwargs):
        meshes.append(np.asarray(vertices)[np.asarray(faces)])
        return real_lit_patch(ax, vertices, faces, *args, **kwargs)

    monkeypatch.setattr(plot_3d_module, 'lit_patch', recording_lit_patch)
    monkeypatch.setattr(plot_3d_module, 'contspacing', lambda *args: (np.array([0.5]), None, None))
    plt.figure()
    plot_3d(spin_system, cube, parameters, 1, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    return meshes


def test_a_cube_with_a_nan_draws_all_four_panels(spin_system, parameters):
    """smax and smin omit the NaN, and the figure gets its four axes."""
    cube = _cube()
    cube[2, 2, 2] = np.nan
    plt.figure()
    plot_3d(spin_system, cube, parameters, 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')

    figure = plt.gcf()
    plot_axes = [axes for axes in figure.axes if axes.get_xlabel()]
    assert len(plot_axes) == 4
    figure.canvas.draw()


def test_the_levels_come_from_the_extents_that_omit_the_nan(monkeypatch, spin_system, parameters):
    """contspacing receives what MATLAB's max and min return for this cube."""
    cube = _cube()
    cube[2, 2, 2] = np.nan
    extents = []
    real_contspacing = plot_3d_module.contspacing

    def recording_contspacing(xmax, xmin, *args):
        extents.append((xmax, xmin))
        return real_contspacing(xmax, xmin, *args)

    monkeypatch.setattr(plot_3d_module, 'contspacing', recording_contspacing)
    plt.figure()
    plot_3d(spin_system, cube, parameters, 1, [0.02, 0.2, 0.02, 0.2], 2, 'positive')

    np.testing.assert_allclose(extents[0], (0.61878339180614084, 6.1442123533282098e-06), rtol=1e-15, atol=0)


def test_the_isosurface_of_a_cube_with_a_nan_has_a_gap_as_matlabs_has(monkeypatch, spin_system, parameters):
    """MATLAB's isosurface has 21 vertices and no NaN at this level, where marching_cubes alone has 24 with 3 NaN."""
    cube = _cube()
    cube[2, 2, 2] = np.nan
    meshes = _meshes(monkeypatch, spin_system, parameters, cube)

    assert len(meshes) == 1
    assert not np.isnan(meshes[0]).any()
    assert np.unique(meshes[0].reshape(-1, 3), axis=0).shape[0] == 21

    # The face count is each triangulation's own: 34 here against MATLAB's 33, each a gap in a clean cube's 44
    assert meshes[0].shape == (34, 3, 3)


def test_the_isosurface_of_a_clean_cube_keeps_every_face(monkeypatch, spin_system, parameters):
    """MATLAB's isosurface gives 44 faces at this level, and plot_3d's are marching_cubes' own, on the axes."""
    meshes = _meshes(monkeypatch, spin_system, parameters, _cube())

    assert meshes[0].shape == (44, 3, 3)
    verts, faces, _, _ = plot_3d_module.marching_cubes(_cube(), level=0.5)
    ft_axis_values = -500.0 + 1000.0 / 6.0 * np.arange(6)
    scale = (ft_axis_values[-1] - ft_axis_values[0]) / 5

    # marching_cubes returns single precision, in which plot_3d scales its vertices
    np.testing.assert_allclose(
        meshes[0], (verts * scale + ft_axis_values[0])[:, [1, 0, 2]][faces], rtol=1e-6, atol=1e-3
    )


def test_an_all_nan_cube_is_refused_as_contspacing_refuses_it(spin_system, parameters):
    """max of an all-NaN cube is NaN in MATLAB too, whose contspacing stops at this message."""
    plt.figure()
    with pytest.warns(RuntimeWarning, match='All-NaN'), pytest.raises(ValueError, match='smax must be a finite real'):
        plot_3d(spin_system, np.full((6, 6, 6), np.nan), parameters, 1, [0.02, 0.2, 0.02, 0.2], 2, 'positive')


def _distinct_sweeps(parameters) -> dict:
    """The cube's parameters with a different sweep and a different spin label on each of the three dimensions."""
    changed = dict(parameters)
    changed['sweep'] = [1000.0, 2000.0, 3000.0]
    changed['spins'] = ['15N', '13C', '1H']
    return changed


def test_the_three_d_panel_carries_f2_on_x_and_f1_on_y(spin_system, parameters):
    """meshgrid(axis_f2, axis_f1, axis_f3) makes x the F2 axis and y the F1 axis, labelled with their own spins."""
    parameters = _distinct_sweeps(parameters)
    plt.figure()
    plot_3d(spin_system, _cube(), parameters, 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    panel = plt.gcf().axes[0]

    axis_f1 = ft_axis(0.0, 1000.0, 6)
    axis_f2 = ft_axis(0.0, 2000.0, 6)
    np.testing.assert_allclose(sorted(panel.get_xlim()), [axis_f2.min(), axis_f2.max()])
    np.testing.assert_allclose(sorted(panel.get_ylim()), [axis_f1.min(), axis_f1.max()])
    assert panel.get_xlabel().startswith('13C')
    assert panel.get_ylabel().startswith('15N')


def test_the_isosurface_vertices_have_f2_in_the_first_column(monkeypatch, spin_system, parameters):
    """The vertices lie in the box x in the F2 range, y in the F1 range."""
    parameters = _distinct_sweeps(parameters)
    meshes = _meshes(monkeypatch, spin_system, parameters, _cube())
    vertices = meshes[0].reshape(-1, 3)
    axis_f1 = ft_axis(0.0, 1000.0, 6)
    axis_f2 = ft_axis(0.0, 2000.0, 6)
    assert vertices[:, 0].min() >= axis_f2.min() - 1e-3
    assert vertices[:, 0].max() <= axis_f2.max() + 1e-3
    assert vertices[:, 1].min() >= axis_f1.min() - 1e-3
    assert vertices[:, 1].max() <= axis_f1.max() + 1e-3
    assert vertices[:, 0].max() - vertices[:, 0].min() > 1.5 * (vertices[:, 1].max() - vertices[:, 1].min())


def test_every_panel_ends_with_both_frequency_axes_reversed(spin_system, parameters):
    """set(gca,'XDir','reverse','YDir','reverse') is idempotent: every panel ends reversed."""
    plt.figure()
    plot_3d(spin_system, _cube(), parameters, 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    plot_axes = [axes for axes in plt.gcf().axes if axes.get_xlabel()]
    assert len(plot_axes) == 4
    for axes in plot_axes:
        assert axes.xaxis.get_inverted()
        assert axes.yaxis.get_inverted()


def test_a_peak_off_the_diagonal_lands_at_its_own_f2_on_x_and_its_own_f1_on_y(monkeypatch, spin_system, parameters):
    """A peak at row 2, column 4, plane 3 of a non-cubic cube, its three axes far apart, is drawn at that point."""
    rows, columns, planes = 7, 9, 11
    grid_1, grid_2, grid_3 = np.meshgrid(np.arange(rows), np.arange(columns), np.arange(planes), indexing='ij')
    cube = np.exp(-((grid_1 - 2.0) ** 2 + (grid_2 - 4.0) ** 2 + (grid_3 - 3.0) ** 2) / 2)
    parameters = dict(parameters)
    parameters['offset'] = [5000.0, -3000.0, 1000.0]
    parameters['sweep'] = [1000.0, 2000.0, 500.0]
    parameters['npoints'] = [rows, columns, planes]
    parameters['zerofill'] = [rows, columns, planes]
    vertices = _meshes(monkeypatch, spin_system, parameters, cube)[0].reshape(-1, 3)
    np.testing.assert_allclose(
        [vertices[:, 0].mean(), vertices[:, 1].mean(), vertices[:, 2].mean()],
        [ft_axis(-3000.0, 2000.0, columns)[4], ft_axis(5000.0, 1000.0, rows)[2], ft_axis(1000.0, 500.0, planes)[3]],
        rtol=1e-2,
    )


def test_the_panels_do_not_need_a_setter_that_matplotlib_gained_in_3_11(monkeypatch, spin_system, parameters):
    """The package declares matplotlib>=3.10.7, and Axis.set_inverted is what every release of that range offers."""
    for owner, name in [(_AxesBase, 'set_xinverted'), (_AxesBase, 'set_yinverted'), (Axes3D, 'set_zinverted')]:
        monkeypatch.delattr(owner, name, raising=False)
    plt.figure()
    plot_3d(spin_system, _cube(), parameters, 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    plot_axes = [axes for axes in plt.gcf().axes if axes.get_xlabel()]
    assert len(plot_axes) == 4
    assert all(axes.xaxis.get_inverted() and axes.yaxis.get_inverted() for axes in plot_axes)


def _screen(panel, corners) -> np.ndarray:
    """Where each data point of corners lands in the panel's projected plane, one row of (right, up) per point."""
    panel.figure.canvas.draw()
    corners = np.array(corners, dtype=float)
    right, up, _ = proj3d.proj_transform(corners[:, 0], corners[:, 1], corners[:, 2], panel.get_proj())
    return np.column_stack([right, up])


def _box(panel) -> tuple:
    """The low and high ends of each of the panel's three axes, whatever their direction."""
    return tuple(sorted(limits) for limits in (panel.get_xlim3d(), panel.get_ylim3d(), panel.get_zlim3d()))


def test_the_three_d_panel_is_seen_from_the_side_matlab_draws_it_from(spin_system, parameters):
    """Low F3 on top, the floor's low-F2 low-F1 corner nearest and lowest, its low-F2 high-F1 corner on the left.

    Read from MATLAB's own figure of a heteronuclear spectrum: the camera position the .m sets, beyond the low end of
    every reversed axis, shows the floor from above with its low-F2, low-F1 corner at the bottom of the panel.
    """
    plt.figure()
    plot_3d(spin_system, _cube(), _distinct_sweeps(parameters), 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    panel = plt.gcf().axes[0]
    (x_low, x_high), (y_low, y_high), (z_low, z_high) = _box(panel)
    floor = _screen(
        panel, [[x_low, y_low, z_high], [x_low, y_high, z_high], [x_high, y_low, z_high], [x_high, y_high, z_high]]
    )
    ceiling_corner = _screen(panel, [[x_low, y_low, z_low]])[0]

    # The floor's nearest corner is the lowest point of the floor, and the low end of F3 is above the high end
    assert np.argmin(floor[:, 1]) == 0
    assert ceiling_corner[1] > floor[0, 1]

    # The low-F2 corner at the high end of F1 is on the left, the high-F2 corner at the low end of F1 on the right
    assert floor[1, 0] < floor[0, 0] < floor[2, 0]


def test_the_view_follows_the_camera_position_of_the_m_on_axes_far_from_zero(spin_system, parameters):
    """CameraPosition is 100 times each axis's min minus max, a point in data units, so offsets turn the view off 45."""
    rows, columns, planes = 7, 9, 11
    grid_1, grid_2, grid_3 = np.meshgrid(np.arange(rows), np.arange(columns), np.arange(planes), indexing='ij')
    cube = np.exp(-((grid_1 - 2.0) ** 2 + (grid_2 - 4.0) ** 2 + (grid_3 - 3.0) ** 2) / 2)
    parameters = dict(parameters)
    parameters['offset'] = [5000.0, -3000.0, 1000.0]
    parameters['sweep'] = [1000.0, 2000.0, 500.0]
    parameters['npoints'] = [rows, columns, planes]
    parameters['zerofill'] = [rows, columns, planes]
    plt.figure()
    plot_3d(spin_system, cube, parameters, 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    panel = plt.gcf().axes[0]

    # MATLAB's camera and target in data units; its plot box runs each reversed axis from high to low
    axes_in_order = [ft_axis(-3000.0, 2000.0, columns), ft_axis(5000.0, 1000.0, rows), ft_axis(1000.0, 500.0, planes)]
    camera = np.array([100 * (axis.min() - axis.max()) for axis in axes_in_order])
    target = np.array([(axis.min() + axis.max()) / 2 for axis in axes_in_order])
    extent = np.array([axis.max() - axis.min() for axis in axes_in_order])
    toward_camera = -(camera - target) / extent
    elevation = np.degrees(np.arctan2(toward_camera[2], np.hypot(toward_camera[0], toward_camera[1])))
    azimuth = np.degrees(np.arctan2(toward_camera[1], toward_camera[0]))

    np.testing.assert_allclose([panel.elev, panel.azim], [elevation, azimuth], rtol=0, atol=1e-9)
    assert abs(azimuth - 45.0) > 1.0


def test_the_three_d_panel_is_an_orthographic_projection(spin_system, parameters):
    """MATLAB axes project orthographically by default, so the box's four vertical edges are drawn as one vector."""
    plt.figure()
    plot_3d(spin_system, _cube(), _distinct_sweeps(parameters), 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    panel = plt.gcf().axes[0]
    (x_low, x_high), (y_low, y_high), (z_low, z_high) = _box(panel)
    edges = []
    for x_end in (x_low, x_high):
        for y_end in (y_low, y_high):
            ends = _screen(panel, [[x_end, y_end, z_low], [x_end, y_end, z_high]])
            edges.append(ends[1] - ends[0])
    np.testing.assert_allclose(edges, [edges[0]] * 4, rtol=0, atol=1e-12)


# The camlight of the .m's 3-D panel, read back with get() in MATLAB R2025b after the .m's own calls, from subplot to
# camlight, on this cube with F1, F2 and F3 offsets of 5000, -3000 and 1000 Hz and sweeps of 1000, 2000 and 4000 Hz:
# a local light, 30 degrees right of and above the camera of the new axes, as far from the box centre as that camera
MATLAB_CAMLIGHT_POSITION = [3083.3333333333312, 8525.1058491018248, 22317.301761277631]


def _lit_calls(monkeypatch, spin_system, parameters) -> list:
    """Draw the measured cube at two levels and return the arguments of each lit_patch call."""
    calls = []
    real_lit_patch = plot_3d_module.lit_patch
    lit_parameters = dict(parameters)
    lit_parameters['offset'] = [5000.0, -3000.0, 1000.0]
    lit_parameters['sweep'] = [1000.0, 2000.0, 4000.0]

    def recording_lit_patch(ax, vertices, faces, face_colours, face_alpha, lights, face_lighting='flat', material=None):
        calls.append(
            {
                'colours': face_colours,
                'alpha': face_alpha,
                'lights': lights,
                'mode': face_lighting,
                'material': material,
            }
        )
        return real_lit_patch(ax, vertices, faces, face_colours, face_alpha, lights, face_lighting, material)

    monkeypatch.setattr(plot_3d_module, 'lit_patch', recording_lit_patch)
    monkeypatch.setattr(plot_3d_module, 'contspacing', lambda *args: (np.array([0.3, 0.5]), None, None))
    plt.figure()
    plot_3d(spin_system, _cube(), lit_parameters, 2, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    return calls


def test_the_isosurfaces_are_lit_by_the_camlight_of_the_m(monkeypatch, spin_system, parameters):
    """camlight() and lighting('gouraud'): one local light at the position MATLAB gave it, Gouraud faces."""
    calls = _lit_calls(monkeypatch, spin_system, parameters)
    assert len(calls) == 2
    for call in calls:
        assert call['mode'] == 'gouraud'
        assert len(call['lights']) == 1
        assert call['lights'][0]['style'] == 'local'
        np.testing.assert_allclose(call['lights'][0]['position'], MATLAB_CAMLIGHT_POSITION, rtol=1e-12, atol=0)


def test_the_isosurfaces_are_red_opaque_and_edgeless(monkeypatch, spin_system, parameters):
    """set(p,'FaceColor','red','EdgeColor','none'), and no FaceAlpha, so 1, with the default material."""
    calls = _lit_calls(monkeypatch, spin_system, parameters)
    for call in calls:
        np.testing.assert_array_equal(call['colours'], [1.0, 0.0, 0.0])
        assert call['alpha'] == 1.0
        assert call['material'] is None
    panel = plt.gcf().axes[0]
    panel.figure.canvas.draw()
    assert len(panel.collections) == 2
    for collection in panel.collections:
        assert np.all(collection.get_facecolor()[:, 3] == 1.0)
        assert np.all(collection.get_linewidths() == 0)


def _label_sizes(panel) -> tuple:
    """The three axis labels' texts and sizes, and the sizes of each axis' tick labels, as a 3-D axes holds them."""
    axes_of_panel = (panel.xaxis, panel.yaxis, panel.zaxis)
    return (
        tuple((axis.label.get_text(), axis.label.get_fontsize()) for axis in axes_of_panel),
        tuple(tuple(sorted({label.get_fontsize() for label in axis.get_ticklabels()})) for axis in axes_of_panel),
    )


def test_the_three_d_panel_is_labelled_as_kxlabel_kylabel_and_kzlabel_label_it(spin_system, parameters):
    """kxlabel, kylabel and kzlabel of each axis' spin and the units: the .m's texts, and the helpers' sizes."""
    parameters = _distinct_sweeps(parameters)
    plt.figure()
    plot_3d(spin_system, _cube(), parameters, 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    panel = plt.gcf().axes[0]

    # A 3-D axes of a figure of its own, labelled by the three helpers with the same texts
    reference = plt.figure().add_subplot(projection='3d')
    kxlabel('13C lin. freq. / Hz', ax=reference)
    kylabel('15N lin. freq. / Hz', ax=reference)
    kzlabel('1H lin. freq. / Hz', ax=reference)

    assert isinstance(panel, Axes3D)
    assert (panel.get_xlabel(), panel.get_ylabel(), panel.get_zlabel()) == (
        '13C lin. freq. / Hz',
        '15N lin. freq. / Hz',
        '1H lin. freq. / Hz',
    )
    assert _label_sizes(panel) == _label_sizes(reference)


def _protein_cube() -> tuple:
    """A cube in ppm with three different spins, so that the projections carry the long labels of the examples."""
    spin_system = {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}}
    parameters = {
        'sweep': [2400.0, 3000.0, 7500.0],
        'spins': ['1H', '15N', '13C'],
        'offset': [4200.0, -7000.0, 24000.0],
        'npoints': [6, 6, 6],
        'zerofill': [6, 6, 6],
        'axis_units': 'ppm',
    }
    return spin_system, _cube(), parameters


def _projections_after_a_draw() -> list:
    """The three 2-D panels of plot_3d's figure in a new kfigure, drawn once."""
    spin_system, cube, parameters = _protein_cube()
    figure = kfigure()
    plot_3d(spin_system, cube, parameters, 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    figure.canvas.draw()
    return [panel for panel in figure.axes if (panel.name != '3d') and panel.get_xlabel()]


def test_no_projection_has_its_y_label_running_through_its_x_label():
    """Each projection's two axis labels lie clear of each other once the figure is drawn."""
    projections = _projections_after_a_draw()
    renderer = projections[0].get_figure().canvas.get_renderer()

    assert len(projections) == 3
    for panel in projections:
        x_label = panel.xaxis.label.get_window_extent(renderer)
        y_label = panel.yaxis.label.get_window_extent(renderer)
        assert not x_label.overlaps(y_label), panel.get_ylabel()


def test_each_projection_box_fills_its_grid_cell_as_matlabs_does():
    """Each projection's box is at least 0.55 of its grid cell's height; MATLAB's captures hold about 0.62 there."""
    projections = _projections_after_a_draw()
    figure = projections[0].get_figure()

    assert len(projections) == 3
    for panel in projections:
        cell = panel.get_subplotspec().get_topmost_subplotspec().get_position(figure)
        box = panel.get_window_extent()
        assert box.height / (cell.height * figure.bbox.height) >= 0.55, panel.get_ylabel()


def test_no_projection_colour_bar_has_tick_labels_running_into_each_other():
    """Colour bars over 1335 to 13346 would take matplotlib's 2500 steps, whose 10000 and 12500 overlap; once the
    figure is drawn, every bar's neighbouring tick labels lie clear of each other."""
    spin_system, cube, parameters = _protein_cube()
    figure = kfigure()
    plot_3d(spin_system, 40000.0 * cube + 400.0, parameters, 3, [0.02, 0.2, 0.02, 0.2], 2, 'positive')
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    bars = [panel._spintropy_colorbar for panel in figure.axes if getattr(panel, '_spintropy_colorbar', None)]

    assert len(bars) == 3
    for bar in bars:
        low, high = sorted(bar.ax.get_xlim())
        boxes = sorted(
            (
                tick.label1.get_window_extent(renderer)
                for tick in bar.ax.xaxis.get_major_ticks()
                if (low <= tick.get_loc() <= high) and tick.label1.get_text()
            ),
            key=lambda box: box.x0,
        )
        assert len(boxes) >= 2
        assert all(later.x0 >= earlier.x1 for earlier, later in zip(boxes, boxes[1:]))
