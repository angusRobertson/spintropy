"""Tests for src/spintropy/matlab/lit_patch.py.

MathWorks' property pages give the defaults of a surface's or a patch's reflectance (AmbientStrength 0.3,
DiffuseStrength 0.6, SpecularStrength 0.9, SpecularExponent 10, SpecularColorReflectance 1, BackFaceLighting
'reverselit'), of a light (Style 'infinite', Color white, its Position the direction the light comes from) and of an
axes (AmbientLightColor white), and say that a SpecularColorReflectance of 1 colours a highlight with the light's
colour alone. They give no formula. The one tested here was fitted to MATLAB R2025b's own exported figures of
spheres, a bowl seen inside and out, and a sphere beside an ellipsoid, under one light and two, with orthographic
and perspective cameras and an unequal data aspect ratio, and reproduced every face of them to one 8-bit level:

    factor = clip(ka*Ca + sum over lights of Lc*kd*max(0, N.L), 0, 1)
    colour = clip(factor*Cf + sum over lights of Lc*ks*max(0, R.V)^n*(sc + (1 - sc)*Cf), 0, 1)

where N is the face normal, turned towards the viewer where it points away, L points towards the light,
R = 2(N.L)N - L, and V points from the face to the camera. Each expected colour below is that formula worked by
hand, for a geometry whose normals, light directions and view directions are known exactly.

Coverage: SCOPE31-PARTIAL -- this pins the formula, the default material, the light styles, the turn of a normal
towards the viewer, the factor's clip, the view taken from the camera at each draw, the box coordinates of an
unequal box aspect, Gouraud's vertex mean, the grumble, and the order in which translucent faces are drawn: those
of one call sorted by depth among themselves, and the collections of two calls drawn one wholly over the other.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from spintropy.matlab.lit_patch import lit_patch  # noqa: E402

# A face colour with three different channels, so that the terms that scale with it are told apart
BASE = np.array([0.5, 0.2, 0.1])

# The default material
KA, KD, KS, EXPONENT = 0.3, 0.6, 0.9, 10


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _axes(box_aspect=(1, 1, 1), elev=90.0, azim=-90.0, persp=False):
    """A 3-D axes over the cube [-1, 1]^3, seen from the given direction."""
    figure = plt.figure()
    ax = figure.add_subplot(111, projection='3d')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_box_aspect(box_aspect)
    ax.view_init(elev=elev, azim=azim)
    if not persp:
        ax.set_proj_type('ortho')
    return ax


def _square(centre=(0.0, 0.0, 0.0), normal='z', half=0.1):
    """A small square about the centre, facing +z (or -z, wound the other way), as vertices and one face."""
    cx, cy, cz = centre
    corners = np.array(
        [[cx - half, cy - half, cz], [cx + half, cy - half, cz], [cx + half, cy + half, cz], [cx - half, cy + half, cz]]
    )
    face = [0, 1, 2, 3] if normal == 'z' else [3, 2, 1, 0]
    return corners, np.array([face])


def _drawn_colour(ax, collection) -> np.ndarray:
    """The face colour drawn last, RGBA."""
    ax.figure.canvas.draw()
    return collection.get_facecolor()[0]


def _expected(n_dot_ls, r_dot_vs, base=BASE, ka=KA, kd=KD, ks=KS, exponent=EXPONENT, sc=1.0):
    """The formula, by hand, for one face under white lights."""
    factor = min(1.0, ka + kd * sum(max(0.0, value) for value in n_dot_ls))
    highlight = sum(
        ks * max(0.0, r_dot_v) ** exponent if n_dot_l > 0 else 0.0 for n_dot_l, r_dot_v in zip(n_dot_ls, r_dot_vs)
    )
    return np.clip(factor * base + highlight * (sc + (1 - sc) * base), 0, 1)


def test_a_face_under_an_infinite_light_has_the_colour_of_the_formula():
    """Normal +z, light 30 degrees off it, viewer along +z: N.L = cos 30 and R.V = cos 30."""
    ax = _axes()
    vertices, faces = _square()
    angle = np.deg2rad(30)
    collection = lit_patch(ax, vertices, faces, BASE, 1.0, [{'position': [0, np.sin(angle), np.cos(angle)]}])
    expected = _expected([np.cos(angle)], [np.cos(angle)])
    np.testing.assert_allclose(_drawn_colour(ax, collection), [*expected, 1.0], rtol=0, atol=1e-12)


def test_a_face_turned_towards_the_light_is_brighter_than_one_turned_away():
    """One face under the light, and one whose normal (1, 0, 1) is square to it, lit by the ambient light alone."""
    ax = _axes()
    facing, faces = _square(centre=(-0.5, 0.0, 0.0))
    tilted = np.array([[0.4, -0.1, 0.1], [0.6, -0.1, -0.1], [0.6, 0.1, -0.1], [0.4, 0.1, 0.1]])
    light = [{'position': [-1.0, 0.0, 1.0]}]
    lit = lit_patch(ax, facing, faces, BASE, 1.0, light)
    dark = lit_patch(ax, tilted, faces, BASE, 1.0, light)
    bright_colour = _drawn_colour(ax, lit)[:3]
    dark_colour = _drawn_colour(ax, dark)[:3]
    assert np.all(bright_colour > dark_colour)
    np.testing.assert_allclose(dark_colour, KA * BASE, rtol=0, atol=1e-12)


def test_a_normal_that_points_away_from_the_viewer_is_turned_towards_it():
    """BackFaceLighting 'reverselit': a face wound the other way is lit as the same face wound towards the camera."""
    ax = _axes()
    vertices, towards = _square(normal='z')
    _, away = _square(normal='-z')
    light = [{'position': [0.3, 0.2, 1.0]}]
    front = lit_patch(ax, vertices, towards, BASE, 1.0, light)
    back = lit_patch(ax, vertices, away, BASE, 1.0, light)
    np.testing.assert_allclose(_drawn_colour(ax, back), _drawn_colour(ax, front), rtol=0, atol=1e-12)


def test_two_lights_add_their_terms_and_the_factor_stops_at_one():
    """Two lights each at N.L = 0.9: the factor 0.3 + 0.6*1.8 is clipped to 1 before it scales the face colour."""
    ax = _axes()
    vertices, faces = _square()
    side = np.sqrt(1 - 0.9**2)
    lights = [{'position': [side, 0.0, 0.9]}, {'position': [-side, 0.0, 0.9]}]
    collection = lit_patch(ax, vertices, faces, BASE, 1.0, lights, material={'specular_strength': 0.0})
    np.testing.assert_allclose(_drawn_colour(ax, collection)[:3], BASE, rtol=0, atol=1e-12)


def test_a_highlight_takes_the_lights_colour_or_the_faces():
    """SpecularColorReflectance 1 colours a highlight with the light alone; 0 with the face's colour too."""
    ax = _axes()
    vertices, faces = _square()
    light = [{'position': [0.0, 0.0, 1.0], 'colour': [1.0, 0.5, 0.25]}]
    white = lit_patch(ax, vertices, faces, BASE, 1.0, light)
    tinted = lit_patch(ax, vertices, faces, BASE, 1.0, light, material={'specular_colour_reflectance': 0.0})
    light_colour = np.array([1.0, 0.5, 0.25])
    factor = np.minimum(1.0, KA + KD * light_colour)
    np.testing.assert_allclose(
        _drawn_colour(ax, white)[:3], np.clip(factor * BASE + KS * light_colour, 0, 1), atol=1e-12
    )
    np.testing.assert_allclose(
        _drawn_colour(ax, tinted)[:3], np.clip(factor * BASE + KS * light_colour * BASE, 0, 1), atol=1e-12
    )


def test_the_view_is_the_cameras_when_the_figure_is_drawn():
    """A highlight from a light along +z: seen from above it is full, seen from 30 degrees up R.V is 0.5."""
    ax = _axes(elev=90.0)
    vertices, faces = _square()
    collection = lit_patch(ax, vertices, faces, BASE, 1.0, [{'position': [0.0, 0.0, 1.0]}])
    np.testing.assert_allclose(_drawn_colour(ax, collection)[:3], _expected([1.0], [1.0]), atol=1e-12)
    ax.view_init(elev=30.0, azim=-60.0)
    np.testing.assert_allclose(_drawn_colour(ax, collection)[:3], _expected([1.0], [0.5]), atol=1e-12)


def _look_from(ax, eye) -> None:
    """Put a perspective camera's eye at a point in data units, the box centre in view."""
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    offset = ((np.asarray(eye, dtype=float) - limits[:, 0]) / np.ptp(limits, axis=1) - 0.5) * ax.get_box_aspect()
    ax.view_init(
        elev=np.degrees(np.arctan2(offset[2], np.hypot(offset[0], offset[1]))),
        azim=np.degrees(np.arctan2(offset[1], offset[0])),
    )
    ax.set_proj_type('persp', focal_length=np.linalg.norm(offset) / 10)


def test_a_perspective_view_runs_from_the_face_to_the_eye():
    """Eye at (0, 3, 4), face at (0, -1, 0) facing +z, light along +z: V is (0, 1, 1)/sqrt(2), not (0, 0.6, 0.8)."""
    ax = _axes(persp=True)
    vertices, faces = _square(centre=(0.0, -1.0, 0.0), half=0.01)
    collection = lit_patch(ax, vertices, faces, BASE, 1.0, [{'position': [0.0, 0.0, 1.0]}])
    _look_from(ax, [0.0, 3.0, 4.0])
    np.testing.assert_allclose(_drawn_colour(ax, collection)[:3], _expected([1.0], [1 / np.sqrt(2)]), atol=1e-12)


def test_a_local_light_shines_from_its_position_on_each_face():
    """A point light at (0, 1, 1) over a face at the origin facing +z: N.L = 1/sqrt(2); seen from above, so is R.V."""
    ax = _axes()
    vertices, faces = _square(half=0.001)
    collection = lit_patch(ax, vertices, faces, BASE, 1.0, [{'position': [0.0, 1.0, 1.0], 'style': 'local'}])
    expected = _expected([1 / np.sqrt(2)], [1 / np.sqrt(2)])
    np.testing.assert_allclose(_drawn_colour(ax, collection)[:3], expected, atol=1e-6)


def test_an_unequal_box_aspect_takes_the_light_into_box_coordinates():
    """Box aspect (1, 1, 2) over equal spans: the infinite light from (1, 0, 1) shines from (2, 0, 1) in the box."""
    ax = _axes(box_aspect=(1, 1, 2))
    vertices, faces = _square()
    collection = lit_patch(ax, vertices, faces, BASE, 1.0, [{'position': [1.0, 0.0, 1.0]}])
    towards = np.array([2.0, 0.0, 1.0]) / np.sqrt(5)
    reflected = 2 * towards[2] * np.array([0.0, 0.0, 1.0]) - towards
    np.testing.assert_allclose(_drawn_colour(ax, collection)[:3], _expected([towards[2]], [reflected[2]]), atol=1e-12)


def test_gouraud_gives_a_face_the_mean_of_its_vertices_colours():
    """A roof of four triangles folded along x = 0: a vertex's normal is the sum of its faces' unit normals."""
    ax = _axes()
    slope = 0.5
    vertices = np.array(
        [[-0.5, -0.5, 0.25], [0.0, -0.5, 0.0], [0.0, 0.5, 0.0], [-0.5, 0.5, 0.25], [0.5, -0.5, 0.25], [0.5, 0.5, 0.25]]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]])
    light = np.array([0.2, 0.3, 1.0]) / np.linalg.norm([0.2, 0.3, 1.0])
    collection = lit_patch(ax, vertices, faces, BASE, 1.0, [{'position': light}], 'gouraud')

    # The two halves' unit normals, and each vertex's: vertex 1 is in one left face and two right ones, vertex 2 in two
    # left faces and one right one
    left = np.array([slope, 0.0, 1.0]) / np.hypot(slope, 1.0)
    right = np.array([-slope, 0.0, 1.0]) / np.hypot(slope, 1.0)
    normals = [left, left + 2 * right, 2 * left + right, left, right, right]
    normals = [normal / np.linalg.norm(normal) for normal in normals]

    # Each vertex lit as a flat face with its normal would be, the viewer straight above
    def lit(normal):
        n_dot_l = normal @ light
        return _expected([n_dot_l], [(2 * n_dot_l * normal - light) @ np.array([0.0, 0.0, 1.0])])

    expected = [np.mean([lit(normals[k]) for k in face], axis=0) for face in faces]
    ax.figure.canvas.draw()
    drawn = collection.get_facecolor()[:, :3]
    assert len(drawn) == 4
    for colour in expected:
        assert np.min(np.max(np.abs(drawn - colour), axis=1)) < 1e-12


def test_a_vertex_that_no_face_uses_may_be_nan():
    """An isosurface's vertices can hold a NaN that no face drawn uses; only the vertices the faces use are read."""
    ax = _axes()
    vertices, faces = _square()
    vertices = np.vstack([vertices, [np.nan, np.nan, np.nan]])
    collection = lit_patch(ax, vertices, faces, BASE, 1.0, [{'position': [0.0, 0.0, 1.0]}], 'gouraud')
    np.testing.assert_allclose(_drawn_colour(ax, collection)[:3], _expected([1.0], [1.0]), atol=1e-12)


def test_with_no_light_the_faces_keep_their_colours():
    """With no light object in the axes a surface shows its own colours, as if lighting were off."""
    ax = _axes()
    vertices, faces = _square()
    collection = lit_patch(ax, vertices, faces, BASE, 0.25, [])
    np.testing.assert_allclose(_drawn_colour(ax, collection), [*BASE, 0.25], atol=1e-15)


def test_the_patch_is_an_edgeless_collection_in_the_axes_and_its_data_limits():
    """One Poly3DCollection added to the axes, no face stroked, the vertices inside the axes' data box."""
    figure = plt.figure()
    ax = figure.add_subplot(111, projection='3d')
    vertices, faces = _square(centre=(3.0, -2.0, 5.0))
    collection = lit_patch(ax, vertices, faces, BASE, 0.5, [{'position': [0, 0, 1]}])
    assert isinstance(collection, Poly3DCollection)
    assert collection in ax.collections
    assert np.all(collection.get_linewidths() == 0)
    assert ax.xy_dataLim.x0 <= 2.9 and ax.xy_dataLim.x1 >= 3.1
    assert ax.zz_dataLim.x1 >= 5.0
    assert _drawn_colour(ax, collection)[3] == 0.5


def _pixel(ax, point) -> np.ndarray:
    """The RGB colour drawn at a point of the data, in 8-bit levels: the median of the 5 x 5 pixels about it."""
    ax.figure.canvas.draw()
    image = np.asarray(ax.figure.canvas.buffer_rgba())[:, :, :3].astype(float)
    x, y, _ = proj3d.proj_transform(*(np.array([value], dtype=float) for value in point), ax.M)
    column, height = ax.transData.transform([[x[0], y[0]]])[0]
    row = int(image.shape[0] - height)
    return np.median(image[row - 2 : row + 3, int(column) - 2 : int(column) + 3].reshape(-1, 3), axis=0)


def test_one_call_sorts_its_faces_together_and_two_calls_are_drawn_one_over_the_other():
    """Two translucent surfaces seen from above, each a left strip and a right strip: red is in front on the left,
    blue on the right.

    Drawn by one call, every face is sorted by depth with every other, so each half shows its front surface over the
    other. Drawn by two calls, the two collections are ordered as wholes, by each one's nearest vertex: red's, at
    z = 0.5, is nearer the camera than blue's, at z = 0.45, so red is drawn over blue on both halves.
    """
    strips = np.array(
        [[-0.9, -0.9], [-0.1, -0.9], [-0.1, 0.9], [-0.9, 0.9], [0.1, -0.9], [0.9, -0.9], [0.9, 0.9], [0.1, 0.9]]
    )
    faces = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    red = np.column_stack([strips, [0.5] * 4 + [-0.4] * 4])
    blue = np.column_stack([strips, [-0.5] * 4 + [0.45] * 4])
    red_over_blue = 255 * np.array([0.75, 0.25, 0.5])
    blue_over_red = 255 * np.array([0.5, 0.25, 0.75])
    left, right = (-0.5, 0.0, 0.0), (0.5, 0.0, 0.0)

    # One call: the faces of both surfaces in one collection, red's two then blue's two
    ax = _axes()
    ax.set_axis_off()
    colours = np.repeat([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], 2, axis=0)
    lit_patch(ax, np.vstack([red, blue]), np.vstack([faces, faces + 8]), colours, 0.5, [])
    np.testing.assert_allclose(_pixel(ax, left), red_over_blue, atol=2)
    np.testing.assert_allclose(_pixel(ax, right), blue_over_red, atol=2)

    # Two calls, blue's after red's: a collection for each surface, red's drawn over blue's on both halves
    ax = _axes()
    ax.set_axis_off()
    lit_patch(ax, red, faces, [1.0, 0.0, 0.0], 0.5, [])
    lit_patch(ax, blue, faces, [0.0, 0.0, 1.0], 0.5, [])
    assert len(ax.collections) == 2
    np.testing.assert_allclose(_pixel(ax, left), red_over_blue, atol=2)
    np.testing.assert_allclose(_pixel(ax, right), red_over_blue, atol=2)


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'ax': 'axes2d'}, 'ax must be a matplotlib 3D axes'),
        ({'vertices': np.zeros((4, 2))}, 'vertices must be an N x 3 array'),
        ({'faces': np.array([[0, 1]])}, 'faces must be an M x K array'),
        ({'faces': np.array([[0.0, 1.0, 2.0]])}, 'faces must hold integer'),
        ({'faces': np.array([[0, 1, 4]])}, 'faces must index rows of vertices'),
        ({'vertices': np.array([[np.nan, 0, 0], [1, 0, 0], [0, 1, 0]])}, 'must be finite'),
        ({'face_colours': [0.5, 0.5]}, 'face_colours must be an RGB triplet'),
        ({'face_colours': [1.5, 0.0, 0.0]}, 'face_colours must lie in'),
        ({'face_alpha': 1.5}, 'face_alpha must lie in'),
        ({'face_alpha': True}, 'face_alpha must be a real number'),
        ({'lights': {'position': [0, 0, 1]}}, 'lights must be a list'),
        ({'lights': [{'direction': [0, 0, 1]}]}, "'position' key"),
        ({'lights': [{'position': [0, 0, 1], 'kind': 'local'}]}, "a light's keys"),
        ({'lights': [{'position': [0, 0, 1], 'style': 'spot'}]}, "a light's style"),
        ({'lights': [{'position': [0, 0, 0]}]}, 'must not be the origin'),
        ({'lights': [{'position': [0, 0, 1], 'colour': [2, 0, 0]}]}, "a light's colour"),
        ({'face_lighting': 'phong'}, "face_lighting must be 'flat' or 'gouraud'"),
        ({'material': {'shininess': 3}}, 'material has unknown keys'),
        ({'material': {'specular_exponent': 0.5}}, 'specular_exponent must be at least 1'),
        ({'material': {'diffuse_strength': 1.2}}, 'diffuse_strength must lie in'),
    ],
)
def test_the_grumble_refuses_what_cannot_be_drawn(change, message):
    """Each argument is checked before anything is drawn."""
    figure = plt.figure()
    arguments = {
        'ax': figure.add_subplot(111, projection='3d'),
        'vertices': np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
        'faces': np.array([[0, 1, 2]]),
        'face_colours': [0.5, 0.5, 0.5],
        'face_alpha': 1.0,
        'lights': [{'position': [0, 0, 1]}],
        'face_lighting': 'flat',
        'material': None,
    }
    arguments.update(change)
    if arguments['ax'] == 'axes2d':
        arguments['ax'] = figure.add_subplot(122)
    with pytest.raises(ValueError, match=message):
        lit_patch(**arguments)
