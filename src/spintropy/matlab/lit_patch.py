"""
Draws a patch, polygons given by their vertices and faces, into a 3-D
axes, and lights it as MATLAB lights a patch or a surface under light
objects. Every face takes one colour, which is worked out again each
time the figure is drawn, from the camera the axes holds then. The
faces of one call form one collection and are sorted by depth among
themselves; matplotlib draws the collections of two calls one wholly
over the other, in the order of each one's nearest vertex. Syntax:

    collection = lit_patch(ax, vertices, faces, face_colours, face_alpha,
                           lights, face_lighting, material)

Parameters:

    ax            - a matplotlib 3-D axes to draw into

    vertices      - an N x 3 array of vertex coordinates, in data units

    faces         - an M x K array of 0-based indices into vertices, one
                    polygon of K vertices to a row, K at least 3

    face_colours  - the colour of each face before it is lit, an M x 3
                    array of RGB values or a single RGB triplet for every
                    face, each value in [0, 1]

    face_alpha    - the opacity of every face, a number in [0, 1]

    lights        - a list of lights, each a dict with the key 'position',
                    a three-element vector in data units, and optionally
                    'style', 'infinite' (the default; the light shines in
                    parallel rays from the direction of position) or
                    'local' (a point source at position), and 'colour',
                    an RGB triplet (white by default); with no light, the
                    faces keep their colours unlit

    face_lighting - 'flat' (the default), each face lit from its normal,
                    or 'gouraud', each face given the mean of the colours
                    lit at its vertices, from the vertex normals

    material      - None for the default reflectance, or a dict with any
                    of 'ambient_strength' (0.3), 'diffuse_strength' (0.6),
                    'specular_strength' (0.9), 'specular_exponent' (10),
                    'specular_colour_reflectance' (1) and
                    'ambient_light_colour' ([1, 1, 1])

Outputs:

    collection    - the Poly3DCollection added to the axes

The colour of a face whose colour unlit is Cf is

    factor = clip(ka*Ca + sum over lights of Lc*kd*max(0, N.L), 0, 1)

    colour = clip(factor*Cf + sum over lights of
                  Lc*ks*max(0, R.V)^n*(sc + (1 - sc)*Cf), 0, 1)

where ka, kd, ks, n and sc are the material's ambient, diffuse and
specular strengths, specular exponent and specular colour reflectance,
Ca is the ambient light colour, Lc a light's colour, N the face's unit
normal, L the unit vector towards a light, R = 2(N.L)N - L the light's
reflection, and V the unit vector from the face's centroid towards the
camera, or along the line of sight when the projection is orthographic.
N is turned to face the camera where N.V < 0, and a light with N.L <= 0
adds no highlight. The vectors are taken in the axes' box coordinates,
where each axis is scaled by its box aspect over its span: positions are
scaled so, while normals and an infinite light's direction are divided
by the same factors. A Gouraud face takes the mean of the colours at its
vertices, each lit from the vertex normal, the sum of the unit normals of
the faces that share the vertex.

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://www.mathworks.com/help/matlab/visualize/lighting-overview.html

"""

from __future__ import annotations

from typing import Any

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# The default material and ambient light
_DEFAULT_MATERIAL: dict[str, Any] = {
    'ambient_strength': 0.3,
    'diffuse_strength': 0.6,
    'specular_strength': 0.9,
    'specular_exponent': 10.0,
    'specular_colour_reflectance': 1.0,
    'ambient_light_colour': (1.0, 1.0, 1.0),
}


def lit_patch(
    ax: Any,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_colours: np.ndarray | list | tuple,
    face_alpha: int | float | np.integer | np.floating,
    lights: list[dict],
    face_lighting: str = 'flat',
    material: dict | None = None,
) -> Poly3DCollection:
    """Draw polygons into a 3-D axes, each face lit from the axes' camera at every draw.

    Parameters
    ----------
    ax : matplotlib 3-D axes
        The axes to draw into.
    vertices : numpy.ndarray
        N x 3 vertex coordinates, in data units.
    faces : numpy.ndarray
        M x K 0-based vertex indices, one polygon to a row.
    face_colours : array_like
        M x 3 RGB colours, or one RGB triplet, before lighting.
    face_alpha : float
        Opacity of every face, in [0, 1].
    lights : list of dict
        Each with 'position', and optionally 'style' and 'colour'.
    face_lighting : str, optional
        'flat' or 'gouraud'.
    material : dict or None, optional
        Reflectance values that replace the defaults.

    Returns
    -------
    collection : Poly3DCollection
        The polygons, added to the axes.
    """

    # Check consistency
    _grumble(ax, vertices, faces, face_colours, face_alpha, lights, face_lighting, material)

    # The reflectance: the defaults, and the caller's values over them
    reflectance = dict(_DEFAULT_MATERIAL)
    reflectance.update({} if material is None else material)

    # Each light's position, style and colour, the style infinite and the colour white unless given
    # DIV: 320be252124a317cc74c86
    light_list = [
        (
            np.asarray(light['position'], dtype=float),
            light.get('style', 'infinite'),
            np.asarray(light.get('colour', (1.0, 1.0, 1.0)), dtype=float),
        )
        for light in lights
    ]

    # The polygons, and the colour of each face before lighting
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    base = np.broadcast_to(np.asarray(face_colours, dtype=float), (faces.shape[0], 3)).copy()

    # The collection, edgeless, added to the axes and to its data limits
    # DIV: f20f10e80afb80b5b9b0dd
    collection = _LitPolygons(vertices, faces, base, float(face_alpha), light_list, face_lighting, reflectance)
    ax.add_collection3d(collection)

    return collection


class _LitPolygons(Poly3DCollection):
    """Polygons whose face colours are lit again, from the axes' camera, each time they are projected."""

    # The callback by which matplotlib marks a figure for redrawing, held aside while a draw sets the colours
    stale_callback: Any

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        base: np.ndarray,
        alpha: float,
        lights: list[tuple],
        face_lighting: str,
        reflectance: dict[str, Any],
    ) -> None:
        # The polygons, drawn with no edge, and what lighting them needs
        super().__init__(vertices[faces], linewidths=0.0, edgecolors='none')
        self._lit_vertices = vertices
        self._lit_faces = faces
        self._lit_base = base
        self._lit_alpha = alpha
        self._lit_lights = lights
        self._lit_mode = face_lighting
        self._lit_reflectance = reflectance

        # The colours unlit until the first projection lights them
        self.set_facecolor(np.column_stack([base, np.full(len(base), alpha)]))

    def do_3d_projection(self) -> float:
        # The faces lit from where the camera now is
        colours = _lit_colours(
            self.axes,
            self._lit_vertices,
            self._lit_faces,
            self._lit_base,
            self._lit_lights,
            self._lit_mode,
            self._lit_reflectance,
        )

        # The colours set without marking the figure for another draw, since this one draws them
        callback = self.stale_callback
        self.stale_callback = None
        try:
            self.set_facecolor(np.column_stack([colours, np.full(len(colours), self._lit_alpha)]))
        finally:
            self.stale_callback = callback

        # The projection and the depth order, as for any polygons
        return super().do_3d_projection()


def _lit_colours(
    ax: Any,
    vertices: np.ndarray,
    faces: np.ndarray,
    base: np.ndarray,
    lights: list[tuple],
    face_lighting: str,
    reflectance: dict[str, Any],
) -> np.ndarray:
    """The RGB colour of every face, lit from the axes' present camera."""

    # With no light, the faces keep their colours
    if not lights:
        return base

    # Box coordinates: each axis scaled by its box aspect over its span
    spans = np.abs([np.diff(ax.get_xlim3d())[0], np.diff(ax.get_ylim3d())[0], np.diff(ax.get_zlim3d())[0]])
    scale = np.asarray(ax.get_box_aspect(), dtype=float) / spans

    # The camera, in data coordinates: the point at which the projection's x, y and w all vanish
    projection = np.asarray(ax.M if ax.M is not None else ax.get_proj())
    _, _, right_vectors = np.linalg.svd(projection[[0, 1, 3], :])
    camera = right_vectors[-1]
    orthographic = abs(camera[3]) <= 1e-12 * np.linalg.norm(camera[:3])

    # For an orthographic projection, the line of sight, signed towards the viewer, whose depth is smaller
    # DIV: f77bb0c324ef46fc470135
    if orthographic:
        sight = camera[:3] * scale
        if projection[2, :3] @ camera[:3] > 0:
            sight = -sight
        eye = None
    else:
        sight = None
        eye = camera[:3] / camera[3] * scale

    # The unit normal of each face by Newell's method, in data coordinates
    corners = vertices[faces]
    face_normals = _unit(0.5 * np.sum(np.cross(corners, np.roll(corners, -1, axis=1)), axis=1))

    # Flat: every face lit at its centroid, from its own normal taken into box coordinates
    if face_lighting == 'flat':
        return _reflect(
            _unit(face_normals / scale), corners.mean(axis=1) * scale, base, eye, sight, lights, scale, reflectance
        )

    # Gouraud: every vertex lit from the sum of its faces' unit normals, and every face the mean of its vertices
    # DIV: dea7f82100963cbf09bf7d
    vertex_normals = np.zeros_like(vertices)
    vertex_base = np.zeros_like(vertices)
    vertex_count = np.zeros(len(vertices))
    for corner in range(faces.shape[1]):
        np.add.at(vertex_normals, faces[:, corner], face_normals)
        np.add.at(vertex_base, faces[:, corner], base)
        np.add.at(vertex_count, faces[:, corner], 1.0)
    vertex_base = vertex_base / np.maximum(vertex_count, 1.0)[:, None]
    vertex_colours = _reflect(
        _unit(vertex_normals / scale), vertices * scale, vertex_base, eye, sight, lights, scale, reflectance
    )
    return vertex_colours[faces].mean(axis=1)


def _reflect(
    normals: np.ndarray,
    points: np.ndarray,
    base: np.ndarray,
    eye: np.ndarray | None,
    sight: np.ndarray | None,
    lights: list[tuple],
    scale: np.ndarray,
    reflectance: dict[str, Any],
) -> np.ndarray:
    """The lit colour at each point, from its unit normal, in box coordinates."""

    # The direction towards the viewer at each point
    if eye is not None:
        view = _unit(eye - points)
    else:
        view = np.broadcast_to(_unit(np.asarray(sight)), points.shape)

    # A normal that points away from the viewer is turned towards it
    normals = np.where((np.sum(normals * view, axis=1) < 0)[:, None], -normals, normals)

    # The ambient light, then each light's diffuse reflection and highlight
    factor = np.broadcast_to(
        reflectance['ambient_strength'] * np.asarray(reflectance['ambient_light_colour'], dtype=float), base.shape
    ).copy()
    highlight = np.zeros_like(base)
    tint = reflectance['specular_colour_reflectance'] + (1.0 - reflectance['specular_colour_reflectance']) * base
    for position, style, colour in lights:
        # The direction towards the light
        if style == 'infinite':
            towards = np.broadcast_to(_unit(position / scale), points.shape)
        else:
            towards = _unit(position * scale - points)

        # The diffuse reflection, and the highlight of a light the normal faces
        n_dot_l = np.sum(normals * towards, axis=1)
        reflected = 2.0 * n_dot_l[:, None] * normals - towards
        r_dot_v = np.maximum(0.0, np.sum(reflected * view, axis=1))
        specular = np.where(n_dot_l > 0, r_dot_v ** reflectance['specular_exponent'], 0.0)
        factor += colour * reflectance['diffuse_strength'] * np.maximum(0.0, n_dot_l)[:, None]
        highlight += colour * reflectance['specular_strength'] * specular[:, None] * tint

    # The ambient and diffuse factor at most one, then the face colour, and the whole in range
    return np.clip(np.clip(factor, 0.0, 1.0) * base + highlight, 0.0, 1.0)


def _unit(vectors: np.ndarray) -> np.ndarray:
    """Each row scaled to unit length; a row of zeros stays zero."""
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0)


def _grumble(
    ax: Any,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_colours: np.ndarray | list | tuple,
    face_alpha: int | float | np.integer | np.floating,
    lights: list[dict],
    face_lighting: str,
    material: dict | None,
) -> None:
    """Consistency enforcement."""

    # The axes must be three-dimensional
    if getattr(ax, 'name', None) != '3d':
        raise ValueError('ax must be a matplotlib 3D axes.')

    # Vertices: an N x 3 real array
    vertex_array = np.asarray(vertices)
    if (
        vertex_array.ndim != 2
        or vertex_array.shape[1] != 3
        or vertex_array.shape[0] < 1
        or not np.issubdtype(vertex_array.dtype, np.number)
        or np.iscomplexobj(vertex_array)
    ):
        raise ValueError('vertices must be an N x 3 array of real numbers.')

    # Faces: an M x K integer array of valid indices, M at least 1 and K at least 3
    face_array = np.asarray(faces)
    if face_array.ndim != 2 or face_array.shape[0] < 1 or face_array.shape[1] < 3:
        raise ValueError('faces must be an M x K array with M >= 1 and K >= 3.')
    if not np.issubdtype(face_array.dtype, np.integer):
        raise ValueError('faces must hold integer vertex indices.')
    if np.any(face_array < 0) or np.any(face_array >= vertex_array.shape[0]):
        raise ValueError('faces must index rows of vertices, counting from 0.')

    # The vertices that faces use must be finite
    if not np.all(np.isfinite(vertex_array[face_array])):
        raise ValueError('the vertices that faces use must be finite.')

    # Face colours: one RGB triplet, or one for each face, in [0, 1]
    colour_array = np.asarray(face_colours)
    if colour_array.shape not in ((3,), (face_array.shape[0], 3)):
        raise ValueError('face_colours must be an RGB triplet or an M x 3 array, one row for each face.')
    if not np.issubdtype(colour_array.dtype, np.number) or np.iscomplexobj(colour_array):
        raise ValueError('face_colours must hold real numbers.')
    if np.any(~np.isfinite(colour_array)) or np.any(colour_array < 0) or np.any(colour_array > 1):
        raise ValueError('face_colours must lie in [0, 1].')

    # Face alpha: a real number in [0, 1]
    if isinstance(face_alpha, (bool, np.bool_)) or not isinstance(face_alpha, (int, float, np.integer, np.floating)):
        raise ValueError('face_alpha must be a real number.')
    if not (0 <= face_alpha <= 1):
        raise ValueError('face_alpha must lie in [0, 1].')

    # Lights: a list of dicts, each with a finite position, a known style and a colour in [0, 1]
    if not isinstance(lights, list):
        raise ValueError('lights must be a list of dicts.')
    for light in lights:
        if not isinstance(light, dict) or 'position' not in light:
            raise ValueError("each light must be a dict with a 'position' key.")
        if set(light) - {'position', 'style', 'colour'}:
            raise ValueError("a light's keys are 'position', 'style' and 'colour'.")
        position = np.asarray(light['position'])
        if (
            position.shape != (3,)
            or not np.issubdtype(position.dtype, np.number)
            or np.iscomplexobj(position)
            or not np.all(np.isfinite(position))
        ):
            raise ValueError("a light's position must be three finite real numbers.")
        style = light.get('style', 'infinite')
        if style not in ('infinite', 'local'):
            raise ValueError("a light's style must be 'infinite' or 'local'.")
        if style == 'infinite' and not np.any(position):
            raise ValueError("an infinite light's position must not be the origin, which gives it no direction.")
        colour = np.asarray(light.get('colour', (1.0, 1.0, 1.0)))
        if (
            colour.shape != (3,)
            or not np.issubdtype(colour.dtype, np.number)
            or np.iscomplexobj(colour)
            or np.any(~np.isfinite(colour))
            or np.any(colour < 0)
            or np.any(colour > 1)
        ):
            raise ValueError("a light's colour must be an RGB triplet in [0, 1].")

    # Face lighting: one of the two this function computes
    if face_lighting not in ('flat', 'gouraud'):
        raise ValueError("face_lighting must be 'flat' or 'gouraud'.")

    # Material: None, or a dict of known reflectance values in range
    if material is None:
        return
    if not isinstance(material, dict):
        raise ValueError('material must be a dict or None.')
    unknown = set(material) - set(_DEFAULT_MATERIAL)
    if unknown:
        raise ValueError(f'material has unknown keys: {sorted(unknown)}.')
    for key in ('ambient_strength', 'diffuse_strength', 'specular_strength', 'specular_colour_reflectance'):
        if key in material:
            value = material[key]
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f'material {key} must be a real number.')
            if not (0 <= value <= 1):
                raise ValueError(f'material {key} must lie in [0, 1].')
    if 'specular_exponent' in material:
        value = material['specular_exponent']
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError('material specular_exponent must be a real number.')
        if not (np.isfinite(value) and value >= 1):
            raise ValueError('material specular_exponent must be at least 1.')
    if 'ambient_light_colour' in material:
        colour = np.asarray(material['ambient_light_colour'])
        if (
            colour.shape != (3,)
            or not np.issubdtype(colour.dtype, np.number)
            or np.iscomplexobj(colour)
            or np.any(~np.isfinite(colour))
            or np.any(colour < 0)
            or np.any(colour > 1)
        ):
            raise ValueError('material ambient_light_colour must be an RGB triplet in [0, 1].')
