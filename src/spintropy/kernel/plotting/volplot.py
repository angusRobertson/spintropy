"""
Volumetric 3D plot function for scalar fields. Sign is mapped
into colour and amplitude into opacity. Separate scaling for
positive and negative values -- displaying the colour bar is
recommended. Syntax:

    volplot(data_cube, axis_ranges, clip_ranges)

Parameters:

    data_cube   - data cube with dimensions ordered
                  as [X, Y, Z], at least two points
                  along each dimension

    axis_ranges - six-element list giving axis extents
                  as [xmin, xmax, ymin, ymax, zmin, zmax]

    clip_ranges - (optional) the values, as a fraction
                  of the maximum in positive and nega-
                  tive directions, at which the values
                  should be clipped (this is useful for
                  steep functions).

Outputs:

    this function produces a figure

Translated from volplot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=volplot.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.interpolate import PchipInterpolator

from spintropy import bwr_cmap, kgrid, kxlabel, kylabel, kzlabel, num2str


def volplot(
    data_cube: np.ndarray,
    axis_ranges: list | None = None,
    clip_ranges: list | None = None,
    ax: plt.Axes | None = None,
) -> None:
    """
    Volumetric 3D plot for scalar fields. Sign is mapped into
    colour (blue negative, red positive) and amplitude into
    opacity.

    Parameters
    ----------
    data_cube : numpy.ndarray
        3D array of real numbers with dimensions ordered as
        [X, Y, Z], at least two points along each dimension.

    axis_ranges : list or array-like, optional
        Six-element list [xmin, xmax, ymin, ymax, zmin, zmax].
        Default is [-1, 1, -1, 1, -1, 1].

    clip_ranges : list or array-like, optional
        Two-element list [pos_clip, neg_clip] giving fractions
        of maximum at which to clip. Default is [1, 1].

    ax : matplotlib 3D axes or None, optional
        3D axes to draw on. If None, the current figure is cleared
        and drawn into.
    """

    # Default axis ranges
    if axis_ranges is None:
        axis_ranges = [-1, 1, -1, 1, -1, 1]

    # Set default clip ranges
    if clip_ranges is None:
        clip_ranges = [1, 1]

    # Check consistency
    _grumble(data_cube, axis_ranges, clip_ranges)

    # Work on a copy
    data_cube = data_cube.copy().astype(float)

    # Determine maximum and minimum values
    pos_vals = data_cube[data_cube > 0]
    neg_vals = data_cube[data_cube < 0]
    max_pos = np.max(pos_vals) if pos_vals.size > 0 else None
    min_neg = np.min(neg_vals) if neg_vals.size > 0 else None

    # Scale and clip positive values
    if max_pos is not None and max_pos > 0:
        # Scale the positive values
        data_cube[data_cube > 0] = data_cube[data_cube > 0] / max_pos
        print(f'Positive values divided by {num2str(max_pos)} to map them into [0,1].')

        # Clip the positive values
        if clip_ranges[0] < 1:
            data_cube[data_cube > clip_ranges[0]] = clip_ranges[0]
            data_cube[data_cube > 0] = data_cube[data_cube > 0] / clip_ranges[0]
            print(f'Positive values clipped at {num2str(clip_ranges[0])} and remapped into [0,1].')

    # Scale and clip negative values
    if min_neg is not None and min_neg < 0:
        # Scale the negative values
        data_cube[data_cube < 0] = -data_cube[data_cube < 0] / min_neg
        print(f'Negative values divided by {num2str(-min_neg)} to map them into [-1,0].')

        # Clip the negative values
        if clip_ranges[1] < 1:
            data_cube[data_cube < -clip_ranges[1]] = -clip_ranges[1]
            data_cube[data_cube < 0] = data_cube[data_cube < 0] / clip_ranges[1]
            print(f'Negative values clipped at {num2str(-clip_ranges[1])} and remapped into [-1,0].')

    # Permute dimensions to match meshgrid convention: [Z, Y, X]
    data_cube = np.transpose(data_cube, (2, 1, 0))

    # Determine cube dimensions
    nz, ny, nx = data_cube.shape
    xmin, xmax = axis_ranges[0], axis_ranges[1]
    ymin, ymax = axis_ranges[2], axis_ranges[3]
    zmin, zmax = axis_ranges[4], axis_ranges[5]

    # Clear the figure without the full reset that moves user-positioned windows
    if ax is None:
        fig = plt.gcf()
        fig.clf()
        ax = fig.add_subplot(111, projection='3d')

    # Values below 1/64 of the maximum are not drawn
    magnitude = np.abs(data_cube)
    retained = magnitude >= 1.0 / 64

    # Set blue -> white -> red colormap, its 255 colours spanning [-1, 1]
    colour_map = ListedColormap(bwr_cmap())
    face_colours = colour_map((data_cube + 1) / 2)

    # Reset the alpha map to its default, 64 values from 0 to 1, and interpolate it
    default_alpha = np.linspace(0, 1, 64)
    new_alpha = PchipInterpolator(np.arange(1, 65), default_alpha)(np.arange(1, 64.25, 0.25))

    # Scale and filter alpha map
    new_alpha = new_alpha / 5
    new_alpha[new_alpha < 0.01] = 0

    # Map the magnitudes linearly onto the alpha map, between the smallest and the largest drawn
    # DIV: 4e394bc2e8e7a08d324482
    alpha_index = np.full(data_cube.shape, len(new_alpha) - 1)
    if np.any(retained):
        alpha_lo = np.min(magnitude[retained])
        alpha_hi = np.max(magnitude[retained])
        if alpha_hi > alpha_lo:
            scaled_magnitude = (magnitude[retained] - alpha_lo) / (alpha_hi - alpha_lo) * len(new_alpha)
            alpha_index[retained] = np.clip(np.floor(scaled_magnitude), 0, len(new_alpha) - 1).astype(int)
    face_colours[..., 3] = np.where(retained, new_alpha[alpha_index], 0.0)

    # Plane coordinates along each axis
    x_lin = np.linspace(xmin, xmax, nx)
    y_lin = np.linspace(ymin, ymax, ny)
    z_lin = np.linspace(zmin, zmax, nz)

    # Draw planes parallel to the XY plane, faces only, with no edges
    for n in range(nz):
        if np.any(retained[n, :, :]):
            X, Y = np.meshgrid(x_lin, y_lin)
            Z = np.full_like(X, z_lin[n])
            # KEEP: bfa3487b4376a58cde7522
            ax.plot_surface(
                X,
                Y,
                Z,
                facecolors=face_colours[n, :, :],
                rstride=1,
                cstride=1,
                shade=False,
                antialiased=False,
                linewidth=0,
            )

    # Draw planes parallel to the XZ plane, faces only, with no edges
    for n in range(ny):
        if np.any(retained[:, n, :]):
            X, Z = np.meshgrid(x_lin, z_lin)
            Y = np.full_like(X, y_lin[n])
            # KEEP: bfa3487b4376a58cde7522
            ax.plot_surface(
                X,
                Y,
                Z,
                facecolors=face_colours[:, n, :],
                rstride=1,
                cstride=1,
                shade=False,
                antialiased=False,
                linewidth=0,
            )

    # Draw planes parallel to the YZ plane, faces only, with no edges
    for n in range(nx):
        if np.any(retained[:, :, n]):
            Y, Z = np.meshgrid(y_lin, z_lin)
            X = np.full_like(Y, x_lin[n])
            # KEEP: bfa3487b4376a58cde7522
            ax.plot_surface(
                X,
                Y,
                Z,
                facecolors=face_colours[:, :, n],
                rstride=1,
                cstride=1,
                shade=False,
                antialiased=False,
                linewidth=0,
            )

    # Axis extents do not depend on the plotted geometry
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_zlim(zmin, zmax)
    # KEEP: b80ff56e0d687862e2f50b
    ax.set_aspect('equal')

    # Camera at 5*[xmax ymax zmax], orbited by 15 degrees about the vertical through the empty axes' target
    # DIV: 068b58d3e423a8583e151e
    orbit_angle = np.deg2rad(15)
    orbit_pivot = np.array([0.5, 0.5])
    orbit_rotation = np.array([[np.cos(orbit_angle), -np.sin(orbit_angle)], [np.sin(orbit_angle), np.cos(orbit_angle)]])
    camera_start = 5 * np.array([xmax, ymax, zmax], dtype=float)
    camera_xy = orbit_pivot + orbit_rotation @ (camera_start[:2] - orbit_pivot)
    camera_position = np.array([camera_xy[0], camera_xy[1], camera_start[2]])

    # The camera looks at the centre of the axes box
    camera_target = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2])
    line_of_sight = camera_position - camera_target
    camera_elevation = np.degrees(np.arctan2(line_of_sight[2], np.hypot(line_of_sight[0], line_of_sight[1])))
    camera_azimuth = np.degrees(np.arctan2(line_of_sight[1], line_of_sight[0]))

    # The up vector the orbit leaves: +z made perpendicular to the sight line onto the empty axes' target
    orbit_target = np.array([0.5, 0.5, 0.5])
    orbit_sight = camera_position - orbit_target
    vertical = np.array([0.0, 0.0, 1.0])
    camera_up = vertical * (orbit_sight @ orbit_sight) - (vertical @ orbit_sight) * orbit_sight

    # Roll by that up vector's angle, from up towards right, on the screen of a camera that keeps +z up
    view_direction = -line_of_sight / np.linalg.norm(line_of_sight)
    upright_right = np.cross(view_direction, vertical)
    upright_up = np.cross(upright_right, view_direction)
    camera_roll = np.degrees(np.arctan2(camera_up @ upright_right, camera_up @ upright_up))
    ax.view_init(elev=camera_elevation, azim=camera_azimuth, roll=camera_roll)

    # Perspective, the eye as many box half-diagonals from the box centre as the camera is
    matplotlib_eye_distance = 10
    box_half_diagonal = np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]) / 2
    drawn_half_diagonal = np.linalg.norm(ax.get_box_aspect()) / 2
    camera_distance = np.linalg.norm(line_of_sight) / box_half_diagonal
    ax.set_proj_type('persp', focal_length=camera_distance * drawn_half_diagonal / matplotlib_eye_distance)

    # Final figure cosmetics: the box and the grid
    kgrid(ax)

    # Axis labels
    kxlabel('X', ax=ax)
    kylabel('Y', ax=ax)
    kzlabel('Z', ax=ax)


def _grumble(
    data_cube: np.ndarray,
    axis_ranges: list,
    clip_ranges: list,
) -> None:
    """Consistency enforcement for volplot inputs."""
    if not isinstance(axis_ranges, (list, tuple, np.ndarray)):
        raise ValueError('axis_ranges must be a real vector with six elements.')
    if len(axis_ranges) != 6:
        raise ValueError('axis_ranges must be a real vector with six elements.')
    if not all(np.isreal(v) for v in axis_ranges):
        raise ValueError('axis_ranges must be a real vector with six elements.')
    if axis_ranges[0] >= axis_ranges[1] or axis_ranges[2] >= axis_ranges[3] or axis_ranges[4] >= axis_ranges[5]:
        raise ValueError('ranges array should have xmin<xmax, ymin<ymax and zmin<zmax.')
    if (
        not isinstance(data_cube, np.ndarray)
        or not np.isreal(data_cube).all()
        or data_cube.ndim != 3
        or any(n < 2 for n in data_cube.shape)
    ):
        raise ValueError('data_cube must be a real 3D array with at least two points along each dimension.')
    if not isinstance(clip_ranges, (list, tuple, np.ndarray)):
        raise ValueError('clip_ranges must be a real vector with two elements.')
    if len(clip_ranges) != 2:
        raise ValueError('clip_ranges must be a real vector with two elements.')
    if any(c <= 0 for c in clip_ranges) or any(c > 1 for c in clip_ranges):
        raise ValueError('elements of clip_ranges must be from (0,1] interval.')
