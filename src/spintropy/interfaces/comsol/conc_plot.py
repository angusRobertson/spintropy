"""
2D microfluidic concentration plotting function. Uses mesh
tessellation information to plot concentrations as vertical
bars. This function should be called after mesh_plot() has
drawn the mesh. Syntax:

    ax = conc_plot(spin_system, conc, obs=None, ax=None)

Parameters:

    spin_system - Spinach spin system object containing
                  mesh and tessellation information

    conc        - concentrations as a 1-D array with
                  the same number of elements as the num-
                  ber of Voronoi cells; these will deter-
                  mine bar heights

    obs         - up to three observables as columns of
                  a matrix with the same number of rows
                  as conc; these will be normalised and
                  mapped into HSV colour space for each
                  Voronoi cell bar. Options:

                   one column:    [xy_phases]

                   two columns:   [xy_phases xy_amps]

                   three columns: [xy_phases xy_amps z]

    ax          - optional matplotlib 3D axes to draw on;
                  defaults to the current axes, which is
                  replaced by a 3D axes if it is not one

Outputs:

    ax          - the 3D axes the bars were drawn into;
                  the function updates a figure created
                  by mesh_plot()

Translated from conc_plot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=conc_plot.m

"""

from __future__ import annotations


import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _grumble(spin_system: dict, conc: np.ndarray, obs: np.ndarray | None) -> None:
    """Consistency enforcement."""
    if 'mesh' not in spin_system:
        raise ValueError('mesh information is missing from the spin_system structure.')
    if 'vor' not in spin_system['mesh']:
        raise ValueError('Voronoi tessellation information is missing from spin_system.mesh structure.')
    if (
        'zext' not in spin_system['mesh']
        or not np.issubdtype(np.asarray(spin_system['mesh']['zext']).dtype, np.number)
        or not np.isrealobj(spin_system['mesh']['zext'])
        or np.size(spin_system['mesh']['zext']) != 2
        or not np.all(np.isfinite(spin_system['mesh']['zext']))
    ):
        raise ValueError('spin_system.mesh.zext must be a finite real two-element vector.')
    if (
        'ncells' not in spin_system['mesh']['vor']
        or 'cells' not in spin_system['mesh']['vor']
        or 'vertices' not in spin_system['mesh']['vor']
        or 'max_cell_size' not in spin_system['mesh']['vor']
    ):
        raise ValueError('Voronoi tessellation information is incomplete.')
    conc = np.asarray(conc)
    if (
        not np.issubdtype(conc.dtype, np.number)
        or not np.isrealobj(conc)
        or conc.ndim != 1
        or not np.all(np.isfinite(conc))
        or len(conc) != spin_system['mesh']['vor']['ncells']
    ):
        raise ValueError('conc must be a finite real 1-D array with one value per Voronoi cell.')

    # Only a supplied observable set is checked
    if obs is not None:
        obs = np.asarray(obs)
        nrows = obs.shape[0] if obs.ndim > 0 else 1
        ncols = obs.shape[1] if obs.ndim > 1 else 1
        if (
            not np.issubdtype(obs.dtype, np.number)
            or not np.isrealobj(obs)
            or not np.all(np.isfinite(obs))
            or nrows != spin_system['mesh']['vor']['ncells']
            or ncols < 1
            or ncols > 3
        ):
            raise ValueError('obs must have one, two, or three real columns and one row per Voronoi cell.')


def conc_plot(
    spin_system: dict, conc: np.ndarray, obs: np.ndarray | None = None, ax: plt.Axes | None = None
) -> plt.Axes:
    """Plot concentrations as 3D bars on the mesh Voronoi tessellation.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object containing mesh and
        tessellation information.
    conc : np.ndarray
        Concentrations as a 1-D array with one value per
        Voronoi cell; these determine bar heights.
    obs : np.ndarray or None
        Up to three observables as columns of a matrix with the
        same number of rows as conc. Mapped into HSV colour space:
          1 column:  [xy_phases]
          2 columns: [xy_phases, xy_amps]
          3 columns: [xy_phases, xy_amps, z]
    ax : matplotlib axes or None
        3D axes to draw on. If None, a new figure is created.

    Returns
    -------
    ax : matplotlib axes
        The axes with the drawn concentration bars.
    """

    # Check consistency
    _grumble(spin_system, conc, obs)

    conc = np.asarray(conc, dtype=float)
    mesh = spin_system['mesh']
    ncells = mesh['vor']['ncells']

    # Decide the colours
    if obs is None:
        # Neutral grey if no observables supplied
        RGB = 0.5 * np.ones((ncells, 3))
    else:
        obs = np.asarray(obs, dtype=float)
        if obs.ndim == 1:
            obs = obs.reshape(-1, 1)
        if obs.shape[1] == 1:
            # One observable: assume phase and map into middle hues
            H = (np.mod(obs[:, 0], 2 * np.pi)) / (2 * np.pi)
            S = 0.75 * np.ones(ncells)
            V = 0.50 * np.ones(ncells)
        elif obs.shape[1] == 2:
            # Two observables: phase + amplitude mapped into HS
            amp_peak = np.max(obs[:, 1])

            # All-zero amplitude column maps to zero saturation
            if amp_peak == 0:
                amp_sat = np.zeros(obs.shape[0])
            else:
                amp_sat = obs[:, 1] / amp_peak
            H = (np.mod(obs[:, 0], 2 * np.pi)) / (2 * np.pi)
            S = amp_sat
            V = 0.50 * np.ones(ncells)
        elif obs.shape[1] == 3:
            # Three observables: phase + amplitude + Z mapped into HSV
            amp_peak = np.max(obs[:, 1])
            z_range = np.max(obs[:, 2]) - np.min(obs[:, 2])

            # All-zero amplitude column maps to zero saturation
            if amp_peak == 0:
                amp_sat = np.zeros(obs.shape[0])
            else:
                amp_sat = obs[:, 1] / amp_peak

            # Constant longitudinal observable maps to full value throughout
            if z_range == 0:
                z_val = np.ones(obs.shape[0])
            else:
                z_val = (obs[:, 2] - np.min(obs[:, 2])) / z_range
            H = (np.mod(obs[:, 0], 2 * np.pi)) / (2 * np.pi)
            S = amp_sat
            V = z_val
        else:
            raise ValueError('incorrect number of colour mapped observables.')

        # Hue sector and position within it, as hsv2rgb takes them
        hue_scaled = 6.0 * H
        sector = np.floor(hue_scaled).astype(int) % 6
        sector_fraction = hue_scaled - np.floor(hue_scaled)

        # Channels at unit value, with no range check on the saturation
        full = np.ones(ncells)
        floor_channel = 1.0 - S
        falling_channel = 1.0 - S * sector_fraction
        rising_channel = 1.0 - S * (1.0 - sector_fraction)
        red = np.choose(sector, [full, falling_channel, floor_channel, floor_channel, rising_channel, full])
        green = np.choose(sector, [rising_channel, full, full, falling_channel, floor_channel, floor_channel])
        blue = np.choose(sector, [floor_channel, floor_channel, rising_channel, full, full, falling_channel])
        RGB = np.column_stack((red, green, blue))

        # Renormalise by the largest channel over all cells, then apply each cell's value
        RGB = RGB * (V / np.max(RGB))[:, None]

    # Set up 3D axes (use the current axes of the current figure when possible)
    if ax is None:
        fig = plt.gcf()
        ax = fig.gca()
        if not hasattr(ax, 'plot_surface'):
            ax.remove()
            ax = fig.add_subplot(111, projection='3d')

    # Find cells with significant bar heights
    zext = np.asarray(mesh['zext'], dtype=float)
    active_cells = np.flatnonzero(np.abs(conc) > 1e-3 * (zext[1] - zext[0]))
    cell_sizes = [np.size(mesh['vor']['cells'][n]) for n in active_cells]
    total_vertices = int(np.sum(cell_sizes))
    vor_vertices = np.asarray(mesh['vor']['vertices'], dtype=float)

    # Preallocate cap geometry and colours
    V = np.zeros((total_vertices, 3))
    F = np.full((active_cells.size, mesh['vor']['max_cell_size'] + 1), np.nan)
    FRGB = np.zeros((active_cells.size, 3))
    vertex_offset = 0

    # Build lids and bottoms
    for m, n in enumerate(active_cells):
        # Get the vertices of the Voronoi cell
        nvert = cell_sizes[m]
        cell = np.asarray(mesh['vor']['cells'][n])
        vertex_range = vertex_offset + np.arange(nvert)
        V[vertex_range, :] = np.column_stack([vor_vertices[cell, 0], vor_vertices[cell, 1], conc[n] * np.ones(nvert)])

        # Build the face connectivity index
        face = np.append(np.arange(1, nvert + 1), 1) + vertex_offset
        F[m, 0 : face.size] = face

        # Add the colour spec and advance the vertex offset
        FRGB[m, :] = RGB[n, :]
        vertex_offset = vertex_offset + nvert

    # Draw lids and bottoms of the bars as a multifaceted patch
    if active_cells.size > 0:
        _patch(ax, F, V, FRGB, 0.25)
        V[:, 2] = 0
        _patch(ax, F, V, FRGB, 0.125)

    # Preallocate side geometry and colours
    V = np.zeros((2 * total_vertices, 3))
    F = np.zeros((total_vertices, 5))
    FRGB = np.zeros((total_vertices, 3))
    vertex_offset = 0
    face_offset = 0

    # Build sides
    for m, n in enumerate(active_cells):
        # Get the vertices of the Voronoi cell
        nvert = cell_sizes[m]
        cell = np.asarray(mesh['vor']['cells'][n])
        top_range = vertex_offset + np.arange(nvert)
        bottom_range = vertex_offset + nvert + np.arange(nvert)
        V[top_range, :] = np.column_stack([vor_vertices[cell, 0], vor_vertices[cell, 1], conc[n] * np.ones(nvert)])
        V[bottom_range, :] = np.column_stack([vor_vertices[cell, 0], vor_vertices[cell, 1], np.zeros(nvert)])

        # Build all walls for this cell
        local_idx = np.arange(1, nvert + 1)
        next_idx = np.append(np.arange(2, nvert + 1), 1)
        face_range = face_offset + np.arange(nvert)
        F[face_range, :] = (
            np.column_stack([local_idx, next_idx, next_idx + nvert, local_idx + nvert, local_idx]) + vertex_offset
        )
        FRGB[face_range, :] = np.tile(RGB[n, :], (nvert, 1))

        # Advance the vertex and face offsets
        vertex_offset = vertex_offset + 2 * nvert
        face_offset = face_offset + nvert

    # Draw the sides of the bars as a multifaceted patch
    if active_cells.size > 0:
        _patch(ax, F, V, FRGB, 0.25)

    return ax


def _patch(ax: plt.Axes, faces: np.ndarray, vertices: np.ndarray, face_rgb: np.ndarray, linewidth: float) -> None:
    """MATLAB patch('Faces',F,'Vertices',V,'FaceColor','flat','FaceVertexCData',C,'EdgeColor','black')."""

    # Each Faces row is one-based, NaN-padded, and closed by repeating its first vertex
    polygons = [vertices[row[np.isfinite(row)][:-1].astype(int) - 1, :] for row in faces]
    # patch keeps a colour as given and draws each channel at the nearest end of [0, 1]
    drawn_rgb = np.clip(face_rgb, 0, 1)
    patch_obj = Poly3DCollection(polygons, facecolors=drawn_rgb, edgecolors='black', linewidths=linewidth)

    # Keep the patch properties the polygons were drawn from
    patch_obj.faces = faces.copy()
    patch_obj.vertices = vertices.copy()
    patch_obj.face_vertex_cdata = face_rgb.copy()

    # The axes' data limits take in the vertices the faces use, and nothing else
    # KEEP: 7c7c0ea69a63e1b829c5f0
    had_data = ax.has_data()
    ax.add_collection3d(patch_obj, autolim=False)
    used_vertices = np.concatenate(polygons)
    ax.auto_scale_xyz(used_vertices[:, 0], used_vertices[:, 1], used_vertices[:, 2], had_data=had_data)
