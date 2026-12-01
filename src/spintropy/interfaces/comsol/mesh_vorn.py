"""
Voronoi tessellation of a 2D COMSOL mesh. Syntax:

    mesh = mesh_vorn(mesh)

Parameters:

    mesh - Spinach mesh object

Outputs:

    mesh - updated mesh object

Translated from mesh_vorn.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.acharya@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mesh_vorn.m

"""

from __future__ import annotations


import numpy as np
from scipy.spatial import Voronoi


def _grumble(mesh: dict) -> None:
    """Consistency enforcement."""
    if ('idx' not in mesh) or ('active' not in mesh['idx']):
        raise ValueError('active vertex index is missing from mesh structure.')


def mesh_vorn(mesh: dict) -> dict:
    """Run Voronoi tessellation of a 2D COMSOL mesh.

    Parameters
    ----------
    mesh : dict
        Spinach mesh object with 'x', 'y' coordinates
        and 'idx' containing an 'active' vertex list.

    Returns
    -------
    mesh : dict
        Updated mesh object with 'vor' field containing
        vertices, cells, weights, and max_cell_size.
    """

    # Check consistency
    _grumble(mesh)

    # Run Voronoi tessellation of the mesh
    points = np.column_stack([mesh['x'], mesh['y']])
    vor = Voronoi(points)

    # Store vertices and cells, one array of vertex indices per cell
    mesh['vor'] = {}
    mesh['vor']['vertices'] = vor.vertices
    cells = [np.array(vor.regions[vor.point_region[i]]) for i in range(len(mesh['x']))]
    mesh['vor']['cells'] = cells

    # Keep only active cells
    active = mesh['idx']['active']
    mesh['vor']['cells'] = [mesh['vor']['cells'][i] for i in active]
    mesh['vor']['ncells'] = len(mesh['vor']['cells'])

    # Refuse unbounded active cells
    unbounded = np.array([bool(np.any(np.asarray(cell) == -1)) for cell in mesh['vor']['cells']], dtype=bool)
    if np.any(unbounded):
        culprits = ' '.join(str(v) for v in np.asarray(active)[unbounded].ravel())
        raise ValueError(f'vertices {culprits} have unbounded Voronoi cells and must be inactivated.')

    # Voronoi cell area calculation
    vor_cell_areas = np.zeros(mesh['vor']['ncells'])
    for n in range(mesh['vor']['ncells']):
        cell_indices = mesh['vor']['cells'][n]
        vor_xcoords = mesh['vor']['vertices'][cell_indices, 0]
        vor_ycoords = mesh['vor']['vertices'][cell_indices, 1]
        vor_cell_areas[n] = _polyarea(vor_xcoords, vor_ycoords)

    # Add weights to mesh structure
    mesh['vor']['weights'] = vor_cell_areas

    # Find the maximum number of vertices making up the cell
    mesh['vor']['max_cell_size'] = max(len(c) for c in mesh['vor']['cells'])

    return mesh


def _polyarea(x: np.ndarray, y: np.ndarray) -> float:
    """Compute the area of a polygon using the shoelace formula.

    Parameters
    ----------
    x : np.ndarray
        X-coordinates of polygon vertices.
    y : np.ndarray
        Y-coordinates of polygon vertices.

    Returns
    -------
    float
        Area of the polygon.
    """
    return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
