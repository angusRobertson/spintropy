"""
Mesh preprocessing for drawing. Creates edge, triangle, and
rectangle data structures needed for fast plotting later.
Syntax:

    mesh = mesh_preplot(mesh)

Parameters:

    mesh - Spinach mesh object

Outputs:

    mesh - updated mesh object

Translated from mesh_preplot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mesh_preplot.m

"""

from __future__ import annotations


import numpy as np


def _grumble(mesh: dict) -> None:
    """Consistency enforcement."""
    if 'idx' not in mesh:
        raise ValueError('vertex index is missing from spin_system.mesh structure.')
    if 'vor' not in mesh:
        raise ValueError('Voronoi tessellation information is missing from spin_system.mesh structure.')


def mesh_preplot(mesh: dict) -> dict:
    """Preprocess a mesh for fast plotting.

    Creates NaN-separated arrays of x/y coordinates for edges,
    triangles, rectangles, and Voronoi cells.

    Parameters
    ----------
    mesh : dict
        Spinach mesh object with idx and vor fields.

    Returns
    -------
    mesh : dict
        Updated mesh with 'plot' field containing precomputed
        coordinate arrays for drawing.
    """

    # Check consistency
    _grumble(mesh)

    mesh['plot'] = {}

    # Prepare edge array for plotting
    nlines = mesh['idx']['edges'].shape[0]
    A = np.zeros(3 * nlines)
    B = np.zeros(3 * nlines)
    for n in range(nlines):
        i0 = mesh['idx']['edges'][n, 0]
        i1 = mesh['idx']['edges'][n, 1]
        A[3 * n : 3 * n + 3] = [mesh['x'][i0], mesh['x'][i1], np.nan]
        B[3 * n : 3 * n + 3] = [mesh['y'][i0], mesh['y'][i1], np.nan]
    mesh['plot']['edg_a'] = A
    mesh['plot']['edg_b'] = B

    # Prepare triangle array for plotting
    nlines = mesh['idx']['triangles'].shape[0]
    A = np.zeros(5 * nlines)
    B = np.zeros(5 * nlines)
    for n in range(nlines):
        i0 = mesh['idx']['triangles'][n, 0]
        i1 = mesh['idx']['triangles'][n, 1]
        i2 = mesh['idx']['triangles'][n, 2]
        A[5 * n : 5 * n + 5] = [mesh['x'][i0], mesh['x'][i1], mesh['x'][i2], mesh['x'][i0], np.nan]
        B[5 * n : 5 * n + 5] = [mesh['y'][i0], mesh['y'][i1], mesh['y'][i2], mesh['y'][i0], np.nan]
    mesh['plot']['tri_a'] = A
    mesh['plot']['tri_b'] = B

    # Prepare rectangle array for plotting
    nlines = mesh['idx']['rectangles'].shape[0]
    A = np.zeros(6 * nlines)
    B = np.zeros(6 * nlines)
    for n in range(nlines):
        i0 = mesh['idx']['rectangles'][n, 0]
        i1 = mesh['idx']['rectangles'][n, 1]
        i2 = mesh['idx']['rectangles'][n, 2]
        i3 = mesh['idx']['rectangles'][n, 3]
        # Trace the corners in the order 0, 1, 3, 2 and back to 0
        A[6 * n : 6 * n + 6] = [mesh['x'][i0], mesh['x'][i1], mesh['x'][i3], mesh['x'][i2], mesh['x'][i0], np.nan]
        B[6 * n : 6 * n + 6] = [mesh['y'][i0], mesh['y'][i1], mesh['y'][i3], mesh['y'][i2], mesh['y'][i0], np.nan]
    mesh['plot']['rec_a'] = A
    mesh['plot']['rec_b'] = B

    # Prepare Voronoi cell array for plotting
    A_parts: list = []
    B_parts: list = []
    for n in range(len(mesh['vor']['cells'])):
        cell = mesh['vor']['cells'][n]
        vx = mesh['vor']['vertices'][cell, 0]
        vy = mesh['vor']['vertices'][cell, 1]
        A_parts.extend(vx.tolist())
        A_parts.append(vx[0])
        A_parts.append(np.nan)
        B_parts.extend(vy.tolist())
        B_parts.append(vy[0])
        B_parts.append(np.nan)
    mesh['plot']['vor_a'] = np.array(A_parts)
    mesh['plot']['vor_b'] = np.array(B_parts)

    return mesh
