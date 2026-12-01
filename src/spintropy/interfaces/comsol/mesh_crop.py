"""
2D microfluidic mesh cropping. Updates the mesh object to
remove anything outside the user-specified vertex coordi-
nate ranges. Syntax:

    mesh = mesh_crop(mesh, ranges)

Parameters:

    mesh        - Spinach mesh object

    ranges      - [[xmin, xmax], [ymin, ymax]]

Outputs:

    mesh        - updated mesh object

Translated from mesh_crop.m

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mesh_crop.m

"""

from __future__ import annotations


import numpy as np


def _grumble(mesh: dict, ranges: list) -> None:
    """Consistency enforcement."""
    if 'idx' not in mesh:
        raise ValueError('vertex index is missing from the mesh structure.')
    if not isinstance(ranges, (list, tuple)) or len(ranges) != 2:
        raise ValueError('ranges must be [[xmin, xmax], [ymin, ymax]].')
    for i in range(2):
        arr = np.asarray(ranges[i])
        if arr.size != 2 or not np.isrealobj(arr) or arr[0] >= arr[1]:
            raise ValueError('ranges must be [[xmin, xmax], [ymin, ymax]].')


def mesh_crop(mesh: dict, ranges: list) -> dict:
    """Crop a 2D microfluidic mesh to a user-specified region.

    Parameters
    ----------
    mesh : dict
        Spinach mesh object.
    ranges : list
        [[xmin, xmax], [ymin, ymax]] coordinate ranges.

    Returns
    -------
    mesh : dict
        Updated mesh object with cropped geometry.
    """

    # Check consistency
    _grumble(mesh, ranges)

    # Remove tessellation and preplot
    if 'vor' in mesh:
        del mesh['vor']
        print('WARNING: out-of-date tessellation information removed.')
    if 'plot' in mesh:
        del mesh['plot']
        print('WARNING: out-of-date preplot information removed.')

    # Find vertices in the user-specified range
    in_range = (
        (mesh['x'] >= ranges[0][0])
        & (mesh['x'] <= ranges[0][1])
        & (mesh['y'] >= ranges[1][0])
        & (mesh['y'] <= ranges[1][1])
    )
    vertices_in_range = np.where(in_range)[0]

    # Find edges in the user-specified range
    edges_in_range = np.isin(mesh['idx']['edges'][:, 0], vertices_in_range) & np.isin(
        mesh['idx']['edges'][:, 1], vertices_in_range
    )
    mesh['idx']['edges'] = mesh['idx']['edges'][edges_in_range, :]

    # Re-index edges with updated vertices
    _, inv0 = _reindex(mesh['idx']['edges'][:, 0], vertices_in_range)
    _, inv1 = _reindex(mesh['idx']['edges'][:, 1], vertices_in_range)
    mesh['idx']['edges'] = np.column_stack([inv0, inv1])

    # Find triangles in the user-specified range
    tris_in_range = (
        np.isin(mesh['idx']['triangles'][:, 0], vertices_in_range)
        & np.isin(mesh['idx']['triangles'][:, 1], vertices_in_range)
        & np.isin(mesh['idx']['triangles'][:, 2], vertices_in_range)
    )
    mesh['idx']['triangles'] = mesh['idx']['triangles'][tris_in_range, :]

    # Re-index triangles with updated vertices
    new_tri = np.empty_like(mesh['idx']['triangles'])
    for col in range(3):
        _, new_tri[:, col] = _reindex(mesh['idx']['triangles'][:, col], vertices_in_range)
    mesh['idx']['triangles'] = new_tri

    # Find rectangles in the user-specified range
    rect_in_range = (
        np.isin(mesh['idx']['rectangles'][:, 0], vertices_in_range)
        & np.isin(mesh['idx']['rectangles'][:, 1], vertices_in_range)
        & np.isin(mesh['idx']['rectangles'][:, 2], vertices_in_range)
        & np.isin(mesh['idx']['rectangles'][:, 3], vertices_in_range)
    )
    mesh['idx']['rectangles'] = mesh['idx']['rectangles'][rect_in_range, :]

    # Re-index rectangles with updated vertices
    new_rec = np.empty_like(mesh['idx']['rectangles'])
    for col in range(4):
        _, new_rec[:, col] = _reindex(mesh['idx']['rectangles'][:, col], vertices_in_range)
    mesh['idx']['rectangles'] = new_rec

    # Crop coordinates, velocities and concentrations
    mesh['x'] = mesh['x'][vertices_in_range]
    mesh['y'] = mesh['y'][vertices_in_range]
    if 'u' in mesh:
        mesh['u'] = mesh['u'][vertices_in_range]
    if 'v' in mesh:
        mesh['v'] = mesh['v'][vertices_in_range]
    if 'c' in mesh:
        mesh['c'] = mesh['c'][vertices_in_range, :]

    # First guess active vertices
    if 'active' in mesh['idx']:
        print('WARNING: active vertex list was overwritten.')
    mesh['idx']['active'] = np.unique(mesh['idx']['triangles'].ravel())

    return mesh


def _reindex(old_indices: np.ndarray, vertex_list: np.ndarray) -> tuple:
    """Map old vertex indices to new sequential indices via membership lookup.

    Parameters
    ----------
    old_indices : np.ndarray
        Array of old vertex indices to remap.
    vertex_list : np.ndarray
        Sorted array of kept vertex indices.

    Returns
    -------
    found : np.ndarray
        Boolean mask of found elements.
    new_indices : np.ndarray
        Positions in vertex_list.
    """
    sorter = np.argsort(vertex_list)
    positions = np.searchsorted(vertex_list, old_indices, sorter=sorter)
    positions = np.clip(positions, 0, len(vertex_list) - 1)
    found = vertex_list[sorter[positions]] == old_indices
    new_indices = sorter[positions]
    return found, new_indices
