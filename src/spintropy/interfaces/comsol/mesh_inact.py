"""
Marks 2D microfluidic mesh vertices as inactive in hydrodyna-
mic and diffusive transport processes. Syntax:

    mesh = mesh_inact(mesh, vertex_list)

Parameters:

    mesh        - Spinach mesh object

    vertex_list - 1-D array of integers specifying
                  the vertices (0-based) to be inactivated

Outputs:

    mesh        - updated mesh object

Translated from mesh_inact.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mesh_inact.m

"""

from __future__ import annotations


import numpy as np


def _grumble(mesh: dict, vertex_list: np.ndarray) -> None:
    """Consistency enforcement."""
    if 'idx' not in mesh:
        raise ValueError('indexing information is missing from mesh structure.')
    vertex_list = np.asarray(vertex_list)
    if (
        not np.isrealobj(vertex_list)
        or vertex_list.ndim > 1
        or np.any(vertex_list != vertex_list.astype(int))
        or np.any(vertex_list < 0)
    ):
        raise ValueError('vertex_list must be an array of non-negative integers.')
    if np.any(vertex_list >= len(mesh['x'])):
        raise ValueError('vertex index exceeds the number of vertices in the mesh.')


def mesh_inact(mesh: dict, vertex_list: np.ndarray) -> dict:
    """Mark mesh vertices as inactive.

    Parameters
    ----------
    mesh : dict
        Spinach mesh object.
    vertex_list : array_like
        Array of vertex indices (0-based) to deactivate.

    Returns
    -------
    mesh : dict
        Updated mesh object with deactivated vertices.
    """

    # Check consistency
    _grumble(mesh, vertex_list)

    vertex_list = np.asarray(vertex_list, dtype=int)

    # Update the active vertex list
    mesh['idx']['active'] = np.setdiff1d(mesh['idx']['active'], vertex_list)

    # Zero out velocities and concentrations for inactive vertices
    inactive = np.setdiff1d(np.arange(len(mesh['x'])), mesh['idx']['active'])
    if 'u' in mesh:
        mesh['u'][inactive] = 0
    if 'v' in mesh:
        mesh['v'][inactive] = 0
    if 'c' in mesh:
        mesh['c'][inactive, :] = 0

    return mesh
