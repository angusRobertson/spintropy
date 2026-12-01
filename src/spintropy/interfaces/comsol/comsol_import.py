"""
COMSOL 2D mesh data import, cropping and preprocessing for
Spinach. Syntax:

    mesh = comsol_import(comsol)

Parameters:

    comsol['mesh_file']  - name of an ASCII file with
                           vertex coordinates and edge
                           index produced by COMSOL

    comsol['velo_file']  - name of an ASCII file with
                           vertex-centred flow veloci-
                           ties produced by COMSOL

    comsol['crop']       - [[xmin, xmax], [ymin, ymax]]
                           region of the mesh to retain

    comsol['inactivate'] - a 1-D array with mesh vertex
                           indices (0-based) to deactivate

Outputs:

    mesh                 - Spinach mesh object with

                           * geometry (['x'], ['y'], ['idx'])
                           * flow velocities (['u'], ['v'])
                           * Voronoi tessellation (['vor'])
                           * fast-plot auxiliaries (['plot'])

Notes: internally this routine is just a convenience wrapper
       that calls the following functions

         * comsol_mesh()      - mesh import
         * comsol_velo()      - velocity import
         * mesh_crop()        - region trimming
         * mesh_vorn()        - Voronoi tessellation
         * mesh_preplot()     - plotting accelerators

Translated from comsol_import.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=comsol_import.m

"""

from __future__ import annotations


import numpy as np

from spintropy import comsol_mesh, comsol_velo, mesh_crop, mesh_inact, mesh_vorn, mesh_preplot


def _grumble(comsol: dict) -> None:
    """Consistency enforcement."""
    if not isinstance(comsol, dict):
        raise ValueError('comsol must be a dict.')
    if 'mesh_file' not in comsol or not isinstance(comsol['mesh_file'], str):
        raise ValueError('comsol["mesh_file"] must be a character string.')
    if 'velo_file' not in comsol or not isinstance(comsol['velo_file'], str):
        raise ValueError('comsol["velo_file"] must be a character string.')
    if 'crop' not in comsol:
        raise ValueError('comsol["crop"] must be specified.')
    crop = comsol['crop']
    if not isinstance(crop, (list, tuple)) or len(crop) != 2:
        raise ValueError('comsol["crop"] must be [[xmin, xmax], [ymin, ymax]].')
    for i in range(2):
        arr = np.asarray(crop[i])
        if arr.size != 2 or not np.isrealobj(arr) or arr[0] >= arr[1]:
            raise ValueError('comsol["crop"] must be [[xmin, xmax], [ymin, ymax]].')
    if 'inactivate' not in comsol:
        raise ValueError('comsol["inactivate"] must be specified.')
    inact = np.asarray(comsol['inactivate'])
    if not np.isrealobj(inact) or np.any(inact < 0) or np.any(inact != inact.astype(int)):
        raise ValueError('comsol["inactivate"] must be a vector of non-negative integers.')


def comsol_import(comsol: dict) -> dict:
    """Import COMSOL 2D mesh data with cropping and preprocessing.

    Parameters
    ----------
    comsol : dict
        Configuration dict with fields:
        - 'mesh_file': path to the mesh file
        - 'velo_file': path to the velocity file
        - 'crop': [[xmin, xmax], [ymin, ymax]]
        - 'inactivate': array of vertex indices to deactivate

    Returns
    -------
    mesh : dict
        Spinach mesh object with geometry, velocities,
        Voronoi tessellation, and plotting auxiliaries.
    """

    # Check consistency
    _grumble(comsol)

    # Import the mesh
    mesh = comsol_mesh(comsol['mesh_file'])

    # Import the velocities
    mesh = comsol_velo(mesh, comsol['velo_file'])

    # Crop to the region of interest
    mesh = mesh_crop(mesh, comsol['crop'])

    # Inactivate user-specified vertices
    mesh = mesh_inact(mesh, comsol['inactivate'])

    # Run Voronoi tessellation
    mesh = mesh_vorn(mesh)

    # Run graphical output preprocessing
    mesh = mesh_preplot(mesh)

    return mesh
