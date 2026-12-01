"""
Imports ASCII 2D flow velocity files produced by COMSOL. Syntax:

    mesh = comsol_velo(mesh, file_name)

Parameters:

    mesh  - mesh object produced by comsol_mesh()

    file_name    - a character string

Outputs:

    the following fields are added to the mesh object

       mesh['u'], mesh['v'] - 1-D arrays with velocities
                              at each vertex of the mesh

Translated from comsol_velo.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=comsol_velo.m

"""

from __future__ import annotations


import numpy as np

from spintropy import num2str


def _grumble(file_name: str) -> None:
    """Consistency enforcement."""
    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')


def comsol_velo(mesh: dict, file_name: str) -> dict:
    """Import ASCII 2D flow velocity data produced by COMSOL.

    Parameters
    ----------
    mesh : dict
        Mesh object produced by comsol_mesh().
    file_name : str
        Path to the velocity file.

    Returns
    -------
    mesh : dict
        Updated mesh object with 'u' and 'v' velocity fields.
    """

    # Check consistency
    _grumble(file_name)

    with open(file_name, 'r') as fid:
        # Velocity readout count
        while True:
            next_line = fid.readline()
            if not next_line:
                raise ValueError('unexpected end of file.')
            if '% Nodes:' in next_line:
                parts = next_line.split()
                nvel = int(float(parts[2]))
                fid.readline()
                fid.readline()
                fid.readline()
                fid.readline()
                break
        print('found ' + num2str(nvel) + ' velocity readouts')

        # Parse velocity readouts
        X = np.full(nvel, np.nan)
        Y = np.full(nvel, np.nan)
        U = np.full(nvel, np.nan)
        V = np.full(nvel, np.nan)
        for n in range(nvel):
            parts = fid.readline().split()
            X[n] = float(parts[0])
            Y[n] = float(parts[1])
            U[n] = float(parts[3])
            V[n] = float(parts[4])

    # Check that vertex locations are the same
    if np.linalg.norm(mesh['x'] - X, 1) > 1e-6 or np.linalg.norm(mesh['y'] - Y, 1) > 1e-6:
        raise ValueError('vertex locations are different in the velocity file.')

    # Store velocities
    mesh['u'] = U
    mesh['v'] = V

    return mesh
