"""
ORCA cube file parser. Extracts the normalised probability density and
the associated metric information from ORCA spin density in "3D simple
format" (see ORCA manual). Syntax:

    density, ext, dx, dy, dz = ocparse(filename, pad_factor)

Parameters:

    filename   - character string specifying the file to load

    pad_factor - padding factor specifying how many multiples
                 the array dimension in zeros to add on each
                 side of the cube

Outputs:

    density  - probability density cube with dimensions
               ordered as [X Y Z]

    ext      - grid extents in Angstrom, ordered as
               [xmin xmax ymin ymax zmin zmax]

    dx,dy,dz - grid steps in the three directions, Angstrom

Translated from ocparse.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk
    484677@mail.muni.cz

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ocparse.m

"""

from __future__ import annotations

import os

import numpy as np


def _grumble(filename: str, pad_factor: int) -> None:
    """Consistency enforcement."""
    if not isinstance(filename, str) or not filename:
        raise ValueError('filename must be a non-empty character string.')
    if not os.path.isfile(filename):
        raise ValueError('the file specified was not found.')
    if not isinstance(pad_factor, (int, np.integer)) or pad_factor < 0:
        raise ValueError('pad_factor must be a non-negative real integer.')


def ocparse(filename: str, pad_factor: int) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Parse an ORCA cube file and extract the normalised probability
    density and the associated metric information.

    Parameters
    ----------
    filename : str
        Character string specifying the file to load.
    pad_factor : int
        Padding factor specifying how many multiples of the array
        dimension in zeros to add on each side of the cube.

    Returns
    -------
    density : np.ndarray
        Probability density cube with dimensions ordered as [X, Y, Z].
    ext : np.ndarray
        Grid extents in Angstrom, ordered as
        [xmin, xmax, ymin, ymax, zmin, zmax].
    dx : float
        Grid step in the X direction, Angstrom.
    dy : float
        Grid step in the Y direction, Angstrom.
    dz : float
        Grid step in the Z direction, Angstrom.
    """

    # Check consistency
    _grumble(filename, pad_factor)

    # Inform the user
    print('Parsing ORCA cube...')

    # Parse the file
    with open(filename, 'r') as f:
        lines = f.readlines()

    # First 4 lines are header text
    header_lines = [line.strip() for line in lines[:4]]
    data_lines = lines[4:]

    # Get the number of points along [x y z]
    npts = [int(x) for x in header_lines[1].split()]

    # Get the corner coordinates
    corner_xyz = [float(x) for x in header_lines[2].split()]

    # Get the grid spacing vector
    dxdydz = [float(x) for x in header_lines[3].split()]
    dx = dxdydz[0]
    dy = dxdydz[1]
    dz = dxdydz[2]

    # Read all data values
    data_values = []
    for line in data_lines:
        data_values.extend([float(x) for x in line.split()])
    data = np.array(data_values)

    # Make the probability density cube
    density = np.abs(data).reshape(npts[1], npts[2], npts[0], order='F')
    density = density.transpose(2, 1, 0)

    # Integrate and normalise probability density
    total_prob = np.trapezoid(np.trapezoid(np.trapezoid(density, axis=2), axis=1), axis=0) * dx * dy * dz
    density = density / total_prob

    # Compute grid extents
    ext = np.array(
        [
            corner_xyz[0],
            corner_xyz[0] + (npts[0] - 1) * dx,
            corner_xyz[1],
            corner_xyz[1] + (npts[1] - 1) * dy,
            corner_xyz[2],
            corner_xyz[2] + (npts[2] - 1) * dz,
        ]
    )

    # Pad the density with zeros
    pad_width = [(pad_factor * s,) * 2 for s in density.shape]
    density = np.pad(density, pad_width, mode='constant', constant_values=0)
    ext = np.array(
        [
            ext[0] - npts[0] * dx * pad_factor,
            ext[1] + npts[0] * dx * pad_factor,
            ext[2] - npts[1] * dy * pad_factor,
            ext[3] + npts[1] * dy * pad_factor,
            ext[4] - npts[2] * dz * pad_factor,
            ext[5] + npts[2] * dz * pad_factor,
        ]
    )

    return density, ext, dx, dy, dz
