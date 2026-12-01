"""
Imports ASCII 2D mesh files produced by COMSOL. Syntax:

    mesh = comsol_mesh(file_name)

Parameters:

    file_name    - a character string

Outputs:

    mesh['x'], mesh['y']      - 1-D arrays with vertex
                                coordinates

    mesh['idx']['edges']      - two-column array of integers
                                containing edge index

    mesh['idx']['triangles']  - three-column array of integers
                                containing triangle index

    mesh['idx']['rectangles'] - four-column array of integers
                                containing rectangle index

Vertex indices are zero-based, as they appear in the file.

Translated from comsol_mesh.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.acharya@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=comsol_mesh.m

"""

from __future__ import annotations

from typing import TextIO

import numpy as np

from spintropy import num2str


def _grumble(file_name: str) -> None:
    """Consistency enforcement."""
    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')


def _scroll_to(fid: TextIO, marker: str) -> str:
    """Reads on to the first line holding the marker, and refuses at the end of the file."""

    while True:
        line = fid.readline()
        if not line:
            raise ValueError(f"unexpected end of file while looking for '{marker}'.")
        if marker in line:
            return line


def comsol_mesh(file_name: str) -> dict:
    """Import an ASCII 2D mesh file produced by COMSOL.

    Parameters
    ----------
    file_name : str
        Path to the mesh file.

    Returns
    -------
    mesh : dict
        Mesh object with fields:
        - 'x', 'y': vertex coordinate arrays
        - 'idx': dict with 'edges', 'triangles', 'rectangles' arrays
    """

    # Check consistency
    _grumble(file_name)

    mesh: dict = {'idx': {}}

    with open(file_name, 'r') as fid:
        # Point count
        while True:
            next_line = fid.readline()
            if not next_line:
                raise ValueError('unexpected end of file while looking for mesh points.')
            if 'number of mesh points' in next_line:
                npts = int(next_line.split()[0])
                break
        print(f'found {num2str(npts)} mesh vertices')

        # Scroll to point coordinates
        _scroll_to(fid, 'Mesh point coordinates')

        # Read vertex coordinates
        x = np.full(npts, np.nan)
        y = np.full(npts, np.nan)
        for n in range(npts):
            parts = fid.readline().split()
            x[n] = float(parts[0])
            y[n] = float(parts[1])
        mesh['x'] = x
        mesh['y'] = y

        # Scroll to edge specification
        _scroll_to(fid, 'edg # type name')

        # Edge count, and the line after it
        nedg = int(_scroll_to(fid, 'number of elements').split()[0])
        fid.readline()
        print(f'found {num2str(nedg)} mesh edges')

        # Read edges
        # DIV: 2f0429ed49c334471cd9a7
        edges = np.zeros((nedg, 2), dtype=int)
        for n in range(nedg):
            parts = fid.readline().split()
            edges[n, 0] = int(parts[0])
            edges[n, 1] = int(parts[1])
        mesh['idx']['edges'] = edges

        # Scroll to triangle specification
        _scroll_to(fid, 'tri # type name')

        # Triangle count, and the line after it
        ntri = int(_scroll_to(fid, 'number of elements').split()[0])
        fid.readline()
        print(f'found {num2str(ntri)} mesh triangles')

        # Read triangles
        # DIV: 2f0429ed49c334471cd9a7
        triangles = np.zeros((ntri, 3), dtype=int)
        for n in range(ntri):
            parts = fid.readline().split()
            triangles[n, 0] = int(parts[0])
            triangles[n, 1] = int(parts[1])
            triangles[n, 2] = int(parts[2])
        mesh['idx']['triangles'] = triangles

        # Scroll to rectangle specification
        _scroll_to(fid, 'quad # type name')

        # Rectangle count, and the line after it
        nrec = int(_scroll_to(fid, 'number of elements').split()[0])
        fid.readline()
        print(f'found {num2str(nrec)} mesh rectangles')

        # Read rectangles
        # DIV: 2f0429ed49c334471cd9a7
        rectangles = np.zeros((nrec, 4), dtype=int)
        for n in range(nrec):
            parts = fid.readline().split()
            rectangles[n, 0] = int(parts[0])
            rectangles[n, 1] = int(parts[1])
            rectangles[n, 2] = int(parts[2])
            rectangles[n, 3] = int(parts[3])
        mesh['idx']['rectangles'] = rectangles

    return mesh
