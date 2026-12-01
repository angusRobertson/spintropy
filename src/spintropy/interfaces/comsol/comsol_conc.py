"""
Imports ASCII 2D concentration files produced by COMSOL. Syntax:

    spin_system = comsol_conc(spin_system, file_name)

Parameters:

    spin_system  - Spinach spin system object

    file_name    - a character string

Outputs:

    the following fields are added to spin_system object

       mesh['c'] - stack of column vectors with
                   concentrations (in rows) at
                   each vertex of the mesh

Translated from comsol_conc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=comsol_conc.m

"""

from __future__ import annotations


import numpy as np

from spintropy import num2str, report


def _grumble(spin_system: dict, file_name: str) -> None:
    """Consistency enforcement."""
    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')
    if 'mesh' not in spin_system:
        raise ValueError('mesh information is missing from the spin_system structure.')


def comsol_conc(spin_system: dict, file_name: str) -> dict:
    """Import ASCII 2D concentration data from COMSOL.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object containing mesh information.
    file_name : str
        Path to the concentration file.

    Returns
    -------
    spin_system : dict
        Updated spin system with mesh.c concentration field.
    """

    # Check consistency
    _grumble(spin_system, file_name)

    with open(file_name, 'r') as fid:
        # Concentration readout count
        while True:
            next_line = fid.readline()
            if not next_line:
                raise ValueError('unexpected end of file.')
            if '% Nodes:' in next_line:
                parts = next_line.split()
                ncon = int(float(parts[2]))
                fid.readline()
                fid.readline()
                fid.readline()
                fid.readline()
                break
        report(spin_system, num2str(ncon) + ' concentration readouts')

        # Read concentrations
        X = np.full(ncon, np.nan)
        Y = np.full(ncon, np.nan)
        C_list = []
        for n in range(ncon):
            values = [float(v) for v in fid.readline().split()]
            X[n] = values[0]
            Y[n] = values[1]
            C_list.append(values[3:])

    spin_system['mesh']['c'] = np.array(C_list)
    report(spin_system, 'for ' + num2str(spin_system['mesh']['c'].shape[1]) + ' substances')

    # Check that vertex locations are the same
    if np.linalg.norm(spin_system['mesh']['x'] - X, 1) > 1e-6 or np.linalg.norm(spin_system['mesh']['y'] - Y, 1) > 1e-6:
        raise ValueError('vertex locations are different in the concentrations file.')

    return spin_system
