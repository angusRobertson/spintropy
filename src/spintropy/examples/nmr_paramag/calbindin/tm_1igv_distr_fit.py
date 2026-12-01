"""
Inverse problem for the unpaired electron density distribution.
Experimental data from Gottfried Otting (Australian National
University).

Translated from tm_1igv_distr_fit.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.io as sio

from spintropy.demodata import demodata_path

from spintropy import chi_eff, ipcs, spinach_capture


def tm_1igv_distr_fit():
    """Distributed fit for electron density from PCS data on calbindin."""

    # Load the PDB file and extract all atom coordinates
    pdb_path = demodata_path('pdb', '1igv_processed.pdb')
    xyz_all = _read_pdb_coords(pdb_path)

    # Load experimental data
    data = sio.loadmat(demodata_path('mat', 'tm_1igv_pcs.mat'))
    x = data['x'].flatten()
    y = data['y'].flatten()
    z = data['z'].flatten()
    expt_pcs = data['expt_pcs'].flatten()

    # Load susceptibility tensor
    # DIV: e010380327d15011360294
    chi_data = sio.loadmat(demodata_path('mat', 'tm_1igv_chi_eff.mat'))
    chi = chi_data['chi']

    # Inverse solver parameters
    parameters = {}
    parameters['equation'] = 'kuprov'
    parameters['plot'] = ['diagnostics', 'density', 'molecule', 'tightzoom', 'box']
    parameters['box_cent'] = np.array([3.5, 17.0, 16.1])
    parameters['box_size'] = np.array([7.0, 7.0, 7.0])
    parameters['xyz_all'] = xyz_all
    parameters['margins'] = 50 * np.ones(6)
    parameters['confine'] = np.array([1.0, 3.0])
    parameters['sharpen'] = 2e3
    parameters['expt_pcs'] = expt_pcs
    parameters['xyz'] = np.column_stack([x, y, z])
    parameters['chi'] = chi
    parameters['gpu'] = True

    # Iteratively refine the grid
    for n in [64, 128, 256, 384]:
        source_cube, ranges = ipcs(parameters, n, 0.34)[:2]
        parameters['guess'] = source_cube

    # Get the new susceptibility tensor
    chi, _ = chi_eff(source_cube, ranges, np.column_stack([x, y, z]), expt_pcs)
    print('Effective susceptibility tensor: ')
    print(chi)

    # Save the refined tensor in the working folder
    sio.savemat('tm_1igv_chi_eff.mat', {'chi': chi})

    spinach_capture(chi=chi)


def _read_pdb_coords(pdb_path: str) -> np.ndarray:
    """Read atom coordinates from a PDB file.

    Parameters
    ----------
    pdb_path : str
        Path to the PDB file.

    Returns
    -------
    np.ndarray
        Nx3 array of atom coordinates in Angstroms.
    """
    # Read the coordinates from the ATOM and HETATM records
    coords = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith(('ATOM', 'HETATM')):
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append([x, y, z])
    return np.array(coords)


if __name__ == '__main__':
    tm_1igv_distr_fit()
