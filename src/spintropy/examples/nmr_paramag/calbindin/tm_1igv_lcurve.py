"""
L-curve analysis for the unpaired electron density distribution
inverse problem. Experimental data from Gottfried Otting
(Australian National University).

Translated from tm_1igv_lcurve.m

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

from spintropy import lcurve, num2str, parfor, spinach_capture
from spintropy.examples.nmr_paramag.ipcs_lcurve_point import ipcs_lcurve_point


def tm_1igv_lcurve():
    """L-curve analysis for calbindin PCS inverse problem."""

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
    chi_data = sio.loadmat(demodata_path('mat', 'tm_1igv_chi_eff.mat'))
    chi = chi_data['chi']

    # Inverse solver parameters
    parameters = {}
    parameters['plot'] = []
    parameters['equation'] = 'kuprov'
    parameters['box_cent'] = np.array([3.5, 17.0, 16.1])
    parameters['box_size'] = np.array([7.0, 7.0, 7.0])
    parameters['xyz_all'] = xyz_all
    parameters['margins'] = 50 * np.ones(6)
    parameters['confine'] = np.array([1.0, 3.0])
    parameters['sharpen'] = 0.0
    parameters['expt_pcs'] = expt_pcs
    parameters['xyz'] = np.column_stack([x, y, z])
    parameters['chi'] = chi
    parameters['gpu'] = True

    # Regularisation parameter array
    lam = 10.0 ** np.linspace(-1.5, 1.0, 15)

    # Result arrays
    err = np.zeros(15)
    reg = np.zeros(15)

    # Run the regularisation parameter scan
    results = parfor(ipcs_lcurve_point, range(15), (parameters, 128, lam))
    for n, (err_n, reg_n) in enumerate(results):
        err[n] = err_n
        reg[n] = reg_n

    # L-curve analysis
    # KEEP: 370041b5bbfb905bec28db
    S = lcurve(lam, err, reg, 'log')
    print('Suggested smoothing parameter: ' + num2str(S))

    spinach_capture(S=S)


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
    tm_1igv_lcurve()
