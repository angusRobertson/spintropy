"""
Extracting Saupe order matrix from NH RDC data. Experimental
measurements kindly provided by Andras Boeszoermenyi, Thibault
Viennet, and Hari Arthanari.

Translated from saupe_example.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import kfigure, kgrid, kxlabel, kylabel, rdc_fit, read_pdb_pro, spinach_capture, xyz2rdc


def saupe_example():
    """Extracting Saupe order matrix from NH RDC data."""

    # Read the PDB file
    pdb_aa, _, pdb_id, coords, _ = read_pdb_pro(demodata_path('pdb', 'protein.pdb'), 1)

    # Read RDC data
    rdc_data = loadmat(demodata_path('mat', 'rdc_data.mat'))
    aa_num = rdc_data['aa_num'].flatten()
    rdc_hz = rdc_data['rdc_hz'].flatten()
    isotope_a = [str(s.item()).strip() for s in rdc_data['isotope_a'].flatten()]
    isotope_b = [str(s.item()).strip() for s in rdc_data['isotope_b'].flatten()]
    atom_a = [str(s.item()).strip() for s in rdc_data['atom_a'].flatten()]
    atom_b = [str(s.item()).strip() for s in rdc_data['atom_b'].flatten()]

    # Make isotope table
    isotopes = list(zip(isotope_a, isotope_b))

    # Match up RDCs with coordinates
    xyz = []
    for n in range(len(rdc_hz)):
        # Locate both atoms
        index_a = None
        index_b = None
        for k in range(len(pdb_aa)):
            if pdb_aa[k] == aa_num[n] and pdb_id[k] == atom_a[n]:
                index_a = k
            if pdb_aa[k] == aa_num[n] and pdb_id[k] == atom_b[n]:
                index_b = k

        # Extract coordinates
        xyz.append([coords[index_a], coords[index_b]])

    # Call RDC fitter
    S = rdc_fit(isotopes, xyz, rdc_hz)
    print('Saupe order matrix:')
    print(S)

    # Back-calculate RDCs
    rdc_theo = np.zeros(len(rdc_hz))
    for n in range(len(rdc_hz)):
        rdc_theo[n] = xyz2rdc(isotope_a[n], isotope_b[n], xyz[n][0], xyz[n][1], [S, 'saupe'])

    # Do the plotting
    kfigure()
    plt.plot(rdc_hz, rdc_theo, 'r.')
    kxlabel('Experimental RDC, Hz')
    kylabel('Theoretical RDC, Hz')
    plt.xlim([-30, 30])
    plt.ylim([-30, 30])
    plt.gca().set_aspect('equal')
    kgrid()
    plt.plot([-30, 30], [-30, 30], 'b-')
    plt.show()

    spinach_capture(S=S, rdc_theo=rdc_theo)


if __name__ == '__main__':
    saupe_example()
