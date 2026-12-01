"""
Computing PCS using different models in a basic Cu(II) porphyrin
complex. The metal is at the origin. See the "getting started"
manual at

http://spindynamics.org/wiki/index.php?title=Pseudocontact_shift_analysis

The paper describing the distributed PCS model used below is
available at

                 http://dx.doi.org/10.1039/c6cp05437d

Translated from porphyrin_example_2.m

Calculation time: seconds

MATLAB implementation author(s):

    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
http://spindynamics.org/wiki/index.php?title=Pseudocontact_shift_analysis

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, g2chi, hfc2pcs, lpcs, points2mult, ppcs, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import oparse


@add_citation('Suturina2016', 'Distributed model of mobile spin label PCS')
def porphyrin_example_2():
    """PCS comparison: point, distributed, and DFT models for Cu(II) porphyrin."""

    # Porphyrin ring proton coordinates (Angstroms)
    # fmt: off
    nxyz = np.array([[ 4.551635888,  2.658552774,  0.000000000],
                     [ 2.658552774,  4.551635889,  0.000000000],
                     [-2.658552774,  4.551635888,  0.000000000],
                     [-4.551635889,  2.658552774,  0.000000000],
                     [-4.551635888, -2.658552774,  0.000000000],
                     [-2.658552774, -4.551635889,  0.000000000],
                     [ 2.658552774, -4.551635888,  0.000000000],
                     [ 4.551635889, -2.658552774,  0.000000000],
                     [ 4.533874147,  0.000000000,  0.000000000],
                     [ 0.000000000, -4.533874147,  0.000000000],
                     [-4.533874147,  0.000000000,  0.000000000],
                     [ 0.000000000,  4.533874147,  0.000000000]])
    # fmt: on

    # Cu(II) g-tensor
    g_cu = np.diag([2.0000, 2.0000, 2.2000])

    # Curie susceptibility tensor
    chi_cu = g2chi(g_cu, 298, 0.5)

    # Metal position
    mxyz = np.array([0, 0, 0])

    # PCS calculation using the point model
    point_pcs_cu = ppcs(nxyz, mxyz, chi_cu)

    # Coordinates of all atoms with significant spin population
    xyz = np.array(
        [
            [0.000000000000, 0.000000000000, 0.000000000000],
            [-1.452280156504, 1.452280156496, 0.000000000000],
            [1.452280156504, -1.452280156496, 0.000000000000],
            [-1.452280156496, -1.452280156504, 0.000000000000],
            [1.452280156496, 1.452280156504, 0.000000000000],
        ]
    )

    # Mulliken spin populations
    rho = np.array([0.6, 0.1, 0.1, 0.1, 0.1])

    # Multipole ranks to include
    L = list(range(15))

    # Multipole moments
    Ilm = points2mult(xyz, mxyz, rho, L, 'points')

    # PCS calculation using the distributed model
    distr_pcs_cu = lpcs(nxyz, mxyz, L, Ilm, chi_cu)

    # Parse the ORCA log
    props = oparse(demodata_path('gaussian', 'cu_porph_hfc.out'))

    # Extract hyperfine tensors
    hfcs = [props['hfc']['full']['matrix'][i] for i in range(25, 37)]

    # Compute DFT PCS
    dft_pcs_cu = np.zeros(len(point_pcs_cu))
    for n in range(len(hfcs)):
        dft_pcs_cu[n], _ = hfc2pcs(hfcs[n], chi_cu, '1H')

    # Comparison of point with distributed with DFT
    print('PCS [point, distr, dft], ppm')
    print(np.column_stack([point_pcs_cu, distr_pcs_cu, dft_pcs_cu]))

    spinach_capture(point_pcs_cu=point_pcs_cu, distr_pcs_cu=distr_pcs_cu, dft_pcs_cu=dft_pcs_cu)


if __name__ == '__main__':
    porphyrin_example_2()
