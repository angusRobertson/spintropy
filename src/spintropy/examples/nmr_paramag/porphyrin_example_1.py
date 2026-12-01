"""
Computing PCS using different models in basic Cu(II) and Co(II)
porphyrin complexes. The metal is at the origin. See the
"getting started" manual at

http://spindynamics.org/wiki/index.php?title=Pseudocontact_shift_analysis

Translated from porphyrin_example_1.m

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

from spintropy import g2chi, ppcs, spinach_capture


def porphyrin_example_1():
    """PCS calculation for Cu(II) and Co(II) porphyrin complexes."""

    # Porphyrin ring proton coordinates (Angstroms)
    nxyz = np.array(
        [
            [4.551635888, 2.658552774, 0.000000000],
            [2.658552774, 4.551635889, 0.000000000],
            [-2.658552774, 4.551635888, 0.000000000],
            [-4.551635889, 2.658552774, 0.000000000],
            [-4.551635888, -2.658552774, 0.000000000],
            [-2.658552774, -4.551635889, 0.000000000],
            [2.658552774, -4.551635888, 0.000000000],
            [4.551635889, -2.658552774, 0.000000000],
            [4.533874147, 0.000000000, 0.000000000],
            [0.000000000, -4.533874147, 0.000000000],
            [-4.533874147, 0.000000000, 0.000000000],
            [0.000000000, 4.533874147, 0.000000000],
        ]
    )

    # Co(II) g-tensor
    g_co = np.diag([3.0, 3.0, 2.0])

    # Cu(II) g-tensor
    g_cu = np.diag([2.0, 2.0, 2.2])

    # Curie susceptibility tensors
    chi_co = g2chi(g_co, 298, 0.5)
    chi_cu = g2chi(g_cu, 298, 0.5)

    # Metal position
    mxyz = np.array([0, 0, 0])

    # PCS calculation
    point_pcs_co = ppcs(nxyz, mxyz, chi_co)
    point_pcs_cu = ppcs(nxyz, mxyz, chi_cu)

    # Output
    print('PCS [Co, Cu], ppm')
    print(np.column_stack([point_pcs_co, point_pcs_cu]))

    spinach_capture(chi_co=chi_co, chi_cu=chi_cu, point_pcs_co=point_pcs_co, point_pcs_cu=point_pcs_cu)


if __name__ == '__main__':
    porphyrin_example_1()
