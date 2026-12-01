"""
Computes PCS using different models in a basic Cu(II) porphyrin
complex. See the "getting started" manual at

http://spindynamics.org/wiki/index.php?title=Pseudocontact_shift_analysis

The paper describing the distributed PCS model used below is
available at

                  http://dx.doi.org/10.1039/c6cp05437d

Translated from porphyrin_example_3.m

Calculation time: minutes, 64GB of RAM required

MATLAB implementation author(s):

    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
http://spindynamics.org/wiki/index.php?title=Pseudocontact_shift_analysis

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import add_citation, g2chi, hfc2pcs, kpcs, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import oparse, ocparse, volplot, molplot, zoom_3d, kfigure


@add_citation('Suturina2016', 'Distributed model of mobile spin label PCS')
def porphyrin_example_3():
    """PCS comparison: HFC vs PDE (Kuprov equation) for Cu(II) porphyrin."""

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

    # Cu(II) g-tensor eigenvalues
    g_cu = np.diag([2.0000, 2.0000, 2.2000])

    # Curie susceptibility tensor
    chi_cu = g2chi(g_cu, 298, 0.5)

    # Parse ORCA log
    props = oparse(demodata_path('gaussian', 'cu_porph_hfc.out'))

    # Extract hyperfine tensors
    hfcs = [props['hfc']['full']['matrix'][i] for i in range(25, 37)]

    # Compute HFC PCS
    hfc_pcs_cu = np.zeros(len(hfcs))
    for n in range(len(hfcs)):
        hfc_pcs_cu[n], _ = hfc2pcs(hfcs[n], chi_cu, '1H')

    # Parse ORCA cube and pad the density with zeros to avoid PBC effects
    pad_size = 2
    density, ext = ocparse(demodata_path('spindens', 'cu_porph_sd120.spindens.3d'), pad_size)[:2]

    # Compute extents for original density without padding
    zoom_vol = np.array(
        [
            pad_size / (2 * pad_size + 1),
            (pad_size + 1) / (2 * pad_size + 1),
            pad_size / (2 * pad_size + 1),
            (pad_size + 1) / (2 * pad_size + 1),
            pad_size / (2 * pad_size + 1),
            (pad_size + 1) / (2 * pad_size + 1),
        ]
    )

    # Draw the probability density schematic
    zoom_den, zoom_ext = zoom_3d(density, ext, zoom_vol)
    kfigure()
    volplot(zoom_den, zoom_ext, [0.05, 0.05])
    molplot(props['std_geom'], [])

    # Solve Kuprov equation
    pde_pcs_cu, pcs_cube = kpcs(density, chi_cu, ext, nxyz, 'fft')

    # Compare HFC PCS with PDE PCS
    print('Pseudocontact shifts [hfc, pde], ppm')
    print(np.column_stack([hfc_pcs_cu, pde_pcs_cu]))

    # Plot the PCS field schematic
    zoom_pcs, zoom_ext = zoom_3d(pcs_cube, ext, zoom_vol)
    kfigure()
    volplot(zoom_pcs, zoom_ext, [0.02, 0.02])
    molplot(props['std_geom'], [])
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        zoom_den=zoom_den,
        props_std_geom=props['std_geom'],
        zoom_pcs=zoom_pcs,
        hfc_pcs_cu=hfc_pcs_cu,
        pde_pcs_cu=pde_pcs_cu,
    )


if __name__ == '__main__':
    porphyrin_example_3()
