"""
Simulation of the pseudocontact shift field of the Europium(III) complex of
1,4,7,10-tetrakis(2-pyridylmethyl)-1,4,7,10-tetraazacyclododecane. The spin
density, the hyperfine couplings and the susceptibility tensor are imported
from a DFT calculation. The partial differential equation used for the delo-
calised model solution is described in:

                   http://dx.doi.org/10.1039/C4CP03106G

One outlier point is due to the presence of contact shift due to the isotro-
pic hyperfine coupling being non-zero for that particular nucleus. Point mo-
del and Kuprov equation do not include contact shifts.

Translated from dft_density.m

MATLAB implementation author(s):

    g.t.p.charnock@oerc.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.io as sio

import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    add_citation,
    gparse,
    hfc2pcs,
    kfigure,
    kgrid,
    kpcs,
    ktitle,
    kxlabel,
    kylabel,
    mat2sphten,
    molplot,
    ppcs,
    sphten2mat,
    spinach_capture,
    volplot,
)


@add_citation('Charnock2014', 'Pseudocontact shift partial differential equation')
def dft_density():
    """PCS field from DFT spin density using Kuprov equation."""

    # Load unpaired electron probability density
    data = sio.loadmat(demodata_path('spindens', 'tetra_py_probden.mat'))
    ext = data['ext'].flatten()
    xyz = data['xyz']
    probden = data['probden']
    dx = data['dx'].item()

    # Load DFT data (HFCs are read in Gauss)
    props = gparse(demodata_path('gaussian', 'tetra_py_dft_run.log'))

    # Normalize probability density
    probden = probden / (np.trapezoid(np.trapezoid(np.trapezoid(probden))) * dx**3)

    # Get susceptibility tensor
    _, _, rank2 = mat2sphten(props['chi'])
    chi = np.real(sphten2mat(0, np.array([0, 0, 0]), rank2))

    # Get point pseudocontact shifts
    pcs_point = ppcs(xyz, np.array([0, 0, 0]), chi)

    # Solve Kuprov equation
    pcs_distr, pcs_3d = kpcs(probden, chi, ext, xyz, 'fft')

    # Get DFT pseudocontact shifts
    pcs_hfc = np.zeros(props['natoms'] - 1)
    for n in range(props['natoms'] - 1):
        # Assign isotopes
        if props['symbols'][n] == 'H':
            isotope = '1H'
        elif props['symbols'][n] == 'C':
            isotope = '13C'
        elif props['symbols'][n] == 'N':
            isotope = '14N'

        # Compute DFT PCS
        pcs_hfc[n], _ = hfc2pcs(props['hfc']['full']['matrix'][n], chi, isotope)

    # Plot DFT against distributed
    kfigure()
    plt.plot(pcs_hfc, pcs_distr, 'ro')
    plt.plot([-5, 5], [-5, 5], 'b-')
    kgrid()
    kxlabel('PCS from HFC tensors, ppm')
    kylabel('PCS from Kuprov eqn, ppm')

    # Plot point against distributed
    kfigure()
    plt.plot(pcs_point, pcs_distr, 'ro')
    plt.plot([-5, 5], [-5, 5], 'b-')
    kgrid()
    kxlabel('PCS from point model, ppm')
    kylabel('PCS from Kuprov eqn, ppm')

    # Plot the distributed solution on a figure of its own
    kfigure()
    pcs_3d_plot = np.sqrt(np.abs(pcs_3d)) * np.sign(pcs_3d)
    volplot(pcs_3d_plot, ext)
    molplot(xyz, [])
    kgrid()
    ktitle('PCS field')
    plt.show()

    spinach_capture(pcs_distr=pcs_distr, pcs_point=pcs_point, pcs_hfc=pcs_hfc)


if __name__ == '__main__':
    dft_density()
