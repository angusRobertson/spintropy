"""
Simple calculation of the PCS field of a Gaussian distribution of the
electron probability density.

Translated from gau_density.m

MATLAB implementation author(s):

    g.t.p.charnock@oerc.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import euler2dcm, kfigure, kgrid, kpcs, ktitle, spinach_capture, volplot


def gau_density():
    """PCS field of a Gaussian electron probability density."""

    # Set problem dimensions
    dim = 100
    ext_val = 10
    sigma = 0.5

    # Get a 3D grid
    lin = np.linspace(-ext_val, ext_val, dim)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing='ij')

    # Pick a reasonable susceptibility tensor
    R = euler2dcm(np.pi / 4, np.pi / 5, np.pi / 6)
    chi = R @ np.diag([-0.1, -0.2, 0.3]) @ R.T

    # Get electron distribution
    probden = (1 / np.sqrt((2 * np.pi) ** 3 * sigma**3)) * np.exp(-(X**2 + Y**2 + Z**2) / (2 * sigma))

    # Solve Kuprov equation
    ext = np.array([-ext_val, ext_val, -ext_val, ext_val, -ext_val, ext_val])
    _, pcs_3d = kpcs(probden, chi, ext, np.array([[0, 0, 0]]), 'fft')

    # Plot the solution
    kfigure()
    volplot(pcs_3d, ext)
    kgrid()
    ktitle('PCS field')
    plt.show()

    spinach_capture(pcs_3d=pcs_3d)


if __name__ == '__main__':
    gau_density()
