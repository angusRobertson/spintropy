"""
Computes the following rotational correlation function

               G(k,m,p,q)=<R(k,m)*R(p,q)>

where R is the 3D Cartesian rotation matrix, using the
Monte-Carlo method.

Translated from correlation_function_5.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import ifftshift
from scipy.linalg import expm
from scipy.signal import correlate

from spintropy import kfigure, kgrid, klegend, kxlabel, kylabel

import matplotlib.pyplot as plt


def correlation_function_5():
    """Rotation matrix element correlation function via Monte-Carlo."""

    # Set testing parameters
    sigma_iso = 0.2
    k, m, p, q = 1, 2, 1, 2

    # Set number of points
    npoints = int(1e6)
    nlags = 300

    # Generate angle track
    angles = np.random.randn(3, npoints)

    # Preallocate rotation matrix array
    R = np.zeros((3, 3, npoints))
    R[:, :, 0] = np.eye(3)

    # Loop over Monte-Carlo steps
    for n in range(1, npoints):
        # Generate a random rotation
        R_gen = (
            np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0]]) * angles[0, n]
            + np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]]) * angles[1, n]
            + np.array([[0, 0, 0], [0, 0, 1], [0, -1, 0]]) * angles[2, n]
        )
        R[:, :, n] = R[:, :, n - 1] @ expm(sigma_iso * R_gen)

    # Get Monte-Carlo correlation function
    sig_a = R[k, m, :]
    sig_b = R[p, q, :]
    cf_full = correlate(sig_a, sig_b, mode='full')
    cf_full = cf_full / np.sqrt(np.sum(np.abs(sig_a) ** 2) * np.sum(np.abs(sig_b) ** 2))
    mid = npoints - 1
    cf_mc = cf_full[mid - nlags : mid + nlags + 1]
    lags = np.arange(-nlags, nlags + 1)
    cf_mc = (1 / 3) * ifftshift(cf_mc)
    lags = ifftshift(lags)

    # Plotting
    kfigure()
    plt.plot(lags[:nlags], np.real(cf_mc[:nlags]), 'b-')
    plt.gca().set_xmargin(0.0)
    kgrid()
    kxlabel('lag, points')
    kylabel('correlation function')
    klegend(['Monte-Carlo'], loc='best')
    plt.show()


if __name__ == '__main__':
    correlation_function_5()
