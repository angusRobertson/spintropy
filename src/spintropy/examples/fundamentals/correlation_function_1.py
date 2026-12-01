"""
Computes rotational correlation functions using a Monte-Carlo method and
compares them to the analytical results returned by Spinach kernel for
the following correlation function:

                   G(L,k,m,p,q)=<D{L}(k,m)*D{L}(p,q)'>

The sigma parameters refer to the rates of rotation and the four indices
to the Wigner functions being correlated. Isotropic rotational diffusion
tested here.

Translated from correlation_function_1.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import itertools

import numpy as np
from numpy.fft import ifftshift
from scipy.linalg import expm
from scipy.signal import correlate

from spintropy import create, basis, corrfun, kfigure, kgrid, klegend, kxlabel, kylabel, parfor
from spintropy.examples.fundamentals.dcm_to_wigner import dcm_to_wigner

import matplotlib.pyplot as plt


def correlation_function_1():
    """Rotational correlation function: isotropic diffusion, Monte-Carlo vs analytical."""

    # Set testing parameters
    sigma_iso = 0.1
    L = 2
    k_idx, m_idx, p_idx, q_idx = -1, 2, -1, 2

    # Convert indices from [-L,L] to [0, 2*L]
    k = L + k_idx
    m = L + m_idx
    p = L + p_idx
    q = L + q_idx

    # -- Numerical Monte-Carlo calculation --

    # Number of points and lags
    npoints = int(1e6)
    nlags = 300

    # Generate the angle track
    angles = np.random.randn(3, npoints)

    # Preallocate and start DCM trajectory
    DCMT = np.zeros((3, 3, npoints))
    DCM = np.eye(3)

    # Loop over Monte-Carlo steps
    for n in range(npoints):
        print(f'Monte-Carlo step {n + 1} / {npoints}', end='\r')

        # Store the step
        DCMT[:, :, n] = DCM

        # Generate and apply a random rotation
        R_gen = (
            sigma_iso * np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0]]) * angles[0, n]
            + sigma_iso * np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]]) * angles[1, n]
            + sigma_iso * np.array([[0, 0, 0], [0, 0, 1], [0, -1, 0]]) * angles[2, n]
        )
        DCM = DCM @ expm(R_gen)

    # Convert DCMs into Wigner functions
    W = np.zeros((2 * L + 1, 2 * L + 1, npoints), dtype=complex)

    # Report progress from the client process
    # DIV: 9002eabe043dd580b04c27
    steps = itertools.count(1)

    def report():
        print(f'Converting DCM to Wigner functions, step {next(steps)} / {npoints}', end='\r')

    wigners = parfor(dcm_to_wigner, range(npoints), (DCMT, L), progress=report)

    # Fill the Wigner trajectory
    # KEEP: 9ad04c67c4826e6ff2e801
    for n in range(npoints):
        W[:, :, n] = wigners[n]

    # Get Monte-Carlo correlation function
    sig_a = W[k, m, :]
    sig_b = W[p, q, :]
    cf_full = correlate(sig_a, sig_b, mode='full')
    cf_full = cf_full / np.sqrt(np.sum(np.abs(sig_a) ** 2) * np.sum(np.abs(sig_b) ** 2))
    mid = npoints - 1
    cf_mc = cf_full[mid - nlags : mid + nlags + 1]
    lags = np.arange(-nlags, nlags + 1)
    cf_mc = (1 / (2 * L + 1)) * ifftshift(cf_mc)
    lags = ifftshift(lags)

    # -- Analytical Spinach calculation --

    # Create a dummy spin system
    sys = {'magnet': 0, 'isotopes': ['G']}
    inter = {
        'relaxation': ['redfield'],
        'rlx_keep': 'labframe',
        'equilibrium': 'zero',
        'tau_c': [1 / (3 * sigma_iso**2)],
    }
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get the analytical correlation function (corrfun takes one-based indices)
    weights, rates, _ = corrfun(spin_system, L, k + 1, m + 1, p + 1, q + 1)
    cf_an = np.zeros(nlags)
    for i in range(len(weights[0])):
        cf_an += weights[0][i] * np.exp(rates[0][i] * np.arange(nlags))

    # Plotting
    kfigure()
    ax = plt.gca()
    ax.plot(lags[:nlags], np.real(cf_mc[:nlags]), 'ro')
    ax.plot(lags[:nlags], cf_an, 'b-')
    ax.set_xmargin(0.0)
    kgrid(ax=ax)
    kylabel('correlation function', ax=ax)
    kxlabel('lag, points', ax=ax)
    # DIV: a6c71c282b20edac5aa5c0
    klegend(['Monte-Carlo', 'Spintropy'], loc='best')
    plt.show()


if __name__ == '__main__':
    correlation_function_1()
