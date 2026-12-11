"""
Recovery of an RF field distribution from a nutation curve measured
with the same coil used for excitation and detection. A proton en-
semble is driven on-resonance by a bimodal distribution of RF field
amplitudes; following the reciprocity principle, the detected sig-
nal of every ensemble member is weighted by its own RF field ampli-
tude. The transverse magnetisation components are combined into a
complex nutation curve, a receiver phase is applied, noise is add-
ed, and nutation_dist is called with a user-specified Tikhonov
regularisation parameter to recover the true nutation frequency
distribution with the reception weight divided out.

Translated from nutation_dist_test.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

import matplotlib.pyplot as plt

from spintropy import (
    assume,
    basis,
    create,
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    nutation_dist,
    operator,
    state,
)


def nutation_dist_test():
    """Recovery of an RF field distribution from a nutation curve."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H']

    # Magnet field
    sys['magnet'] = 14.1

    # Chemical shift
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}

    # No console output
    sys['output'] = 'hush'

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Initial and observable states
    rho = state(spin_system, 'Lz', '1H')
    coil_x = state(spin_system, 'Lx', '1H')
    coil_y = state(spin_system, 'Ly', '1H')

    # RF field operator
    Lx = operator(spin_system, 'Lx', '1H')

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Bimodal RF field distribution in rad/s
    b1_freq = 2 * np.pi * np.linspace(25e3, 65e3, 201)
    b1_dist = 0.8 * np.exp(-((b1_freq - 2 * np.pi * 50e3) ** 2) / (2 * (2 * np.pi * 3.0e3) ** 2)) + 0.2 * np.exp(
        -((b1_freq - 2 * np.pi * 38e3) ** 2) / (2 * (2 * np.pi * 2.5e3) ** 2)
    )
    b1_dist = b1_dist / np.trapezoid(b1_dist, b1_freq)

    # Probability masses on the RF field grid
    b1_mass = b1_dist * (b1_freq[1] - b1_freq[0])

    # Nutation curve time grid
    dt = 2e-6
    npts = 256

    # Nutation curve accumulator
    # DIV: 160ecacc80404d64e0496b
    curve = np.zeros(npts, dtype=complex)

    # Loop over the RF field ensemble
    for n in range(b1_freq.size):
        # Magnetisation trajectories for the current RF field
        traj = evolution(
            spin_system, H + b1_freq[n] * Lx, sps.hstack([coil_x, coil_y]), rho, dt, npts - 1, 'multichannel'
        )

        # Reciprocity-weighted accumulation of the nutation curve
        curve = curve + b1_mass[n] * b1_freq[n] * (traj[0, :] + 1j * traj[1, :])

    # Receiver phase and gain
    curve = np.exp(1j * 1.9) * curve / np.max(np.abs(curve))

    # Complex measurement noise
    # DIV: 8ac46abae9c5c8b80694d1
    np.random.seed(1)
    curve = curve + 2e-3 * (np.random.randn(npts) + 1j * np.random.randn(npts))

    # Second-derivative Tikhonov regularisation parameter
    # DIV: b0eb86ee41afdf067c9638
    lam = 3e2

    # Nutation frequency distribution recovery
    freq, distr = nutation_dist(curve, dt, lam)

    # Plot the source and recovered distributions
    kfigure()
    plt.plot(b1_freq / (2 * np.pi * 1e3), 2 * np.pi * 1e3 * b1_dist, 'b-')
    plt.plot(freq / (2 * np.pi * 1e3), 2 * np.pi * 1e3 * distr, 'r.')
    kxlabel('nutation frequency, kHz')
    kgrid()
    kylabel('probability density, kHz$^{-1}$')
    klegend(['source distribution', 'recovered distribution'], loc='upper left')

    # DIV: 256072d814421292c26bf1
    plt.show()


if __name__ == '__main__':
    nutation_dist_test()
