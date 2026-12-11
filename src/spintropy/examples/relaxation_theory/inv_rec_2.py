"""
An example of inversion recovery experiment simulation
for a strychnine spin system.

Translated from inv_rec_2.m

Calculation time: minutes.

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    assume,
    basis,
    create,
    equilibrium,
    evolution,
    hamiltonian,
    kfigure,
    ktitle,
    num2str,
    operator,
    plot_1d,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
    step,
    strychnine,
)


def inv_rec_2():
    """Inversion recovery experiment for strychnine."""

    # Read the spin system properties
    sys, inter = strychnine(['1H'])

    # Magnet field
    sys['magnet'] = 14.1

    # Disable Krylov propagation
    sys['disable'] = ['krylov']

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'connectivity': 'scalar_couplings', 'prox_level': 3}

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'kite'
    inter['temperature'] = 298
    inter['tau_c'] = [200e-12]

    # Proximity cut-off
    sys['tols'] = {'prox_cutoff': 4.0}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Acquisition parameters, offset in Hz
    parameters = {}
    parameters['sweep'] = 6500
    parameters['npoints'] = 8192
    parameters['zerofill'] = 65536
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'
    parameters['offset'] = 2800

    # Set up different recovery delays, seconds
    mixing_time = [0.01, 0.1, 0.5, 1, 5, 10]

    # Isotropic thermal equilibrium
    parameters['rho_eq'] = equilibrium(spin_system)

    # Detection state
    parameters['coil'] = state(spin_system, 'L+', '1H')

    # Rotating frame Liouvillian
    H_nmr, _ = hamiltonian(assume(spin_system, 'nmr'))
    L = H_nmr + 1j * relaxation(spin_system)

    # Pulse operator
    Ly = operator(spin_system, 'Ly', '1H')

    # Get figure going
    kfigure()
    scale_figure(np.array([2.5, 1.8]))

    # Set up loop
    for n in range(len(mixing_time)):
        # Run different recovery delays
        tau = mixing_time[n]

        # Apply the 180 degree inversion pulse
        rho = step(spin_system, Ly, parameters['rho_eq'], np.pi)

        # Evolution
        rho = evolution(spin_system, L, [], rho, tau, 1, 'final')

        # Apply the 90 degree pulse
        rho = step(spin_system, Ly, rho, np.pi / 2)

        # Acquisition
        fid = evolution(
            spin_system, L, parameters['coil'], rho, 1 / parameters['sweep'], parameters['npoints'] - 1, 'observable'
        )

        # Apodisation
        fid = apodisation(spin_system, fid, [['exp', 5]])

        # Fourier transform
        spectrum = fftshift(fft(fid, parameters['zerofill']))

        # Plotting
        plt.subplot(2, 3, n + 1)
        plot_1d(spin_system, np.real(spectrum), parameters)
        ktitle(f'recovery delay = {num2str(mixing_time[n])}s')

    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    inv_rec_2()
