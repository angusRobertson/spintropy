"""
Inversion-recovery NOE effect spectrum on strychnine, with the rightmost
proton signal inverted and a pulse-acquire experiment performed after a
500 ms mixing time.

Translated from noe_strychnine.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps
from numpy.fft import fft, fftshift

from spintropy import (
    apodisation,
    assume,
    basis,
    create,
    equilibrium,
    evolution,
    hamiltonian,
    hp_acquire,
    kfigure,
    liquid,
    operator,
    plot_1d,
    relaxation,
    spinach_capture,
    state,
    strychnine,
)

import matplotlib.pyplot as plt


def noe_strychnine():
    """Inversion-recovery NOE effect on strychnine."""

    # Read the spin system properties
    sys, inter = strychnine(['1H'])

    # Magnet field
    sys['magnet'] = 14.1

    # Disable Krylov propagation
    sys['disable'] = ['krylov']

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 3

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

    # Build the relaxation superoperator
    R = relaxation(spin_system)

    # Get thermal equilibrium state
    H, Q = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)
    rho_eq = equilibrium(spin_system, H)

    # Start in a state with one spin inverted
    Lz9 = state(spin_system, ['Lz'], [8])
    rho = rho_eq - 2 * Lz9 * (Lz9.conj().T @ rho_eq)[0, 0] / sps.linalg.norm(Lz9) ** 2

    # Evolve for 500 ms under the relaxation superoperator
    rho = evolution(spin_system, 1j * R, [], rho, 0.5, 1, 'final')

    # Subtract the non-perturbed state
    rho = rho - rho_eq

    # Set up a pulse-acquire sequence with the resulting state set as initial
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = rho
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['pulse_op'] = operator(spin_system, 'Ly', '1H')
    parameters['pulse_angle'] = np.pi / 2
    parameters['decouple'] = []
    parameters['offset'] = 2800
    parameters['sweep'] = 6500
    parameters['npoints'] = 8192
    parameters['zerofill'] = 65536
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, hp_acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    noe_strychnine()
