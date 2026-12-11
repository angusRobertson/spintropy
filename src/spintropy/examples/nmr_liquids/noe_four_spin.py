"""
Inversion-recovery NOE effect spectrum on a simple four-spin system, with
the rightmost proton signal inverted and a pulse-acquire experiment per-
formed after a very long (five seconds) mixing time. Sequential NOE hops
with alternating signs are clearly visible in the result.

Translated from noe_four_spin.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift
import scipy.sparse as sps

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
    kylabel,
    liquid,
    operator,
    plot_1d,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def noe_four_spin():
    """Inversion-recovery NOE effect on a simple four-spin system."""

    # Set the spin system
    sys = {}
    sys['isotopes'] = ['1H', '1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [1.0, 2.0, 3.0, 4.0]}
    n = 4
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 10
    inter['coupling']['scalar'][1][2] = 10
    inter['coupling']['scalar'][2][3] = 10
    inter['coordinates'] = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, 6.0]]

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'kite'
    inter['temperature'] = 298
    inter['tau_c'] = [200e-12]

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
    Lz1 = state(spin_system, ['Lz'], [0])
    rho = rho_eq - 2 * Lz1 * (Lz1.conj().T @ rho_eq)[0, 0] / sps.linalg.norm(Lz1) ** 2

    # Evolve for five seconds under the relaxation superoperator
    rho = evolution(spin_system, 1j * R, [], rho, 5.0, 1, 'final')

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
    parameters['offset'] = 1400
    parameters['sweep'] = 4500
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
    scale_figure(np.array([2.0, 0.85]))
    plt.xlim([0.8, 4.2])
    plt.gca().xaxis.set_inverted(True)
    kylabel('intensity, a.u.')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    noe_four_spin()
