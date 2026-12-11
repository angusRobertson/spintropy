"""
Zero-quantum beats in the Overhauser effect in a strongly
coupled two-spin system.

Translated from noe_zq_beats.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    cthiele@thielelab.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import scipy.sparse as sps

from spintropy import (
    assume,
    basis,
    create,
    equilibrium,
    evolution,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    relaxation,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def noe_zq_beats():
    """Zero-quantum beats in the Overhauser effect."""

    # Set the spin system: shifts in ppm, couplings in Hz, coordinates in Angstrom
    sys = {}
    sys['isotopes'] = ['1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0, 0.01]}
    inter['coupling'] = {'scalar': [[0.0, 3.0], [0.0, 0.0]]}
    inter['coordinates'] = [[0.00, 0.00, 0.00], [0.00, 0.00, 2.00]]

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'secular'
    inter['temperature'] = 298
    inter['tau_c'] = [1e-9]

    # Proximity cut-off
    sys['tols'] = {'prox_cutoff': 4.0}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Build the Liouvillian
    H, Q = hamiltonian(assume(spin_system, 'nmr'), compute_aniso=True)
    L = H + 1j * relaxation(spin_system)

    # Get thermal equilibrium state
    H_lab, Q_lab = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)
    rho_eq = equilibrium(spin_system, H_lab)

    # Start in a state with one spin inverted
    Lz1 = state(spin_system, ['Lz'], [0])
    rho = rho_eq - 2 * Lz1 * (Lz1.conj().T @ rho_eq)[0, 0] / sps.linalg.norm(Lz1) ** 2

    # Compute the evolution trajectory
    coil = sps.hstack([state(spin_system, ['Lz'], [0]), state(spin_system, ['Lz'], [1])])
    answer = evolution(spin_system, L, coil, rho, 1e-2, 1000, 'multichannel')

    # Plot the longitudinal magnetization
    kfigure()
    plt.plot(np.linspace(0, 10, 1001), np.real(answer).T)
    kxlabel('time, seconds')
    kgrid()
    kylabel(r'$S_{\rm{Z}}$ expectation value')
    klegend(['Proton A', 'Proton B'], loc='best')
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    noe_zq_beats()
