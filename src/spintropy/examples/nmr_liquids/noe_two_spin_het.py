"""
Nuclear Overhauser effect in a heteronuclear two-spin system in
the short correlation time case.

Translated from noe_two_spin_het.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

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


def noe_two_spin_het():
    """Nuclear Overhauser effect in a heteronuclear two-spin system."""

    # Set the spin system
    sys = {}
    sys['isotopes'] = ['1H', '13C']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0, 0.0]}
    inter['coordinates'] = [[0.00, 0.00, 0.00], [0.00, 0.00, 1.03]]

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
    inter['tau_c'] = [100e-12]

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

    # Start in a state with proton spin inverted
    Lz1 = state(spin_system, ['Lz'], [0])
    rho = rho_eq - 2 * Lz1 * (Lz1.conj().T @ rho_eq)[0, 0] / sps.linalg.norm(Lz1) ** 2

    # Compute the evolution trajectory
    coil = sps.hstack([state(spin_system, ['Lz'], [0]), state(spin_system, ['Lz'], [1])])
    answer = evolution(spin_system, 1j * R, coil, rho, 1e-2, 400, 'multichannel')

    # Plot the longitudinal magnetization
    kfigure()
    plt.plot(np.linspace(0, 4, 401), np.real(answer).T)
    kxlabel('time, seconds')
    kgrid()
    kylabel(r'$S_{\mathrm{Z}}$ expectation value')
    klegend(['Proton', 'Carbon'], loc='best')
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    noe_two_spin_het()
