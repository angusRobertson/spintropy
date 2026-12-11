"""
Comparison between nitroxide simulation using SLE formalism
and Redfield relaxation theory.

Translated from sle_esr_nitroxide_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import matplotlib.pyplot as plt
import numpy as np

from spintropy.demodata import demodata_path
from spintropy import (
    basis,
    create,
    fdvec,
    g2spinach,
    gparse,
    gridfree,
    kfigure,
    ktitle,
    liquid,
    plot_1d,
    slowpass,
    spinach_capture,
    state,
)


def sle_esr_nitroxide_1():
    """SLE vs Redfield comparison for nitroxide ESR."""

    # Spin system properties
    options = {'no_xyz': 1}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'nitroxide.log')),
        [['E', 'E'], ['N', '14N']],
        [0, 0],
        options,
    )

    # Magnet induction
    sys['magnet'] = 3.5

    # Proximity cut-off
    sys['tols'] = {'prox_cutoff': 4.0}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # SLE housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # SLE parameters
    parameters = {}
    parameters['max_rank'] = 10
    parameters['tau_c'] = 5e-11
    parameters['rho0'] = state(spin_system, 'L+', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['decouple'] = []
    parameters['spins'] = ['E']
    parameters['sweep'] = [-3e8, -1e8]
    parameters['npoints'] = 1024
    parameters['zerofill'] = 1024
    parameters['axis_units'] = 'GHz-labframe'
    parameters['invert_axis'] = 1

    # SLE simulation
    spectrum_sle = gridfree(spin_system, slowpass, parameters, 'esr')
    spectrum_sle = fdvec(spectrum_sle, 5, 1)

    # SLE plotting
    kfigure()
    ax1 = plt.subplot(1, 2, 1)
    plot_1d(spin_system, np.real(spectrum_sle), parameters)
    ktitle('SLE', ax=ax1)

    # BRW parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [5e-11]

    # BRW housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # BRW parameters
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'L+', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['sweep'] = [-3e8, -1e8]
    parameters['npoints'] = 1024
    parameters['zerofill'] = 1024
    parameters['axis_units'] = 'GHz-labframe'

    # BRW simulation
    spectrum_brw = liquid(spin_system, slowpass, parameters, 'esr')
    spectrum_brw = fdvec(spectrum_brw, 5, 1)

    # BRW plotting
    ax2 = plt.subplot(1, 2, 2)
    plot_1d(spin_system, np.real(spectrum_brw), parameters)
    ktitle('BRW', ax=ax2)

    plt.show()

    spinach_capture(spectrum_sle=spectrum_sle, spectrum_brw=spectrum_brw)


if __name__ == '__main__':
    sle_esr_nitroxide_1()
