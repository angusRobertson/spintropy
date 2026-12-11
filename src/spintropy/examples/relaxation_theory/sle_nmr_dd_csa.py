"""
15N-1H DD-CSA cross-correlation in a protein amide bond
spin system using SLE formalism and Redfield relaxation
theory.

Translated from sle_nmr_dd_csa.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    gridfree,
    kfigure,
    ktitle,
    kylabel,
    liquid,
    plot_1d,
    slowpass,
    spinach_capture,
    state,
)


def sle_nmr_dd_csa():
    """SLE vs Redfield comparison for 15N-1H DD-CSA cross-correlation."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['15N', '1H']}
    inter = {
        'zeeman': {
            'matrix': [
                np.array([[14.89, 34.35, 0.00], [34.35, 145.74, 0.00], [0.00, 0.00, 150.51]]),
                np.array([[30.75, 1.31, 0.00], [1.31, 22.65, 0.00], [0.00, 0.00, 11.80]]),
            ]
        }
    }
    inter['coupling'] = {'scalar': [[None, None], [None, None]]}
    inter['coupling']['scalar'][0][1] = 10
    inter['coordinates'] = [np.array([-0.451455, -0.678015, 0.000000]), np.array([-1.475290, -0.641823, 0.000000])]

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
    parameters['tau_c'] = 5e-9
    parameters['rho0'] = state(spin_system, 'L+', '15N')
    parameters['coil'] = state(spin_system, 'L+', '15N')
    parameters['decouple'] = []
    parameters['spins'] = ['15N']
    parameters['sweep'] = [-0.633e4, -0.629e4]
    parameters['npoints'] = 2048
    parameters['axis_units'] = 'Hz'

    # SLE simulation
    spectrum_sle = gridfree(spin_system, slowpass, parameters, 'nmr')

    # SLE plotting
    kfigure()
    plt.subplot(1, 2, 1)
    plot_1d(spin_system, np.real(spectrum_sle), parameters)
    ktitle('SLE')
    kylabel('amplitude, a.u.')

    # BRW parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [5e-9]

    # BRW housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # BRW parameters
    parameters['spins'] = ['15N']
    parameters['rho0'] = state(spin_system, 'L+', '15N')
    parameters['coil'] = state(spin_system, 'L+', '15N')
    parameters['sweep'] = [-0.633e4, -0.629e4]
    parameters['npoints'] = 2048
    parameters['axis_units'] = 'Hz'

    # BRW simulation
    spectrum_brw = liquid(spin_system, slowpass, parameters, 'nmr')

    # BRW plotting
    plt.subplot(1, 2, 2)
    plot_1d(spin_system, np.real(spectrum_brw), parameters)
    ktitle('BRW')

    plt.show()

    spinach_capture(spectrum_sle=spectrum_sle, spectrum_brw=spectrum_brw)


if __name__ == '__main__':
    sle_nmr_dd_csa()
