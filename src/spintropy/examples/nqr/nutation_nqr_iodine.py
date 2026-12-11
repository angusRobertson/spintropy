"""
Powder NQR nutation curve for a system with a single 127I nucleus.

Translated from nutation_nqr_iodine.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import (
    basis,
    create,
    eeqq2nqi,
    kfigure,
    ktitle,
    kxlabel,
    nqr_pa,
    num2str,
    operator,
    powder,
    scale_figure,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def nutation_nqr_iodine():
    """Powder NQR nutation curve for a system with a single 127I nucleus."""

    # System specification
    sys = {'magnet': 0, 'isotopes': ['127I']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(560e6, 0.01, 5 / 2, [0, 0, 0])

    # Formalism and basis
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['damp_rate'] = 1e5
    inter['rlx_keep'] = 'labframe'
    inter['equilibrium'] = 'zero'
    inter['temperature'] = 298

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {}
    parameters['spins'] = ['127I']
    parameters['needs'] = ['aniso_eq']
    parameters['sweep'] = [83.5e6, 84.5e6]
    parameters['npoints'] = 512
    parameters['grid'] = 'rep_2ang_200pts_sph'
    parameters['coil'] = state(spin_system, 'L+', '127I')
    # KEEP: 51130be9056d8b19b7fc39
    parameters['Lx'] = operator(spin_system, 'Lx', '127I')
    parameters['Ly'] = operator(spin_system, 'Ly', '127I')
    parameters['rf_frq'] = 84.0e6
    parameters['rf_pwr'] = 2 * np.pi * 1e5

    # Get a figure started
    kfigure()
    scale_figure(np.array([2, 1]))

    # Loop over the pulse durations
    for n in range(1, 11):
        # Set pulse duration
        params = dict(parameters)
        params['rf_dur'] = 5e-7 * n

        # Run the simulation
        spectrum = powder(spin_system, nqr_pa, params, 'labframe')

        # Demodulate the transmitter offset
        spectrum = np.exp(-1j * (2 * np.pi * parameters['rf_frq']) * params['rf_dur']) * spectrum

        # Plotting
        frq_axis = np.linspace(parameters['sweep'][0], parameters['sweep'][1], parameters['npoints'])
        ax = plt.subplot(1, 10, n)
        ax.plot(1e-6 * frq_axis, np.imag(spectrum))
        ktitle(num2str(n / 2) + ' $\\mu$s')
        kxlabel('MHz')
        ax.set_xmargin(0.0)
        # KEEP: c5f5fc0643a53171e59dc4
        ax.set_ylim([-3.0059e-5, 3.0059e-5])
        ax.set_yticks([])

    plt.show()

    spinach_capture(frq_axis=frq_axis, spectrum=spectrum)


if __name__ == '__main__':
    nutation_nqr_iodine()
