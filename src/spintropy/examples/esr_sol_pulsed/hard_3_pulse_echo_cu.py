"""
Three-pulse DEER echo on a Cu(II)-NO two electron system at X-band.

The calculation is done by brute-force time propagation and numerical
powder averaging in Liouville space.

Translated from hard_3_pulse_echo_cu.m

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
    deer_3p_hard_echo,
    kfigure,
    kgrid,
    kxlabel,
    operator,
    powder,
    spinach_capture,
    state,
)


def hard_3_pulse_echo_cu():
    """Three-pulse DEER echo on a Cu(II)-NO two electron system at X-band."""

    # Spin system parameters
    sys = {}
    sys['magnet'] = 0.33
    sys['isotopes'] = ['E', 'E']
    inter = {}
    inter['zeeman'] = {
        'eigs': [np.array([2.056, 2.056, 2.205]), np.array([2.009, 2.006, 2.003])],
        'euler': [[0, 0, 0], [0, 0, 0]],
    }
    inter['coordinates'] = [[0, 0, 0], [20, 0, 0]]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Disable trajectory level SSR algorithms
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['ex_prob'] = (operator(spin_system, ['L+'], [0]) + operator(spin_system, ['L-'], [0])) / 2
    parameters['ex_pump'] = (operator(spin_system, ['L+'], [1]) + operator(spin_system, ['L-'], [1])) / 2
    parameters['spins'] = ['E']
    parameters['ta'] = 2.0e-7
    parameters['tb'] = 1.0e-7
    parameters['tc'] = 2.5e-8
    parameters['nsteps'] = 256
    parameters['grid'] = 'rep_2ang_1600pts_sph'

    # Pulse sequence
    echo = powder(spin_system, deer_3p_hard_echo, parameters, 'deer')

    # Build the time axis
    time_axis = np.linspace(-parameters['tc'] / 2, +parameters['tc'] / 2, parameters['nsteps'] + 1)

    # Plotting
    kfigure()
    plt.plot(1e6 * time_axis, np.imag(echo))
    kgrid()
    kxlabel('time, microseconds')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.show()

    spinach_capture(time_axis=time_axis, echo=echo)


if __name__ == '__main__':
    hard_3_pulse_echo_cu()
