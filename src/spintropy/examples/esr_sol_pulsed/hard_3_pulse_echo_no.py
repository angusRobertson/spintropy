"""
DEER spin echo for a pair of nitroxide radicals at X-band. Two nit-
roxide radicals are positioned at a distance of 25 Angstroms.

The calculation is done by brute-force time propagation and numerical
powder averaging in Liouville space. Nitroxide g-tensor data comes
from http://dx.doi.org/10.1063/1.1697233

Translated from hard_3_pulse_echo_no.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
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


@add_citation('Griffith1965', 'Nitroxide g and hyperfine tensors')
def hard_3_pulse_echo_no():
    """DEER spin echo for a pair of nitroxide radicals at X-band."""

    # Spin system properties
    sys = {}
    sys['magnet'] = 0.33
    sys['isotopes'] = ['E', 'E']
    inter = {}
    inter['zeeman'] = {'eigs': [None, None], 'euler': [None, None]}
    inter['zeeman']['eigs'][0] = [2.0089, 2.0061, 2.0027]
    inter['zeeman']['eigs'][1] = [2.0089, 2.0061, 2.0027]
    inter['zeeman']['euler'][0] = [1.0, 2.0, 3.0]
    inter['zeeman']['euler'][1] = [3.0, 1.0, 2.0]
    inter['coordinates'] = [[0.00, 0.00, 0.00], [25.00, 0.00, 0.00]]

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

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
    parameters['ta'] = 1.0e-6
    parameters['tb'] = 0.5e-6
    parameters['tc'] = 0.5e-6
    parameters['nsteps'] = 256
    parameters['grid'] = 'rep_2ang_3200pts_sph'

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
    hard_3_pulse_echo_no()
