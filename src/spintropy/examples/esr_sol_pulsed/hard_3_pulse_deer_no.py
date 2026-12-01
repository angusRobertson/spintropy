"""
Nitroxide spin label DEER experiment at X-band. Two nitroxide radicals
are positioned at a distance of 25 Angstroms.

The numerical calculation is done by brute-force time propaga-
tion and numerical powder averaging, including g-factor orien-
tation effects on the dipolar coupling. Nitroxide g-tensor is
from http://dx.doi.org/10.1063/1.1697233

Translated from hard_3_pulse_deer_no.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    deer_3p_hard_deer,
    kfigure,
    kgrid,
    kxlabel,
    operator,
    powder,
    spinach_capture,
    state,
)


@add_citation('Griffith1965', 'Nitroxide g and hyperfine tensors')
def hard_3_pulse_deer_no():
    """Nitroxide spin label DEER experiment at X-band."""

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
    parameters['coil_prob'] = state(spin_system, ['L-'], [0])
    parameters['stepsize'] = 1e-8
    parameters['nsteps'] = 100
    parameters['spins'] = ['E']
    parameters['ex_prob'] = operator(spin_system, ['Lx'], [0])
    parameters['ex_pump'] = operator(spin_system, ['Lx'], [1])
    parameters['output'] = 'brief'
    parameters['grid'] = 'rep_2ang_3200pts_sph'

    # Pulse sequence
    deer = powder(spin_system, deer_3p_hard_deer, parameters, 'deer')

    # Build the time axis
    time_axis = np.linspace(0, parameters['stepsize'] * parameters['nsteps'], parameters['nsteps'] + 1)

    # Plotting
    kfigure()
    plt.plot(1e6 * time_axis, np.imag(deer['deer_trace']))
    kxlabel('time, microseconds')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    plt.show()

    spinach_capture(time_axis=time_axis, deer_deer_trace=deer['deer_trace'])


if __name__ == '__main__':
    hard_3_pulse_deer_no()
