"""
Three-pulse DEER on a Cu(II)-Cu(II) system in a linked porphyrin
complex with a strong exchange coupling between the electrons. A
distribution in the exchange coupling is summed over.

The calculation is done by brute-force time propagation and
numerical powder averaging in Liouville space.

Translated from hard_3_pulse_deer_exchange.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    sabine.richert@chem.ox.ac.uk
    christiane.timmel@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    deer_3p_hard_deer,
    gaussfun,
    kfigure,
    kgrid,
    kxlabel,
    operator,
    powder,
    spinach_capture,
    state,
)


def hard_3_pulse_deer_exchange():
    """Three-pulse DEER on Cu(II)-Cu(II) with exchange coupling distribution."""

    # Generate the distribution
    j_values = np.linspace(6e6, 20e6, 20)
    weights = gaussfun(j_values - 13.1e6, 4.2622e6)
    weights = weights / np.sum(weights)
    answer = 0

    # Run the averaging
    for n in range(len(weights)):
        # Hush up
        sys = {}
        sys['output'] = 'hush'

        # Magnet field
        sys['magnet'] = 1.2132

        # Isotopes
        sys['isotopes'] = ['E', 'E']

        # Zeeman interactions
        inter = {}
        inter['zeeman'] = {'eigs': [None, None], 'euler': [None, None]}
        inter['zeeman']['eigs'][0] = [2.050, 2.050, 2.195]
        inter['zeeman']['euler'][0] = [0, 0, 0]
        inter['zeeman']['eigs'][1] = [2.050, 2.050, 2.195]
        inter['zeeman']['euler'][1] = [0, 0, 0]

        # Exchange coupling
        inter['coupling'] = {'scalar': [[None, None], [None, None]]}
        inter['coupling']['scalar'][0][1] = j_values[n]

        # Coordinates
        inter['coordinates'] = [[0.00, 0.00, 0.00], [24.50, 0.00, 0.00]]

        # Basis set
        bas = {}
        bas['formalism'] = 'sphten-liouv'
        bas['approximation'] = 'none'

        # Disable trajectory level SSR algorithms
        sys['disable'] = ['hygiene', 'trajlevel']

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Sequence parameters
        parameters = {}
        parameters['rho0'] = state(spin_system, 'Lz', 'E')
        parameters['coil_prob'] = state(spin_system, ['L-'], [0])
        parameters['stepsize'] = 1e-8 / 4
        parameters['nsteps'] = 4 * 50
        parameters['spins'] = ['E']
        parameters['ex_prob'] = operator(spin_system, ['Lx'], [0])
        parameters['ex_pump'] = operator(spin_system, ['Lx'], [1])
        parameters['output'] = 'brief'
        parameters['grid'] = 'rep_2ang_400pts_sph'

        # Pulse sequence
        deer = powder(spin_system, deer_3p_hard_deer, parameters, 'deer-zz')

        # Add to the total
        answer = answer + weights[n] * deer['deer_trace']

    # Build time axis
    time_axis = np.linspace(0, parameters['stepsize'] * parameters['nsteps'], parameters['nsteps'] + 1)

    # Plotting
    kfigure()
    plt.plot(1e6 * time_axis, np.imag(np.asarray(answer).ravel()))
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, microseconds')
    plt.show()

    spinach_capture(time_axis=time_axis, answer=answer)


if __name__ == '__main__':
    hard_3_pulse_deer_exchange()
