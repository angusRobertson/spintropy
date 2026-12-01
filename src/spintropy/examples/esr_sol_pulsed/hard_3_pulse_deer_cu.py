"""
Three-pulse DEER on a Cu(II)-NO two electron system at X-band.

The numerical calculation is done by brute-force time propaga-
tion and numerical powder averaging in Liouville space, inclu-
ding g-factor orientation effects on the dipolar coupling.

The analytical calculation is done for isotropic parts of the
electron g-factors.

Translated from hard_3_pulse_deer_cu.m

Calculation time: seconds

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    deer_3p_hard_deer,
    deer_analyt,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    operator,
    powder,
    spinach_capture,
    state,
    xyz2dd,
)


def hard_3_pulse_deer_cu():
    """Three-pulse DEER on a Cu(II)-NO two electron system at X-band."""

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
    parameters['coil_prob'] = state(spin_system, ['L-'], [0])
    parameters['stepsize'] = 1e-8
    parameters['nsteps'] = 50
    parameters['spins'] = ['E']
    parameters['ex_prob'] = operator(spin_system, ['Lx'], [0])
    parameters['ex_pump'] = operator(spin_system, ['Lx'], [1])
    parameters['output'] = 'brief'
    parameters['grid'] = 'rep_2ang_1600pts_sph'

    # Build the time axis
    time_axis = np.linspace(0, parameters['stepsize'] * parameters['nsteps'], parameters['nsteps'] + 1)

    # Simulation (numerical)
    deer_num = powder(spin_system, deer_3p_hard_deer, parameters, 'deer')

    # Simulation (analytical)
    # DIV: 310a7144a791f1d4b21f34
    D, _, _, _, _ = xyz2dd(
        inter['coordinates'][0], inter['coordinates'][1], sys['isotopes'][0], sys['isotopes'][1], compute_matrix=False
    )
    D = (
        np.mean(inter['zeeman']['eigs'][0])
        * np.mean(inter['zeeman']['eigs'][1])
        * D
        / (spin_system['tols']['freeg'] ** 2)
    )
    deer_anl = 0.35 * deer_analyt(D, 0, time_axis)

    # Plotting (numerical)
    kfigure()
    plt.subplot(1, 2, 1)
    plt.plot(1e6 * time_axis, np.imag(np.asarray(deer_num['deer_trace']).ravel()))
    plt.axis([0, 0.5, -0.1, 0.4])
    kgrid()
    kxlabel('time, microseconds')
    ktitle('numerical result')

    # Plotting (analytical)
    plt.subplot(1, 2, 2)
    plt.plot(1e6 * time_axis, deer_anl)
    plt.axis([0, 0.5, -0.1, 0.4])
    kgrid()
    kxlabel('time, microseconds')
    ktitle('analytical result')

    plt.show()

    spinach_capture(time_axis=time_axis, deer_num_deer_trace=deer_num['deer_trace'], deer_anl=deer_anl)


if __name__ == '__main__':
    hard_3_pulse_deer_cu()
