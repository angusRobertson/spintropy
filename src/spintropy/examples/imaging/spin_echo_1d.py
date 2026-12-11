"""
A spin echo experiment under a gradient in the
presence of diffusion and flow.

Translated from spin_echo_1d.m

Calculation time: seconds.

MATLAB implementation author(s):

    Ahmed Allami
    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    imaging,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    relaxation,
    spin_echo,
    spinach_capture,
    state,
)


def spin_echo_1d():
    """Spin echo experiment under a gradient with diffusion and flow."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H']

    # Magnetic induction
    sys['magnet'] = 5.9

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [1.0]}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 0.0
    parameters['g_amp'] = 5e-6
    parameters['g_step_dur'] = 2e-4
    parameters['g_n_steps'] = 200

    # Sample geometry
    parameters['dims'] = 0.30
    parameters['npts'] = 100
    parameters['deriv'] = ['period', 3]

    # Relaxation phantom
    parameters['rlx_ph'] = [np.zeros((parameters['npts'], 1))]
    parameters['rlx_op'] = [relaxation(spin_system)]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Diffusion and flow
    parameters['u'] = np.ones((parameters['npts'], 1))
    parameters['diff'] = 1e-6

    # Run the simulation
    echo = imaging(spin_system, spin_echo, parameters)

    # Plotting
    time_axis = np.arange(401) * parameters['g_step_dur']
    kfigure()
    plt.plot(time_axis, np.real(echo))
    kylabel('echo intensity, a.u.')
    kxlabel('time, seconds')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    plt.show()

    spinach_capture(time_axis=time_axis, echo=echo)


if __name__ == '__main__':
    spin_echo_1d()
