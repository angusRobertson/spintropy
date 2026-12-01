"""
CPMG echo train in a powder.

Translated from cpmg_echo_train.m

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
    cpmg,
    create,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    powder,
    scale_figure,
    spinach_capture,
    state,
)


def cpmg_echo_train():
    """CPMG echo train simulation in a powder."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H']}
    inter = {
        'zeeman': {
            'eigs': [np.array([-2, -2, 4]) - 5, np.array([-1, -3, 4]) + 5],
            'euler': [np.array([0, 0, 0]), np.array([0, 0, 0])],
        }
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [50.0, 50.0]
    inter['r2_rates'] = [150.0, 150.0]
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'

    # Algorithmic options
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {}
    parameters['grid'] = 'rep_2ang_200pts_sph'
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['pulse_op'] = operator(spin_system, 'Lx', '1H')
    parameters['nloops'] = 10
    parameters['timestep'] = 1e-5
    parameters['npoints'] = 100
    parameters['verbose'] = 0

    # Simulation
    fid = powder(spin_system, cpmg, parameters, 'nmr')

    # Plotting
    kfigure()
    scale_figure(np.array([1.00, 0.65]))
    x_axis = np.linspace(0, parameters['timestep'] * fid.shape[1], fid.shape[1])
    plt.plot(x_axis, np.real(fid).flatten())
    kxlabel('time, seconds')
    kylabel('$S_{\\rm{X}}$ expectation value')
    plt.xlim([x_axis[0], x_axis[-1]])
    _ylim_padded()
    kgrid()
    plt.show()

    spinach_capture(x_axis=x_axis, fid=fid)


def _ylim_padded(ax=None):
    """Pads the vertical limits of one set of axes around the data range."""

    # DIV: 961a9dc19bb07ac0c33b00

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range on each side
    ax.set_ymargin(0.07)


if __name__ == '__main__':
    cpmg_echo_train()
