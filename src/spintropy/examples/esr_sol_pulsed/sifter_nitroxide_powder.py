"""
An example of the SIFTER sequence.

Translated from sifter_nitroxide_powder.m

Calculation time: minutes.

MATLAB implementation author(s):

    alice.bowen@chem.ox.ac.uk
    asif@nyu.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    powder,
    scale_figure,
    sifter,
    spinach_capture,
    state,
)


def sifter_nitroxide_powder():
    """SIFTER sequence example on nitroxide powder."""

    # Magnet field
    sys = {}
    sys['magnet'] = 0.33

    # System specification
    sys['isotopes'] = ['E', 'E', '14N', '14N']

    # Zeeman interactions
    inter = {}
    inter['zeeman'] = {'eigs': [None, None, None, None], 'euler': [None, None, None, None]}
    inter['zeeman']['eigs'][0] = [2.0087, 2.0058, 2.0018]
    inter['zeeman']['eigs'][1] = [2.0087, 2.0058, 2.0018]
    inter['zeeman']['euler'][0] = [0, 0, 0]
    inter['zeeman']['euler'][1] = [0, 0, 0]

    # Coordinates for inter-electron DD
    inter['coordinates'] = [[0, 0, 0], [0, 0, 20], [], []]

    # Hyperfine couplings
    inter['coupling'] = {
        'eigs': [
            [None, None, None, None],
            [None, None, None, None],
            [None, None, None, None],
            [None, None, None, None],
        ],
        'euler': [
            [None, None, None, None],
            [None, None, None, None],
            [None, None, None, None],
            [None, None, None, None],
        ],
    }
    inter['coupling']['eigs'][0][2] = np.array([19.8977, 20.1780, 102.8516]) * 1e6
    inter['coupling']['eigs'][1][3] = np.array([19.8977, 20.1780, 102.8516]) * 1e6
    inter['coupling']['euler'][0][2] = [0, 0, 0]
    inter['coupling']['euler'][1][3] = [0, 0, 0]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['longitudinal'] = [['14N']]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set the sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['pulse_opy'] = operator(spin_system, 'Ly', 'E')
    parameters['pulse_opx'] = operator(spin_system, 'Lx', 'E')
    parameters['offset'] = 0
    parameters['npoints'] = 200
    parameters['timestep'] = 8e-9
    parameters['grid'] = 'rep_2ang_3200pts_sph'

    # Simulation and time axis generation
    fid = np.imag(powder(spin_system, sifter, parameters, 'esr'))
    time_axis = parameters['timestep'] * np.linspace(
        -parameters['npoints'] / 2, +parameters['npoints'] / 2, parameters['npoints'] // 2
    )
    time_axis = 1e9 * time_axis

    # Plotting
    kfigure()
    scale_figure(np.array([1.50, 0.75]))
    plt.subplot(1, 2, 1)
    plt.imshow(fid, extent=[time_axis[0], time_axis[-1], time_axis[-1], time_axis[0]], aspect='equal')
    kxlabel('time, ns')
    kylabel('time, ns')
    ktitle('2D SIFTER')

    plt.subplot(1, 2, 2)
    plt.plot(time_axis, np.diag(fid))
    kgrid()
    plt.gca().set_xmargin(0.0)
    kxlabel('time, ns')
    ktitle('SIFTER diagonal')

    plt.show()

    spinach_capture(fid=fid, time_axis=time_axis)


if __name__ == '__main__':
    sifter_nitroxide_powder()
