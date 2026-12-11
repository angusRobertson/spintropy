"""
Simulated PNL (partially negative line) spectrum of ortho-deuterium
in the presence of a parahydrogenation catalyst. Bubbling is followed
by a 45-degree pulse. Paper link to follow in due course.

Translated from bubble_pulse_acquire.m

MATLAB implementation author(s):

    thhu@mpinat.mpg.de
    anakin.aden@mpinat.mpg.de
    denismoll@hotmail.de
    julius.matz@mpinat.mpg.de
    stefan.gloeggler@mpinat.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from numpy.fft import fft, fftshift

from spintropy import (
    apodisation,
    assume,
    basis,
    create,
    deut_pair,
    evolution,
    hamiltonian,
    hp_acquire,
    kfigure,
    kinetics,
    kylabel,
    liquid,
    magpump,
    operator,
    plot_1d,
    relaxan,
    relaxation,
    scale_figure,
    spinach_capture,
    state,
    unit_state,
)

import matplotlib.pyplot as plt


def bubble_pulse_acquire():
    """PNL spectrum of ortho-deuterium bubbled through a parahydrogenation catalyst."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['2H', '2H', '2H', '2H']

    # Experimental chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [4.55, 4.55, -13.5, -16.5]}

    # Experimental J-couplings
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][1] = 12.0
    inter['coupling']['scalar'][2][3] = 0.24

    # NQI tensors from a DFT calculation, rotated from the
    # Gaussian abc principal axis frame into the standard
    # orientation frame used below for the coordinates
    inter['coupling']['matrix'] = [[None] * 4 for _ in range(4)]
    # fmt: off
    inter['coupling']['matrix'][2][2] = 1e3 * np.array([[106.7,  -6.2,  31.9],
                                                        [ -6.2, -55.5,   3.3],
                                                        [ 31.9,   3.3, -51.2]])
    inter['coupling']['matrix'][3][3] = 1e3 * np.array([[-53.7,  11.8, -19.7],
                                                        [ 11.8,  -5.3, -73.8],
                                                        [-19.7, -73.8,  59.0]])
    # fmt: on

    # Cartesian coordinates, DFT calculation, none for D2
    inter['coordinates'] = [None, None, [-1.962, 0.573, -0.576], [-0.175, 1.399, -1.630]]

    # Kinetics
    inter['chem'] = {}
    inter['chem']['parts'] = [[0, 1], [2, 3]]
    inter['chem']['rates'] = [[-1, 5000], [1, -5000]]
    inter['chem']['concs'] = [1, 0]

    # Magnet field
    sys['magnet'] = 7.05

    # Simulation formalism
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory
    inter['relaxation'] = ['redfield', 't1_t2']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [1e-12, 400e-12]
    inter['r1_rates'] = [0.04, 0.04, 0, 0]
    inter['r2_rates'] = [8.00, 8.00, 0, 0]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Relaxation analysis
    relaxan(spin_system)

    # Spin states
    S, _, Q, _, _ = deut_pair(spin_system, 0, 1)

    # Initial spin state: nothing
    rho0 = unit_state(spin_system)

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Evolution generators
    H, _ = hamiltonian(spin_system)
    R = relaxation(spin_system)

    # Free kinetics
    KF = kinetics(spin_system)

    # Kinetics with bubbling (a guess, needs proper rate)
    # DIV: 98560c037987d0a36f6cd1
    pumped_state = sps.lil_matrix(S + Q[0] + Q[1] + Q[2] + Q[3] + Q[4])
    pumped_state[0, 0] = 0
    KB = magpump(spin_system, KF, pumped_state.tocsc(), 1e-1)

    # Run the bubbling for 7 seconds
    rho = evolution(spin_system, H + 1j * R + 1j * KB, [], rho0, 7, 1, 'final')

    # Pulse-acquire settings
    parameters = {}
    parameters['spins'] = ['2H']
    parameters['rho0'] = rho
    parameters['coil'] = state(spin_system, 'L+', [0, 1])
    parameters['pulse_op'] = operator(spin_system, 'Ly', '2H')
    parameters['pulse_angle'] = np.pi / 4
    parameters['decouple'] = []
    parameters['offset'] = 209.6554
    parameters['sweep'] = 60
    parameters['npoints'] = 256
    parameters['zerofill'] = 1024
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, hp_acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform and normalisation
    spectrum = fftshift(fft(fid, parameters['zerofill']))
    spectrum = spectrum / np.max(np.abs(spectrum))

    # Plotting
    kfigure()
    scale_figure(np.array([1.00, 0.75]))
    plot_1d(spin_system, np.real(spectrum), parameters)
    kylabel('NMR intensity, a.u.')
    # Chemical shift window, in the direction plot_1d set
    # DIV: e0b2b50a0ae2389f649f5a
    plt.gca().set_xbound(4.40, 4.70)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    bubble_pulse_acquire()
