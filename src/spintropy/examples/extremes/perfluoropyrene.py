"""
X-band pulsed ESR spectrum of perfluoropyrene cation radical, computed
using brute force operator algebra in the full 4,194,304-dimensional
Liouville space. This is deliberate - a much faster calculation is, of
course, possible with a restricted basis set.

This calculation requires at least 64GB of RAM and illustrates the per-
formance of trajectory-level state space restriction in Spinach.

Translated from perfluoropyrene.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, liquid, plot_1d, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, acquire, kfigure

import matplotlib.pyplot as plt


def perfluoropyrene():
    """X-band pulsed ESR spectrum of perfluoropyrene cation radical."""

    # Ignore coordinate information (HFCs provided)
    options = {'no_xyz': 1}

    # Read the spin system properties (vacuum DFT calculation)
    std_sys = demodata_path('gaussian', 'standard_systems', 'perfluoropyrene_cation.log')
    sys, inter = g2spinach(gparse(std_sys), [['E', 'E'], ['F', '19F']], [0, 0], options)

    # Magnet induction
    sys['magnet'] = 0.33

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 2e6

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set the sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'L+', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 3e8
    parameters['npoints'] = 2048
    parameters['zerofill'] = 4096
    parameters['axis_units'] = 'GHz-labframe'
    parameters['derivative'] = 1
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'esr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['none']])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    perfluoropyrene()
