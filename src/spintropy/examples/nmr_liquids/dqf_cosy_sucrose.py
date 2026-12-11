"""
DQF-COSY spectrum of sucrose (magnetic parameters computed with DFT).

Translated from dqf_cosy_sucrose.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, g2spinach, gparse, liquid, plot_2d, scale_figure, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import dqf_cosy, kfigure

import matplotlib.pyplot as plt


def dqf_cosy_sucrose():
    """DQF-COSY spectrum of sucrose (magnetic parameters computed with DFT)."""

    # Spin system properties (vacuum DFT calculation)
    options = {'min_j': 2.0, 'no_xyz': 1}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'sucrose.log')), [['H', '1H']], 31.8, options
    )

    # Magnet field
    sys['magnet'] = 5.9

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Sequence parameters
    parameters = {}
    parameters['offset'] = 800
    parameters['sweep'] = 1700
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, dqf_cosy, parameters, 'nmr')

    # Apodisation
    fid['cos'] = apodisation(spin_system, fid['cos'], [['cos'], ['cos']])
    fid['sin'] = apodisation(spin_system, fid['sin'], [['cos'], ['cos']])

    # F2 Fourier transform
    f1_cos = fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0)
    f1_sin = fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0)

    # Form States signal
    f1_states = np.real(f1_cos) - 1j * np.real(f1_sin)

    # F1 Fourier transform
    spectrum = fftshift(fft(f1_states, parameters['zerofill'][0], axis=1), axes=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, -np.real(spectrum), parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, 'both')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    dqf_cosy_sucrose()
