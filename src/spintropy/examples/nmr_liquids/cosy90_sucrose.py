"""
COSY spectrum of sucrose (magnetic parameters computed with DFT).

Translated from cosy90_sucrose.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    gareth.charnock@oerc.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

from spintropy import apodisation, basis, create, g2spinach, gparse, liquid, plot_2d, scale_figure, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import cosy, kfigure

import matplotlib.pyplot as plt


def cosy90_sucrose():
    """COSY spectrum of sucrose (magnetic parameters computed with DFT)."""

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

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['angle'] = np.pi / 2
    parameters['offset'] = 800
    parameters['sweep'] = 1700
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'

    # Simulation
    fid = liquid(spin_system, cosy, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['cos'], ['cos']])

    # Fourier transform
    spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, 'both')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    cosy90_sucrose()
