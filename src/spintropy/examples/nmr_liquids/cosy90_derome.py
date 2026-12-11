"""
Figure 8.26 from Andrew Derome's "Modern NMR Techniques
for Chemistry Research".

Translated from cosy90_derome.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    gareth.charnock@oerc.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

from spintropy import apodisation, basis, cosy, create, kfigure, liquid, plot_2d, scale_figure, spinach_capture

import matplotlib.pyplot as plt


def cosy90_derome():
    """Figure 8.26 from Derome's Modern NMR Techniques."""

    # Magnet field
    sys = {}
    sys['magnet'] = 16.1

    # Spin system and interactions
    sys['isotopes'] = ['1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [3.70, 3.92, 4.50]}
    n = 3
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 10
    inter['coupling']['scalar'][1][2] = 12
    inter['coupling']['scalar'][0][2] = 4
    inter['coupling']['scalar'][2][2] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Sequence parameters
    parameters = {}
    parameters['angle'] = np.pi / 2
    parameters['offset'] = 2800
    parameters['sweep'] = 700
    parameters['npoints'] = [1024, 1024]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, cosy, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqcos'], ['sqcos']])

    # Fourier transform
    spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.1, 0.5, 0.1, 0.5], 2, 256, 6, 'both')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    cosy90_derome()
