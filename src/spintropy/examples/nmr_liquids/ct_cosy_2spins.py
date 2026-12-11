"""
CT COSY spectrum for 2 spins.

http://dx.doi.org/10.1002/jhet.5570250160

Translated from ct_cosy_2spins.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    matthew.wright@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

from spintropy import (
    add_citation,
    apodisation,
    basis,
    create,
    ct_cosy,
    kfigure,
    liquid,
    plot_2d,
    scale_figure,
    spinach_capture,
)

import matplotlib.pyplot as plt


@add_citation('Nunlist1988', 'Rotenone NMR assignments')
def ct_cosy_2spins():
    """CT COSY spectrum for 2 spins."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['1H', '1H']

    # Interactions
    sys['magnet'] = 5.9
    inter = {}
    inter['zeeman'] = {'scalar': [2.00, 5.00]}
    n = 2
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 7.0
    inter['coupling']['scalar'][1][1] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Sequence parameters
    parameters = {}
    parameters['offset'] = 500
    parameters['sweep'] = [2000, 2000]
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, ct_cosy, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqcos'], ['sqcos']])

    # Fourier transform
    spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.1, 0.5, 0.1, 0.5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ct_cosy_2spins()
