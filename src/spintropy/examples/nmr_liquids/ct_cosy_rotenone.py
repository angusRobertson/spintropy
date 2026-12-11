"""
CT COSY spectrum of rotenone using the assignment reported in
http://dx.doi.org/10.1002/jhet.5570250160

Translated from ct_cosy_rotenone.m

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
def ct_cosy_rotenone():
    """CT COSY spectrum of rotenone."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['1H'] * 22

    # Interactions
    sys['magnet'] = 5.9
    inter = {}
    # fmt: off
    inter['zeeman'] = {'scalar': [6.72, 6.40, 4.13, 4.56, 4.89, 6.46,
                                  7.79, 3.79, 2.91, 3.27, 5.19, 4.89,
                                  5.03, 1.72, 1.72, 1.72, 3.72, 3.72,
                                  3.72, 3.76, 3.76, 3.76]}
    # fmt: on
    n = 22
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    # Scalar couplings
    inter['coupling']['scalar'][2][3] = 12.1
    inter['coupling']['scalar'][3][4] = 3.1
    inter['coupling']['scalar'][2][4] = 1.0
    inter['coupling']['scalar'][2][7] = 1.0
    inter['coupling']['scalar'][0][7] = 1.0
    inter['coupling']['scalar'][5][6] = 8.6
    inter['coupling']['scalar'][4][7] = 4.1
    inter['coupling']['scalar'][6][8] = 0.7
    inter['coupling']['scalar'][6][9] = 0.7
    inter['coupling']['scalar'][8][9] = 15.8
    inter['coupling']['scalar'][9][10] = 9.8
    inter['coupling']['scalar'][8][10] = 8.1
    inter['coupling']['scalar'][12][13] = 1.5
    inter['coupling']['scalar'][11][13] = 0.9
    inter['coupling']['scalar'][12][14] = 1.5
    inter['coupling']['scalar'][11][14] = 0.9
    inter['coupling']['scalar'][12][15] = 1.5
    inter['coupling']['scalar'][11][15] = 0.9
    inter['coupling']['scalar'][21][21] = 0

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1
    # BUG: f646cce9b59b658aecddbe
    bas['sym_group'] = ['S3', 'S3', 'S3']
    bas['sym_spins'] = [[13, 14, 15], [16, 17, 18], [19, 20, 21]]

    # Sequence parameters
    parameters = {}
    parameters['angle'] = np.pi / 2
    parameters['offset'] = 1200
    parameters['sweep'] = [2000, 2000]
    parameters['npoints'] = [256, 256]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, ct_cosy, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['cos'], ['cos']])

    # Fourier transform
    spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.025, 0.125, 0.025, 0.125], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ct_cosy_rotenone()
