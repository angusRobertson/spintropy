"""
1H NMR spectrum of rotenone using T1/T2 relaxation model,
magnetic parameters from:

        http://dx.doi.org/10.1002/jhet.5570250160

Translated from pa_rotenone.m

Calculation time: seconds

MATLAB implementation author(s):

    matthew.krzystyniak@oerc.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    acquire,
    add_citation,
    apodisation,
    basis,
    create,
    kfigure,
    liquid,
    plot_1d,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


@add_citation('Nunlist1988', 'Rotenone NMR assignments')
def pa_rotenone():
    """1H NMR spectrum of rotenone using T1/T2 relaxation model."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H'] * 22

    # Magnetic induction
    sys['magnet'] = 5.9

    # Chemical shifts
    inter = {}
    # fmt: off
    inter['zeeman'] = {'scalar': [6.72, 6.40, 4.13, 4.56, 4.89, 6.46,
                                  7.79, 3.79, 2.91, 3.27, 5.19, 4.89,
                                  5.03, 1.72, 1.72, 1.72, 3.72, 3.72,
                                  3.72, 3.76, 3.76, 3.76]}
    # fmt: on

    # Scalar couplings
    n = 22
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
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

    # Relaxation model
    inter['relaxation'] = ['t1_t2']
    inter['rlx_keep'] = 'diagonal'
    inter['r1_rates'] = [1.0] * 22
    inter['r2_rates'] = [3.0] * 22
    inter['equilibrium'] = 'zero'

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1
    bas['sym_group'] = ['S3', 'S3', 'S3']
    bas['sym_spins'] = [[13, 14, 15], [16, 17, 18], [19, 20, 21]]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 1200
    parameters['sweep'] = 2000
    parameters['npoints'] = 4096
    parameters['zerofill'] = 16536
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['gauss', 10]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    pa_rotenone()
