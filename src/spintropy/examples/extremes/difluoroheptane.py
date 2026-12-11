"""
19F NMR spectrum of anti-3,4-difluoroheptane (16 spins) by
explicit time-domain evolution in Liouville space.

WARNING: needs 32 CPU cores, 128 GB of RAM and
         a Titan V or later.

Run time on the above: minutes

Translated from difluoroheptane.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    b.linclau@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state

import matplotlib.pyplot as plt


def difluoroheptane():
    """19F NMR spectrum of anti-3,4-difluoroheptane (16 spins)."""

    # Magnet induction
    sys = {}
    sys['magnet'] = 11.7464

    # Isotopes
    # fmt: off
    sys['isotopes'] = ['12C', '12C', '12C', '12C', '12C', '12C', '12C',
                       '1H', '1H', '19F', '1H', '1H', '1H', '1H', '1H',
                       '1H', '1H', '19F', '1H', '1H', '1H', '1H', '1H']
    # fmt: on

    # Chemical shifts
    n_spins = 23
    inter = {}
    inter['zeeman'] = {'scalar': [None] * n_spins}
    inter['zeeman']['scalar'][13] = 1.0092
    inter['zeeman']['scalar'][14] = 1.0092
    inter['zeeman']['scalar'][15] = 1.0092
    inter['zeeman']['scalar'][20] = 1.0092
    inter['zeeman']['scalar'][21] = 1.0092
    inter['zeeman']['scalar'][22] = 1.0092
    inter['zeeman']['scalar'][10] = 4.6834
    inter['zeeman']['scalar'][16] = 4.6834
    inter['zeeman']['scalar'][9] = -184.1865
    inter['zeeman']['scalar'][17] = -184.1865
    inter['zeeman']['scalar'][7] = 1.7970
    inter['zeeman']['scalar'][8] = 1.7970
    inter['zeeman']['scalar'][12] = 1.6942
    inter['zeeman']['scalar'][19] = 1.6942
    inter['zeeman']['scalar'][18] = 1.6370
    inter['zeeman']['scalar'][11] = 1.6370

    # J-couplings
    inter['coupling'] = {'scalar': [[None] * n_spins for _ in range(n_spins)]}
    inter['coupling']['scalar'][18][19] = -14.4404
    inter['coupling']['scalar'][16][7] = 2.1802
    inter['coupling']['scalar'][16][8] = 10.0564
    inter['coupling']['scalar'][16][18] = 4.5308
    inter['coupling']['scalar'][16][19] = 7.5739
    inter['coupling']['scalar'][11][12] = -14.4404
    inter['coupling']['scalar'][10][7] = 10.0564
    inter['coupling']['scalar'][10][8] = 2.1802
    inter['coupling']['scalar'][10][11] = 4.5308
    inter['coupling']['scalar'][10][12] = 7.5739
    inter['coupling']['scalar'][7][8] = -15.1172
    inter['coupling']['scalar'][9][7] = 14.0478
    inter['coupling']['scalar'][9][8] = 38.0147
    inter['coupling']['scalar'][9][10] = 49.6307
    inter['coupling']['scalar'][9][12] = 18.4317
    inter['coupling']['scalar'][9][11] = 27.7945
    inter['coupling']['scalar'][17][8] = 14.0478
    inter['coupling']['scalar'][17][7] = 38.0147
    inter['coupling']['scalar'][17][16] = 49.6307
    inter['coupling']['scalar'][17][19] = 18.4317
    inter['coupling']['scalar'][17][18] = 27.7945
    inter['coupling']['scalar'][9][17] = 1.2295
    inter['coupling']['scalar'][11][13] = 7.45
    inter['coupling']['scalar'][11][14] = 7.45
    inter['coupling']['scalar'][11][15] = 7.45
    inter['coupling']['scalar'][12][13] = 7.45
    inter['coupling']['scalar'][12][14] = 7.45
    inter['coupling']['scalar'][12][15] = 7.45
    inter['coupling']['scalar'][18][20] = 7.45
    inter['coupling']['scalar'][18][21] = 7.45
    inter['coupling']['scalar'][18][22] = 7.45
    inter['coupling']['scalar'][19][20] = 7.45
    inter['coupling']['scalar'][19][21] = 7.45
    inter['coupling']['scalar'][19][22] = 7.45

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-0'
    bas['inter_level'] = 1
    manual = np.zeros((3, n_spins), dtype=bool)
    manual[0, [13, 14, 15, 11, 12, 9, 10, 7, 8]] = True
    manual[1, [11, 12, 9, 10, 7, 8, 16, 17, 18, 19]] = True
    manual[2, [7, 8, 16, 17, 18, 19, 20, 21, 22]] = True
    bas['manual'] = manual
    bas['sym_group'] = ['S3', 'S3']
    bas['sym_spins'] = [[13, 14, 15], [20, 21, 22]]
    bas['zero_quantum'] = [['1H']]
    bas['projections'] = [1]

    # Greedy parallelisation ('gpu' may be added to the list)
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['19F']
    parameters['rho0'] = state(spin_system, 'L+', '19F')
    parameters['coil'] = state(spin_system, 'L+', '19F')
    parameters['decouple'] = []
    parameters['offset'] = -86700
    parameters['sweep'] = 300
    parameters['npoints'] = 512
    parameters['zerofill'] = 2048
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = np.real(fftshift(fft(fid, parameters['zerofill'])))

    # Plotting
    kfigure()
    plot_1d(spin_system, spectrum, parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    difluoroheptane()
