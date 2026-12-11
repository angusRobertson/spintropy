"""
Pulse-acquire 1H NMR spectrum of anti-3,5-difluoroheptane with
a manual basis set specification as a merger of Lie algebras of
the user-specified structural fragments followed by symmetry fac-
torisation and conservation law screening. See our paper:

          https://doi.org/doi/10.1021/acs.joc.4c00670

for further information.

Translated from pa_difluoroheptane_anti.m

Calculation time: minutes, faster with a GPU.

MATLAB implementation author(s):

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


@add_citation('Poole2024', 'Conformational analysis of 1,3-difluorinated alkanes')
def pa_difluoroheptane_anti():
    """Pulse-acquire 1H NMR spectrum of anti-3,5-difluoroheptane."""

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
    inter = {}
    n_spins = 23
    inter['zeeman'] = {'scalar': [None] * n_spins}
    inter['zeeman']['scalar'][13] = 1.0092
    inter['zeeman']['scalar'][14] = 1.0092
    inter['zeeman']['scalar'][15] = 1.0092
    inter['zeeman']['scalar'][20] = 1.0092
    inter['zeeman']['scalar'][21] = 1.0092
    inter['zeeman']['scalar'][22] = 1.0092
    inter['zeeman']['scalar'][10] = 4.6834
    inter['zeeman']['scalar'][16] = 4.6834
    # 19F shifts: actually -184.1865, but does not matter here, and faster when zero
    inter['zeeman']['scalar'][9] = 0.0000
    inter['zeeman']['scalar'][17] = 0.0000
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
    bas['longitudinal'] = [['19F']]
    bas['projections'] = [1]

    # GPU is useful here
    # sys['enable'] = ['gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 1400
    parameters['sweep'] = 2500
    parameters['npoints'] = 4096
    parameters['zerofill'] = 16536
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 5]])

    # Fourier transform
    spectrum = np.real(fftshift(fft(fid, parameters['zerofill'])))

    # Plotting
    # DIV: 1e35d0cbec78e62d48a573
    kfigure()
    plot_1d(spin_system, spectrum, parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    pa_difluoroheptane_anti()
