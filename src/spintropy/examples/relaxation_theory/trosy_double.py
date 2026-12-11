"""
Hari Arthanari's Double TROSY effect.

Translated from trosy_double.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    acquire,
    apodisation,
    basis,
    create,
    g2spinach,
    gparse,
    kfigure,
    kxlabel,
    liquid,
    plot_1d,
    spinach_capture,
    state,
)


def trosy_double():
    """Double TROSY effect simulation."""

    # Magnet field
    sys = {'magnet': 14.1}

    # Read 3-fluorotyrosine DFT calculation
    _, inter_dft = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', '4_fluoro_phe.out')),
        [['H', '1H'], ['C', '13C'], ['F', '19F']],
        [32.07, 186.38, 192.97],
    )

    # Extract coordinates and CSAs
    sys['isotopes'] = ['1H', '1H', '19F', '13C']
    inter = {'zeeman': {'matrix': [None] * 4}}
    inter['zeeman']['matrix'][0] = inter_dft['zeeman']['matrix'][9]
    inter['zeeman']['matrix'][1] = inter_dft['zeeman']['matrix'][19]
    inter['zeeman']['matrix'][2] = inter_dft['zeeman']['matrix'][18]
    inter['zeeman']['matrix'][3] = inter_dft['zeeman']['matrix'][7]
    inter['coordinates'] = [None] * 4
    inter['coordinates'][0] = inter_dft['coordinates'][9]
    inter['coordinates'][1] = inter_dft['coordinates'][19]
    inter['coordinates'][2] = inter_dft['coordinates'][18]
    inter['coordinates'][3] = inter_dft['coordinates'][7]

    # Extract J-couplings
    idx = [9, 19, 18, 7]
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    for i in range(4):
        for j in range(4):
            inter['coupling']['scalar'][i][j] = inter_dft['coupling']['scalar'][idx[i]][idx[j]]

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'secular'
    inter['equilibrium'] = 'zero'
    inter['tau_c'] = [20e-9]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters - 13C
    parameters = {}
    parameters['spins'] = ['13C']
    parameters['rho0'] = state(spin_system, 'L+', '13C')
    parameters['coil'] = state(spin_system, 'L+', '13C')
    parameters['decouple'] = []
    parameters['offset'] = 26800
    parameters['sweep'] = 500
    parameters['npoints'] = 2048
    parameters['zerofill'] = 16384
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['gauss', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting, full spectrum
    kfigure()
    plt.subplot(2, 1, 1)
    plot_1d(spin_system, np.real(spectrum), parameters)
    kxlabel('$^{13}$C chemical shift, ppm')

    # Re-run with no DD to protons
    inter['coordinates'][0] = None
    inter['coordinates'][1] = None
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    fid = liquid(spin_system, acquire, parameters, 'nmr')
    fid = apodisation(spin_system, fid, [['gauss', 6]])
    spectrum = fftshift(fft(fid, parameters['zerofill']))
    plt.subplot(2, 1, 2)
    plot_1d(spin_system, np.real(spectrum), parameters)
    kxlabel('$^{13}$C chemical shift, ppm')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    trosy_double()
