"""
Mims ENDOR simulation for a nitroxide radical powder. Ideal
hard pulses are assumed.

Translated from endor_mims_nox_powder.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import apodisation, basis, create, endor_mims, kfigure, kxlabel, plot_1d, powder, spinach_capture


def endor_mims_nox_powder():
    """Mims ENDOR simulation for a nitroxide radical powder."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['E', '14N']

    # Magnet field
    sys['magnet'] = 3.5

    # Interactions
    inter = {}
    inter['zeeman'] = {'matrix': [None, None]}
    inter['zeeman']['matrix'][0] = np.array(
        [[2.01045, 0.00000, 0.00000], [0.00000, 2.00641, 0.00000], [0.00000, 0.00000, 2.00211]]
    )
    inter['coupling'] = {'matrix': [[None, None], [None, None]]}
    inter['coupling']['matrix'][0][1] = (
        np.array([[1.2356, 0.0000, 0.6322], [0.0000, 1.1266, 0.0000], [0.6322, 0.0000, 8.2230]]) * 1e7
    )

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Disable trajectory-level SSR algorithms
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['offset'] = 0
    parameters['npoints'] = 128
    parameters['sweep'] = 3e8
    parameters['tau'] = 100e-9
    parameters['zerofill'] = 512
    parameters['spins'] = ['E']
    parameters['axis_units'] = 'MHz'
    parameters['grid'] = 'rep_2ang_12800pts_sph'

    # Simulation
    fid = powder(spin_system, endor_mims, parameters, 'esr')

    # Crude apodisation
    fid = apodisation(spin_system, fid - np.mean(fid), [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    kxlabel('Nuclear frequency, MHz')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    endor_mims_nox_powder()
