"""
Powder averaged pulse-acquire W-band Fourier ESR spectrum of
nitroxide radical. An ideal pulse is assumed.

Translated from hpa_nitroxide_powder.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import acquire, apodisation, basis, create, kfigure, plot_1d, powder, spinach_capture, state


def hpa_nitroxide_powder():
    """Powder averaged pulse-acquire W-band Fourier ESR spectrum of nitroxide radical."""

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

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 5e7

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
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'L+', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['decouple'] = []
    parameters['offset'] = -2e8
    parameters['sweep'] = 1e9
    parameters['npoints'] = 128
    parameters['zerofill'] = 512
    parameters['axis_units'] = 'GHz-labframe'
    parameters['grid'] = 'rep_2ang_6400pts_sph'
    parameters['derivative'] = 0
    parameters['invert_axis'] = 1

    # Simulation
    fid = powder(spin_system, acquire, parameters, 'esr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['crisp']])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hpa_nitroxide_powder()
