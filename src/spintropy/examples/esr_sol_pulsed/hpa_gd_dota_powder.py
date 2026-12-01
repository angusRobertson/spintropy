"""
Powder averaged W-band pulsed ESR spectrum of Gd(III) DOTA
complex. Ideal pulse with a large numerical powder grid is
used, along with the numerical second-order rotating frame
transformation.

Translated from hpa_gd_dota_powder.m

Calculation time: minutes

MATLAB implementation author(s):

    corzilius@solidstatednp.com
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import acquire, apodisation, basis, create, kfigure, plot_1d, powder, spinach_capture, state


def hpa_gd_dota_powder():
    """Powder averaged W-band pulsed ESR spectrum of Gd(III) DOTA complex."""

    # Spin system properties
    sys = {}
    sys['isotopes'] = ['E8']
    inter = {}
    inter['zeeman'] = {'scalar': [1.9918]}
    inter['coupling'] = {'eigs': [[None]], 'euler': [[None]]}
    inter['coupling']['eigs'][0][0] = [0.57e9 / 3, 0.57e9 / 3, -2 * 0.57e9 / 3]
    inter['coupling']['euler'][0][0] = [0, 0, 0]

    # Magnet field
    sys['magnet'] = 9.40

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-liouv'
    bas['approximation'] = 'none'

    # Disable trajectory-level SSR algorithms
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['E8']
    parameters['rho0'] = state(spin_system, 'L+', 'E8')
    parameters['coil'] = state(spin_system, 'L+', 'E8')
    parameters['decouple'] = []
    parameters['offset'] = 1.5e9
    parameters['sweep'] = 6e9
    parameters['npoints'] = 4096
    parameters['zerofill'] = 16384
    parameters['axis_units'] = 'GHz-labframe'
    parameters['grid'] = 'rep_2ang_12800pts_sph'
    parameters['rframes'] = [['E8', 2]]
    parameters['derivative'] = 0
    parameters['invert_axis'] = 1

    # Simulation
    fid = powder(spin_system, acquire, parameters, 'labframe')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hpa_gd_dota_powder()
