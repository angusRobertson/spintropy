"""
A hole burning simulation for a nitroxide radical. The soft pulse
is simulated using Fokker-Planck formalism; it is followed by an
ideal hard pulse, acquisition and Fourier transform.

Translated from holeburn_nitroxide_powder.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import apodisation, basis, create, holeburn, kfigure, klegend, plot_1d, powder, spinach_capture, state


def holeburn_nitroxide_powder():
    """Hole burning simulation for a nitroxide radical powder."""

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
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['decouple'] = []
    parameters['offset'] = -2e8
    parameters['sweep'] = 8e8
    parameters['npoints'] = 64
    parameters['zerofill'] = 512
    parameters['axis_units'] = 'MHz'
    parameters['grid'] = 'rep_2ang_3200pts_sph'
    parameters['derivative'] = 0
    parameters['invert_axis'] = 0

    # Soft pulse parameters
    parameters['pulse_rnk'] = 2
    parameters['pulse_phi'] = np.pi / 2
    parameters['method'] = 'expv'
    parameters['pulse_dur'] = 1e-9 * np.ones(100)

    # Simulation A - chirp
    parameters['pulse_pwr'] = 2 * np.pi * 10e6 * np.ones(100)
    parameters['pulse_frq'] = np.linspace(-350e6, -250e6, 100)
    fid_a = powder(spin_system, holeburn, parameters, 'esr')

    # Simulation B - fixed frequency
    parameters['pulse_pwr'] = 2 * np.pi * 10e6 * np.ones(100)
    parameters['pulse_frq'] = -300e6 * np.ones(100)
    fid_b = powder(spin_system, holeburn, parameters, 'esr')

    # Simulation C - reference
    parameters['pulse_pwr'] = np.zeros(100)
    parameters['pulse_frq'] = np.zeros(100)
    fid_c = powder(spin_system, holeburn, parameters, 'esr')

    # Apodisation
    fid_a = apodisation(spin_system, fid_a, [['exp', 6]])
    fid_b = apodisation(spin_system, fid_b, [['exp', 6]])
    fid_c = apodisation(spin_system, fid_c, [['exp', 6]])

    # Fourier transform
    spectrum_a = fftshift(fft(fid_a, parameters['zerofill']))
    spectrum_b = fftshift(fft(fid_b, parameters['zerofill']))
    spectrum_c = fftshift(fft(fid_c, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum_a), parameters, 'r-')
    plot_1d(spin_system, np.real(spectrum_b), parameters, 'b-')
    plot_1d(spin_system, np.real(spectrum_c), parameters, 'k-')
    klegend(['chirp pulse', 'soft pulse', 'reference'])
    plt.show()

    spinach_capture(spectrum_a=spectrum_a, spectrum_b=spectrum_b, spectrum_c=spectrum_c)


if __name__ == '__main__':
    holeburn_nitroxide_powder()
