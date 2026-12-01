"""
Hypothetical powder averaged X-band pulse-acquire ESR
spectrum of photogenerated pentacene triplet state.

Translated from hpa_triplet.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from functools import partial

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    basis,
    create,
    hp_acquire,
    kfigure,
    operator,
    plot_1d,
    powder,
    spin,
    spinach_capture,
    state,
    zfs2mat,
)
from spintropy.examples.zftrip_rho0 import zftrip_rho0


def hpa_triplet():
    """Powder averaged X-band pulse-acquire ESR spectrum of pentacene triplet."""

    # Magnet field
    sys = {}
    sys['magnet'] = 0.33

    # Triplet electron
    sys['isotopes'] = ['E3']

    # Zeeman tensor, assumed isotropic
    inter = {}
    inter['zeeman'] = {'matrix': [np.diag([2.0, 2.0, 2.0])]}

    # ZFS, photo-excited pentacene triplet (Hz)
    D = 1360.1 * 1e6
    E = -47.2 * 1e6
    inter['coupling'] = {'matrix': [[zfs2mat(D, E, 0, 0, 0)]]}

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Disable trajectory-level SSR algorithms
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['E3']
    parameters['coil'] = state(spin_system, 'L+', 'E3')
    parameters['pulse_op'] = operator(spin_system, 'Ly', 'E3')
    parameters['pulse_angle'] = np.pi / 4
    parameters['offset'] = 0
    parameters['sweep'] = 4e9
    parameters['npoints'] = 128
    parameters['zerofill'] = 512
    parameters['axis_units'] = 'GHz-labframe'
    parameters['grid'] = 'rep_2ang_6400pts_sph'
    parameters['derivative'] = 0
    parameters['invert_axis'] = 1

    # Zeeman tensor into Hz/Tesla
    Z = -spin('E')[1] * inter['zeeman']['matrix'][0] / (2 * np.pi * 2.00231930436256)

    # Orientation-dependent initial condition
    parameters['rho0'] = partial(
        zftrip_rho0, spin_system, inter['coupling']['matrix'][0][0], [0.56, 0.31, 0.13], Z, sys['magnet']
    )

    # Simulation of a pulse-acquire experiment
    fid = powder(spin_system, hp_acquire, parameters, 'esr')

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
    hpa_triplet()
