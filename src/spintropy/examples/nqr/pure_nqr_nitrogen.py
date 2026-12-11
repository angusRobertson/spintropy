"""
Powder NQR spectrum of a system with a single 14N nucleus.

Translated from pure_nqr_nitrogen.m

Calculation time: seconds

MATLAB implementation author(s):

    lewis.robertson@csiro.au
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    apodisation,
    basis,
    create,
    eeqq2nqi,
    hp_acquire,
    kfigure,
    operator,
    plot_1d,
    powder,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def pure_nqr_nitrogen():
    """Powder NQR spectrum of a system with a single 14N nucleus."""

    # System specification
    sys = {'magnet': 0, 'isotopes': ['14N']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.18e6, 0.53, 1, [0, 0, 0])

    # Formalism and basis
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['damp_rate'] = 1e5
    inter['rlx_keep'] = 'labframe'
    inter['equilibrium'] = 'zero'
    inter['temperature'] = 298

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {}
    parameters['spins'] = ['14N']
    parameters['needs'] = ['aniso_eq']
    parameters['sweep'] = 5e6
    parameters['npoints'] = 512
    parameters['grid'] = 'rep_2ang_200pts_sph'
    parameters['coil'] = state(spin_system, 'L+', '14N')
    parameters['pulse_op'] = operator(spin_system, 'Lx', '14N')
    parameters['pulse_angle'] = np.pi / 2
    parameters['axis_units'] = 'MHz'

    # Simulation
    fid = powder(spin_system, hp_acquire, parameters, 'labframe')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = np.imag(fftshift(fft(fid)))

    # Plotting
    kfigure()
    plot_1d(spin_system, spectrum, parameters)
    plt.show()

    # The spectrum under the name the comparison joins on
    spec = spectrum
    spinach_capture(spec=spec)


if __name__ == '__main__':
    pure_nqr_nitrogen()
