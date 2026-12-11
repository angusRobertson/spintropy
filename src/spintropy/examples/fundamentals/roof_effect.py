"""
Roof effect in a strongly J-coupled two-spin system.

Translated from roof_effect.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    acquire,
    apodisation,
    basis,
    create,
    kfigure,
    kylabel,
    liquid,
    plot_1d,
    scale_figure,
    spin,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def roof_effect():
    """Roof effect in a strongly J-coupled two-spin system."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H', '1H']

    # Magnetic induction
    sys['magnet'] = 5.9

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [0.95, 1.45]}

    # Scalar couplings
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 7.0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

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
    parameters['offset'] = 300
    parameters['sweep'] = 300
    parameters['npoints'] = 1024
    parameters['zerofill'] = 4096
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 1

    # Get the figure going
    kfigure()
    subp = 0
    scale_figure(np.array([1.5, 1.0]))

    # Loop over line positions
    for ppm in [0.2, 0.05, 0.0125, 0.00625]:
        # Update the Zeeman frequencies
        spin_system['inter']['zeeman']['matrix'][0] = (
            -np.eye(3) * spin('1H')[1] * (1 + 1e-6 * (1.2 + ppm)) * sys['magnet']
        )
        spin_system['inter']['zeeman']['matrix'][1] = (
            -np.eye(3) * spin('1H')[1] * (1 + 1e-6 * (1.2 - ppm)) * sys['magnet']
        )

        # Run the simulation
        fid = liquid(spin_system, acquire, parameters, 'nmr')

        # Apodisation
        fid = apodisation(spin_system, fid, [['exp', 10]])

        # Fourier transform
        spectrum = fftshift(fft(fid, parameters['zerofill']))

        # Plotting
        subp += 1
        plt.subplot(2, 2, subp)
        plot_1d(spin_system, np.real(spectrum), parameters)
        kylabel('intensity, a.u.')

    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    roof_effect()
