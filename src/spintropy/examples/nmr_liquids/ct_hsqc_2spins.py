"""
CT HSQC spectrum of 2 spin system.

Translated from ct_hsqc_2spins.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    matthew.wright@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    apodisation,
    basis,
    create,
    ct_hsqc,
    dilute,
    kfigure,
    liquid,
    plot_2d,
    scale_figure,
    spinach_capture,
)

import matplotlib.pyplot as plt


def ct_hsqc_2spins():
    """CT HSQC spectrum of 2 spin system."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['13C', '1H']

    # Magnet field
    sys['magnet'] = 5.9
    inter = {}
    inter['zeeman'] = {'scalar': [50.00, 3.00]}
    n = 2
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 140.0
    inter['coupling']['scalar'][1][1] = 0

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Sequence parameters
    parameters = {}
    parameters['J'] = 140
    parameters['sweep'] = [2500, 950]
    parameters['offset'] = [3000, 600]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['13C', '1H']
    parameters['decouple_f2'] = ['13C']
    parameters['axis_units'] = 'ppm'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the answer
    spectrum = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)

    # Loop over isotopomers
    for n in range(len(subsystems)):
        # Build the basis
        subsystem = basis(subsystems[n], bas)

        # Simulation
        fid = liquid(subsystem, ct_hsqc, parameters, 'nmr')

        # Apodisation
        fid['pos'] = apodisation(spin_system, fid['pos'], [['sqcos'], ['sqcos']])
        fid['neg'] = apodisation(spin_system, fid['neg'], [['sqcos'], ['sqcos']])

        # F2 Fourier transform
        f1_pos = fftshift(fft(fid['pos'], parameters['zerofill'][1], axis=0), axes=0)
        f1_neg = fftshift(fft(fid['neg'], parameters['zerofill'][1], axis=0), axes=0)

        # Form States signal
        fid_states = f1_pos + np.conj(f1_neg)

        # F1 Fourier transform
        spectrum = spectrum + fftshift(fft(fid_states, parameters['zerofill'][0], axis=1), axes=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.05, 1.0, 0.05, 1.0], 2, 256, 6, 'negative')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ct_hsqc_2spins()
