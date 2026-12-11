"""
13C 2D PDSD spectrum of a simple test spin system.

Translated from pdsd_simple.m

Calculation time: minutes, much faster on GPU.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, kfigure, pdsd, plot_2d, scale_figure, singlerot, spinach_capture
import matplotlib.pyplot as plt


def pdsd_simple():
    """13C 2D PDSD spectrum of a simple test spin system."""

    # Magnet field
    sys = {'magnet': 21.1356}

    # Isotopes
    sys['isotopes'] = ['13C', '1H', '1H', '13C']

    # Interactions (HCCH fragment)
    inter = {
        'zeeman': {'scalar': [20.0, 5.0, 2.0, 35.0]},
        'coordinates': [
            np.array([-2.26, 0.15, 0.00]),
            np.array([-1.90, 0.66, -0.87]),
            np.array([-0.67, 0.88, 1.26]),
            np.array([-1.74, 0.88, 1.26]),
        ],
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options ('gpu' may be added to the list)
    sys['enable'] = ['zte', 'prop_cache']

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Build the basis
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'spins': ['1H', '13C'],
        'rate': 10000,
        'tmix': 10e-3,
        'max_rank': 11,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'grid': 'rep_2ang_100pts_sph',
        'npoints': [256, 256],
        'zerofill': [1024, 1024],
        'offset': [3150, 6750],
        'sweep': 10000,
    }

    # Simulation
    fid = singlerot(spin_system, pdsd, parameters, 'nmr')

    # Apodisation
    fid['cos'] = apodisation(spin_system, fid['cos'], [['sqcos'], ['sqcos']])
    fid['sin'] = apodisation(spin_system, fid['sin'], [['sqcos'], ['sqcos']])

    # F2 Fourier transform
    f1_cos = np.imag(fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0))
    f1_sin = np.imag(fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0))

    # States signal
    f1_states = f1_cos - 1j * f1_sin

    # F1 Fourier transform and real part
    spectrum = fftshift(fft(f1_states, parameters['zerofill'][0], axis=1), axes=1)
    spectrum = np.real(spectrum)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    parameters['spins'] = ['13C']
    parameters['offset'] = parameters['offset'][1]
    plot_2d(spin_system, spectrum, parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    pdsd_simple()
