"""
13C NMR spectrum of static sucrose powder, protons are assumed
to be decoupled.

Translated from static_powder_suc.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, plot_1d, powder, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, acquire, kfigure
import matplotlib.pyplot as plt


def static_powder_suc():
    """13C NMR spectrum of static sucrose powder."""

    # Spin system properties (PCM DFT calculation)
    std_sys = demodata_path('gaussian', 'standard_systems', 'sucrose.log')
    sys, inter = g2spinach(gparse(std_sys), [['C', '13C']], np.array([182.1]), [])

    # Magnet field
    sys['magnet'] = 14.1

    # Disable trajectory-level SSR algorithms
    sys['disable'] = ['trajlevel']

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'projections': [+1], 'inter_level': 3}

    # Algorithmic options
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'sweep': 5e4,
        'npoints': 128,
        'zerofill': 512,
        'offset': 15000,
        'spins': ['13C'],
        'decouple': [],
        'axis_units': 'ppm',
        'invert_axis': 1,
        'grid': 'rep_2ang_800pts_sph',
        'rho0': state(spin_system, 'L+', '13C'),
        'coil': state(spin_system, 'L+', '13C'),
        'verbose': 0,
    }

    # Simulation
    fid = powder(spin_system, acquire, parameters, 'nmr')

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
    static_powder_suc()
