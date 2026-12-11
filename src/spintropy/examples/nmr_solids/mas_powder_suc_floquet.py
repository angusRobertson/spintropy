"""
13C MAS spectrum of sucrose powder (assuming decoupling of 1H),
computed using the Floquet MAS formalism. Chemical shielding
tensors, J-couplings and coordinates are estimated with DFT.

Translated from mas_powder_suc_floquet.m

Calculation time: days (hours with a Tesla card)

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, floquet, plot_1d, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, acquire, kfigure
import matplotlib.pyplot as plt


def mas_powder_suc_floquet():
    """13C MAS spectrum of sucrose using Floquet theory."""

    # Spin system properties (PCM DFT calculation)
    std_sys = demodata_path('gaussian', 'standard_systems', 'sucrose.log')
    sys, inter = g2spinach(gparse(std_sys), [['C', '13C']], np.array([182.1]), [])

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'projections': [+1], 'inter_level': 3}

    # Algorithmic options
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 6000,
        'axis': [1, 1, 1],
        'max_rank': 23,
        'sweep': 5e4,
        'npoints': 256,
        'zerofill': 1024,
        'offset': 15000,
        'spins': ['13C'],
        'decouple': [],
        'axis_units': 'Hz',
        'invert_axis': 1,
        'grid': 'leb_2ang_rank_23',
        'rho0': state(spin_system, 'L+', '13C'),
        'coil': state(spin_system, 'L+', '13C'),
        'verbose': 1,
    }

    # Simulation
    fid = floquet(spin_system, acquire, parameters, 'nmr')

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
    mas_powder_suc_floquet()
