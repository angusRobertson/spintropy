"""
13C MAS spectrum of alanine powder (assuming decoupling of 1H),
computed using the grid-free Fokker-Planck MAS formalism. All
magnetic parameters are estimated from a DFT calculation.

Translated from mas_powder_ala_gridfree.m

Calculation time: seconds on a Tesla V100 GPU,
                  much longer on CPU

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, gridfree, plot_1d, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, acquire, kfigure
import matplotlib.pyplot as plt


def mas_powder_ala_gridfree():
    """13C MAS spectrum of alanine using grid-free Fokker-Planck."""

    # Spin system properties (PCM DFT calculation)
    std_sys = demodata_path('gaussian', 'standard_systems', 'alanine.log')
    sys, inter = g2spinach(gparse(std_sys), [['C', '13C'], ['N', '15N']], np.array([182.1, 264.5]), [])

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'longitudinal': [['15N']], 'projections': [+1]}

    # Algorithmic options
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}
    sys['disable'] = ['trajlevel']

    # sys['enable'] = ['gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'axis': [1, 1, 1],
        'max_rank': 17,
        'rate': 2000,
        'sweep': 5e4,
        'npoints': 256,
        'zerofill': 1024,
        'offset': 15000,
        'spins': ['13C'],
        'decouple': [],
        'axis_units': 'ppm',
        'invert_axis': 1,
        'rho0': state(spin_system, 'L+', '13C'),
        'coil': state(spin_system, 'L+', '13C'),
        'verbose': 0,
    }

    # Simulation
    fid = gridfree(spin_system, acquire, parameters, 'nmr')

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
    mas_powder_ala_gridfree()
