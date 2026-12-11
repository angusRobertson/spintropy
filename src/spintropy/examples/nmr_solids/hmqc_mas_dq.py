"""
Powder magic angle spinning CN2D experiment (rotor-synchronized de-
tection) on a 14N-1H spin pair using 1D Fokker-Planck equation and
a spherical grid. The calculation accounts for the second-order qu-
adrupolar shift and lineshape.

Translated from hmqc_mas_dq.m

Calculation time: hours on CPU, minutes with a Tesla V100 GPU.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    p.t.williamson@soton.ac.uk
    j.jarvis@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    apodisation,
    basis,
    cn2d_dq,
    create,
    eeqq2nqi,
    kfigure,
    plot_2d,
    scale_figure,
    singlerot,
    spinach_capture,
    state,
)
import matplotlib.pyplot as plt


def hmqc_mas_dq():
    """CN2D double-quantum MAS on a 14N-1H spin pair."""

    # System specification
    sys = {'magnet': 19.96, 'isotopes': ['14N', '1H']}
    inter = {'coupling': {'matrix': [[None, None], [None, None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.18e6, 0.53, 1, np.array([0, 0, 0]))
    inter['zeeman'] = {'scalar': [32.4, 5]}
    inter['coordinates'] = [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 1.00])]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination, with optional GPU arithmetic
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 125000,
        'axis': [1, 1, 1],
        'max_rank': 16,
        'grid': 'rep_2ang_200pts_sph',
        'spins': ['14N', '1H'],
        'rframes': [['14N', 3]],
        'axis_units': 'ppm',
        'rf_pwr': 40e3,
        'rf_dur': 2e-3,
    }

    parameters['sweep'] = [parameters['rate'] / 4, 20000]
    parameters['npoints'] = [256, 128]
    parameters['zerofill'] = [1024, 512]
    parameters['rho0'] = state(spin_system, 'L+', '1H') + state(spin_system, 'L-', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')

    # Simulation
    fid = singlerot(spin_system, cn2d_dq, parameters, 'qnmr')

    # Apodisation
    fid['cos'] = apodisation(spin_system, fid['cos'], [['sqcos'], ['sqcos']])
    fid['sin'] = apodisation(spin_system, fid['sin'], [['sqcos'], ['sqcos']])

    # F2 Fourier transform
    f1_cos = fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0)
    f1_sin = fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0)

    # Form States signal
    f1_states = np.real(f1_cos) + 1j * np.real(f1_sin)

    # F1 Fourier transform
    spectrum = fftshift(fft(f1_states, parameters['zerofill'][0], axis=1), axes=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.05, 0.5, 0.05, 0.5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hmqc_mas_dq()
