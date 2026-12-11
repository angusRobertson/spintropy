"""
1H-13C cross-polarisation followed by acquisition under magic
angle spinning in alpha-glycine powder. Reduced Liouville spa-
ce is used: up to, and including, three-spin correlations.

Translated from cp_acquire_mas_gly.m

Calculation time: minutes on Tesla A100, much longer on CPU.

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, plot_1d, shift_iso, singlerot, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, cp_acquire_soft, kfigure
import matplotlib.pyplot as plt


def cp_acquire_mas_gly():
    """1H-13C CP-MAS acquisition on alpha-glycine powder."""

    # Spin system properties (PCM DFT calculation)
    std_sys = demodata_path('gaussian', 'standard_systems', 'glycine.log')
    sys, inter = g2spinach(gparse(std_sys), [['H', '1H'], ['C', '13C']], np.array([31.8, 182.1]), [])

    # 400 MHz spectrometer
    sys['magnet'] = 9.4

    # Isotropic alpha-glycine chemical shifts: CO, CA, two H_CA and three H_N
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 0, 176.4)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 1, 43.6)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 2, 2.6)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 3, 3.8)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 4, 8.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 5, 8.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 6, 8.0)

    # Spin temperature
    inter['temperature'] = 298

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 3}

    # Algorithmic options ('gpu' may be added to the list)
    sys['enable'] = ['zte', 'greedy']
    sys['disable'] = ['pt']

    # Neglect interactions below 200 Hz
    sys['tols'] = {'inter_cutoff': 2 * np.pi * 200}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'spins': ['1H', '13C'],
        'rate': 10000,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'max_rank': 5,
        'grid': 'rep_2ang_100pts_sph',
        'offset': [2e3, 10e3],
        'hi_pwr': 83e3,
        'cp_pwr': [60e3, 50e3],
        'cp_dur': 50e-5,
        'sweep': 5e4,
        'npoints': 512,
        'zerofill': 4096,
        'needs': ['iso_eq'],
        'verbose': 1,
    }

    # Detection state
    parameters['coil'] = state(spin_system, 'L+', '13C')

    # Simulation
    fid = singlerot(spin_system, cp_acquire_soft, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # 1D plotting
    parameters['offset'] = parameters['offset'][1]
    parameters['spins'] = [parameters['spins'][1]]
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    cp_acquire_mas_gly()
