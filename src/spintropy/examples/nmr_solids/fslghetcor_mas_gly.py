"""
FSLG-HETCOR of alpha-glycine powder under MAS.

Translated from fslghetcor_mas_gly.m

Calculation time: hours on NVidia Tesla A100,
                  much longer on CPU

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, plot_2d, shift_iso, singlerot, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, scale_figure, fslghetcor, kfigure
import matplotlib.pyplot as plt


def fslghetcor_mas_gly():
    """FSLG-HETCOR of alpha-glycine powder under MAS."""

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

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 4}

    # Ignore interactions below 200 Hz
    sys['tols'] = {'inter_cutoff': 2 * np.pi * 200}

    # Enable zero track elimination, with optional GPU arithmetic
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Start with Lz of 1H, detect in quadrature on 13C
    parameters = {
        'rho0': state(spin_system, 'Lz', '1H'),
        'coil': state(spin_system, 'L+', '13C'),
        # Experiment setup, offsets and powers in Hz, contact time in seconds
        'spins': ['1H', '13C'],
        'rate': 10000,
        'axis': [1, 1, 1],
        'max_rank': 7,
        'grid': 'rep_2ang_100pts_sph',
        'offset': [2e3, 1e4],
        'hi_pwr': 83e3,
        'cp_pwr': [60e3, 50e3],
        'cp_dur': 1e-4,
        # Sweep, points and zerofill in f1 f2 order, and the number of FSLG blocks
        'sweep': [np.nan, 1 / (33e-6)],
        'npoints': [128, 512],
        'zerofill': [512, 2048],
        'nblocks': 4,
        'verbose': 1,
        'invert_axis': 1,
    }

    # Simulation
    fid = singlerot(spin_system, fslghetcor, parameters, 'nmr')

    # Apodisation
    fid['cos'] = apodisation(spin_system, fid['cos'], [['sqcos'], ['sqcos']])
    fid['sin'] = apodisation(spin_system, fid['sin'], [['sqcos'], ['sqcos']])

    # F2 Fourier transform
    f1_cos = fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0)
    f1_sin = fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0)

    # States quadrature and F1 Fourier transform
    f1_states = np.real(f1_cos) + 1j * np.real(f1_sin)
    spectrum = fftshift(fft(f1_states, parameters['zerofill'][0], axis=1), axes=1)

    # Custom sweep and offset in the F1 direction: 2 pulses per block
    # in frequency-switched Lee-Goldburg; 1/sqrt(3) is the scaling of
    # the chemical shift in the effective Hamiltonian, it may vary in
    # the actual experiment; sqrt(2/3) accounts for the fact that the
    # effective field is at the magic angle.
    parameters['sweep'][0] = np.sqrt(3) * parameters['hi_pwr'] / (2 * parameters['nblocks'] * np.sqrt(2 / 3))
    parameters['offset'][0] = 0

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.05, 0.95, 0.05, 0.95], 2, 256, 6, 'both')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    fslghetcor_mas_gly()
