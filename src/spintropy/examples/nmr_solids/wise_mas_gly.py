"""
WISE of alpha-glycine powder under MAS.

Translated from wise_mas_gly.m

Calculation time: minutes on NVidia Tesla A100,
                  much longer on CPU

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, shift_iso, singlerot, spinach_capture, stack_2d, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, kfigure, scale_figure, wise


def wise_mas_gly():
    """WISE of alpha-glycine powder under MAS."""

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
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 3}

    # Ignore interactions below 200 Hz
    sys['tols'] = {'inter_cutoff': 200}

    # Use GPU arithmetic ('gpu' may be added to the list)
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'spins': ['1H', '13C'],
        'rate': 5000,
        'axis': [1, 1, 1],
        'max_rank': 9,
        'grid': 'rep_2ang_200pts_sph',
        # Offsets and RF powers in Hz, contact duration in seconds
        'offset': [2e3, 1e4],
        'hi_pwr': 83e3,
        'cp_pwr': [60e3, 50e3],
        'cp_dur': 1e-4,
        # Sweep widths (Hz), point counts and zerofill, each as [f1 f2]
        'sweep': [1 / (6e-6), 1 / (33e-6)],
        'npoints': [128, 512],
        'zerofill': [512, 2048],
        'needs': ['iso_eq'],
        'invert_axis': 1,
        'verbose': 0,
    }

    # Detection state
    parameters['coil'] = state(spin_system, 'L+', '13C')

    # Simulation
    fid = singlerot(spin_system, wise, parameters, 'nmr')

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
    stack_2d(spin_system, np.real(spectrum), parameters, 1)

    spinach_capture(fid_cos=fid['cos'], fid_sin=fid['sin'], spectrum=spectrum)


if __name__ == '__main__':
    wise_mas_gly()
