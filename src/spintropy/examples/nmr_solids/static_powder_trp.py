"""
13C NMR spectrum of tryptophan powder. Isotropic chemical shifts
come from the experimental data. Coordinates and CSAs are estima-
ted with DFT. Protons are assumed to be decoupled.

Translated from static_powder_trp.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, plot_1d, powder, shift_iso, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, acquire, kfigure
import matplotlib.pyplot as plt


def static_powder_trp():
    """13C NMR spectrum of tryptophan powder."""

    # Spin system properties (DFT calculation)
    std_sys = demodata_path('gaussian', 'standard_systems', 'trp_xray.out')
    sys, inter = g2spinach(gparse(std_sys), [['C', '13C'], ['N', '15N']], np.array([174.0, 0]), [])

    # Magnet field
    sys['magnet'] = 14.1

    # Experimental chemical shifts
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 1, 124.2)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 2, 110.1)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 5, 114.7)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 3, 118.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 4, 119.3)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 6, 107.5)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 7, 134.9)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 8, 125.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 9, 26.8)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 10, 54.6)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 11, 174.4)

    # Basis set
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'IK-0',
        'longitudinal': [['15N']],
        'projections': [+1],
        'inter_level': 3,
    }

    # Algorithmic options
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'sweep': 6e4,
        'npoints': 128,
        'zerofill': 512,
        'offset': 18000,
        'spins': ['13C'],
        'decouple': [],
        'axis_units': 'ppm',
        'invert_axis': 1,
        'grid': 'rep_2ang_6400pts_sph',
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
    static_powder_trp()
