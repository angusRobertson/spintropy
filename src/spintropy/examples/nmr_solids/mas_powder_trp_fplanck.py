"""
13C MAS spectrum of tryptophan powder (assuming decoupling of 1H),
computed using the Fokker-Planck MAS formalism. Isotropic chemical
shifts come from the experimental data. Coordinates are from X-ray
data and CSAs are estimated with DFT.

Translated from mas_powder_trp_fplanck.m

Calculation time: days, hours with a Tesla A100 GPU.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    giuseppe.pileio@soton.ac.uk
    maria.concistre@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, plot_1d, shift_iso, singlerot, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gparse, g2spinach, acquire, kfigure
import matplotlib.pyplot as plt


def mas_powder_trp_fplanck():
    """13C MAS spectrum of tryptophan using Fokker-Planck theory."""

    # Path to DFT calculation
    std_sys = demodata_path('gaussian', 'standard_systems', 'trp_xray.out')

    ## First molecule in the unit cell

    # Spin system properties (DFT calculation)
    sys, inter = g2spinach(gparse(std_sys), [['C', '13C'], ['N', '15N']], np.array([174.0, 0]), [])

    # Magnet field
    sys['magnet'] = 9.4

    # Experimental chemical shifts, first conformation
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
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 14000,
        'axis': [1, 1, 1],
        'max_rank': 11,
        'grid': 'leb_2ang_rank_11',
        'sweep': 1e5,
        'npoints': 2048,
        'zerofill': 8192,
        'spins': ['13C'],
        'rho0': state(spin_system, 'L+', '13C'),
        'coil': state(spin_system, 'L+', '13C'),
        'verbose': 1,
    }

    # Simulation
    fid = singlerot(spin_system, acquire, parameters, 'nmr')

    ## Second molecule in the unit cell

    # Spin system properties (DFT calculation)
    sys, inter = g2spinach(gparse(std_sys), [['C', '13C'], ['N', '15N']], np.array([174.0, 0]), [])

    # Magnet field
    sys['magnet'] = 9.4

    # Algorithmic options
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}
    sys['enable'] = ['zte', 'gpu']

    # Experimental chemical shifts, second conformation
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 1, 124.2)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 2, 110.1)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 5, 114.7)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 3, 118.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 4, 119.3)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 6, 107.5)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 7, 134.9)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 8, 125.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 9, 28.0)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 10, 52.1)
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], 11, 173.3)

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Add to the previous simulation
    fid = fid + singlerot(spin_system, acquire, parameters, 'nmr')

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
    mas_powder_trp_fplanck()
