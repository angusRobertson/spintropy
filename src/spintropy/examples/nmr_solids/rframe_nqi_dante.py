"""
DANTE MAS spectrum of a single quadrupolar 14N nucleus using 1D
Fokker-Planck equation and a spherical grid. The calculation
accounts for the second-order quadrupolar shift and lineshape.

Set to reproduce Figure 3d from

          http://dx.doi.org/10.1016/j.jmr.2012.05.024

Translated from rframe_nqi_dante.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    add_citation,
    apodisation,
    basis,
    create,
    dante,
    eeqq2nqi,
    kfigure,
    plot_1d,
    singlerot,
    spinach_capture,
    state,
)
import matplotlib.pyplot as plt


@add_citation('Vitzthum2012', 'DANTE excitation of rotating solids')
def rframe_nqi_dante():
    """DANTE MAS spectrum of a quadrupolar 14N nucleus."""

    # System specification
    sys = {'magnet': 18.8, 'isotopes': ['14N']}
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(1.18e6, 0.50, 1, np.array([0, 0, 0]))

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options
    sys['disable'] = ['trajlevel']
    sys['enable'] = ['prop_cache']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'rate': 62.5e3,
        'axis': [1, 1, 1],
        'max_rank': 35,
        'grid': 'rep_2ang_200pts_sph',
        'sweep': 2000000,
        'npoints': 1024,
        'zerofill': 4096,
        'offset': 2200,
        'spins': ['14N'],
        'rframes': [['14N', 2]],
        'axis_units': 'Hz',
        'rho0': state(spin_system, 'Lz', '14N'),
        'coil': state(spin_system, 'L+', '14N'),
        'verbose': 0,
        'pulse_dur': 1.2e-6,
        'pulse_amp': 88e3,
        'pulse_num': 2,
        'n_periods': 2,
    }

    # Simulation
    fid = singlerot(spin_system, dante, parameters, 'labframe')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.abs(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    rframe_nqi_dante()
