"""
Three-site position exchange for a deuterium nucleus. The sites
differ in the chemical shift and the orientation of the quadru-
polar tensor. Set to reproduce Figure 2 in:

           https://doi.org/10.1016/j.jmr.2021.106974

Translated from fig2_three_site.m

Calculation time: seconds.

MATLAB implementation author(s):

    umitakbey@gmail.com
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    acquire,
    add_citation,
    apodisation,
    basis,
    create,
    kfigure,
    plot_1d,
    singlerot,
    spinach_capture,
    state,
    weblab2nqi,
)
import matplotlib.pyplot as plt


@add_citation('Akbey2021', '2H-13C MAS NMR protein dynamics')
def fig2_three_site():
    """2H MAS with three-site position exchange."""

    # Magnet field
    sys = {'magnet': 9.4}

    # Spin system
    sys['isotopes'] = ['2H', '2H', '2H']

    # Quadrupolar interactions
    Q1, Q2, Q3 = weblab2nqi(0.16e6, 0, 1, 0, np.arccos(1 / 3), 2 * np.pi / 3, 3)
    inter = {'coupling': {'matrix': [[None, None, None], [None, None, None], [None, None, None]]}}
    inter['coupling']['matrix'][0][0] = Q1
    inter['coupling']['matrix'][1][1] = Q2
    inter['coupling']['matrix'][2][2] = Q3

    # Kinetics
    inter['chem'] = {
        'parts': [[0], [1], [2]],
        'rates': 1e4 * np.array([[-2, 1, 1], [1, -2, 1], [1, 1, -2]]),
        'concs': [1.0, 1.0, 1.0],
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['2H'],
        'rho0': state(spin_system, 'L+', '2H', 'chem'),
        'coil': state(spin_system, 'L+', '2H'),
        'decouple': [],
        'offset': 0,
        'sweep': 0.4e6,
        'npoints': 1024,
        'zerofill': 1024,
        'axis_units': 'kHz',
        'invert_axis': 1,
        'grid': 'rep_2ang_800pts_sph',
        'rate': 8500,
        'axis': [1, 1, 1],
        'max_rank': 25,
    }

    # Acquisition
    fid = singlerot(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['none']])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    fig2_three_site()
