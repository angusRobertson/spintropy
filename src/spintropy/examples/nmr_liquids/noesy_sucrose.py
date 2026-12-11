"""
NOESY spectrum of sucrose (magnetic parameters computed with DFT).

Translated from noesy_sucrose.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, g2spinach, gparse, liquid, plot_2d, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, noesy, kfigure

import matplotlib.pyplot as plt


def noesy_sucrose():
    """NOESY spectrum of sucrose."""

    # Spin system properties (vacuum DFT calculation)
    options = {'min_j': 1.0}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'sucrose.log')), [['H', '1H']], 31.8, options
    )

    # Magnet field
    sys['magnet'] = 5.9

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 3

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'IME'
    inter['temperature'] = 298
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [200e-12]

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['disable'] = ['krylov']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['tmix'] = 0.5
    parameters['offset'] = 800
    parameters['sweep'] = [1700, 1700]
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'
    parameters['needs'] = ['rho_eq']

    # Simulation
    fid = liquid(spin_system, noesy, parameters, 'nmr')

    # Apodisation
    fid['cos'] = apodisation(spin_system, fid['cos'], [['sqcos'], ['sqcos']])
    fid['sin'] = apodisation(spin_system, fid['sin'], [['sqcos'], ['sqcos']])

    # F2 Fourier transform
    f1_cos = np.real(fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0))
    f1_sin = np.real(fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0))

    # States signal
    f1_states = f1_cos - 1j * f1_sin

    # F1 Fourier transform
    spectrum = fftshift(fft(f1_states, parameters['zerofill'][0], axis=1), axes=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, -np.real(spectrum), parameters, 20, [0.01, 0.1, 0.01, 0.1], 2, 256, 6, 'both')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    noesy_sucrose()
