"""
1H saturation-recovery experiment on strychnine at 250 MHz.

Translated from sat_rec_strychnine.m

Calculation time: minutes

MATLAB implementation author(s):

    zak.elmachachi@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, kfigure, liquid, plot_1d, sat_rec, spinach_capture, strychnine

import matplotlib.pyplot as plt


def sat_rec_strychnine():
    """1H saturation-recovery experiment on strychnine at 250 MHz."""

    # Read spin system properties
    sys, inter = strychnine(['1H'])

    # Magnetic induction
    sys['magnet'] = 5.9

    # Maximum distance to consider
    sys['tols'] = {'prox_cutoff': 5.0}

    # Greedy parallelisation
    sys['enable'] = ['zte', 'greedy']

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'dibari'
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [200e-12]
    inter['temperature'] = 298

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 1250
    parameters['sweep'] = 2500
    parameters['npoints'] = 4096
    parameters['max_delay'] = 0.5
    parameters['n_delays'] = 10
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fids = liquid(spin_system, sat_rec, parameters, 'nmr')

    # Apodisation
    fids = apodisation(spin_system, fids, [['exp', 6], []])

    # Fourier transform
    spectra = fftshift(fft(fids, axis=0))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectra), parameters)
    plt.show()

    spinach_capture(spectra=spectra)


if __name__ == '__main__':
    sat_rec_strychnine()
