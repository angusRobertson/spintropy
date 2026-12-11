"""
Gradient-selected COSY spectrum of strychnine.

Translated from gcosy90_strychnine.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    gareth.charnock@oerc.ox.ac.uk
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    apodisation,
    basis,
    create,
    gcosy,
    kfigure,
    liquid,
    plot_2d,
    scale_figure,
    spinach_capture,
    strychnine,
)

import matplotlib.pyplot as plt


def gcosy90_strychnine():
    """Gradient-selected COSY spectrum of strychnine."""

    # Read the spin system properties
    sys, inter = strychnine(['1H'])

    # Magnet field
    sys['magnet'] = 5.9

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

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
    parameters['angle'] = np.pi / 2
    parameters['offset'] = 1200
    parameters['sweep'] = 2200
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'
    parameters['g_amp'] = 3
    parameters['g_dur'] = 2e-3
    parameters['g_stab_del'] = 2e-4
    parameters['s_len'] = 1.5
    parameters['pathway'] = 'P+N'

    # Simulation
    fid = liquid(spin_system, gcosy, parameters, 'nmr')

    # Apodisation
    fid['pos'] = apodisation(spin_system, fid['pos'], [['sqcos'], ['sqcos']])
    fid['neg'] = apodisation(spin_system, fid['neg'], [['sqcos'], ['sqcos']])

    # F2 Fourier transform
    f1_pos = fftshift(fft(fid['pos'], parameters['zerofill'][1], axis=0), axes=0)
    f1_neg = fftshift(fft(fid['neg'], parameters['zerofill'][1], axis=0), axes=0)

    # Form echo/anti-echo signal
    fid_states = f1_pos + np.conj(f1_neg)

    # F1 Fourier transform
    spectrum = fftshift(fft(fid_states, parameters['zerofill'][0], axis=1), axes=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    gcosy90_strychnine()
