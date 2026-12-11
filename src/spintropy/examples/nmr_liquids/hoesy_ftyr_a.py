"""
(1H) -> (19F) HOESY spectrum of fluorotyrosine, with the magneti-
sation transfer direction picked so as to minimise the time that
19F spends in the transverse plane. This is the only way to run
this sequence in proteins because aromatic 19F T2 is short.

Translated from hoesy_ftyr_a.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, g2spinach, gparse, liquid, plot_2d, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, hoesy, kfigure

import matplotlib.pyplot as plt


def hoesy_ftyr_a():
    """(1H) -> (19F) HOESY spectrum of fluorotyrosine."""

    # Read 3-fluorotyrosine DFT calculation
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', '3_fluoro_tyr.log')),
        [['H', '1H'], ['F', '19F']],
        [31.82, 192.97],
    )

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 3

    # Relaxation theory parameters, correlation time of a large protein
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'IME'
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [10e-9]
    inter['temperature'] = 298

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 5.0, 'inter_cutoff': 2.0}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters, with quite a long mixing time
    parameters = {}
    parameters['tmix'] = 0.5
    parameters['sweep'] = [4000, 2500]
    parameters['offset'] = [3000, -70000]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['1H', '19F']
    parameters['decouple_f1'] = ['19F']
    parameters['axis_units'] = 'ppm'
    parameters['needs'] = ['rho_eq']

    # Simulation
    fid = liquid(spin_system, hoesy, parameters, 'nmr')

    # Apodisation
    fid['cos'] = apodisation(spin_system, fid['cos'], [['sqcos'], ['sqcos']])
    fid['sin'] = apodisation(spin_system, fid['sin'], [['sqcos'], ['sqcos']])

    # F2 Fourier transform
    f1_cos = np.real(fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0))
    f1_sin = np.real(fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0))

    # Form States signal
    f1_states = f1_cos - 1j * f1_sin

    # F1 Fourier transform
    spectrum = fftshift(fft(f1_states, parameters['zerofill'][0], axis=1), axes=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'negative')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hoesy_ftyr_a()
