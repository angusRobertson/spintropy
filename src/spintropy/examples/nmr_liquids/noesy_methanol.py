"""
NOESY spectrum of 13C methanol. J-couplings from Pecul and Helgaker,
CSA tensors from DFT. Note the presence of cross-peaks between 13C
doublet components.

Translated from noesy_methanol.m

Calculation time: seconds

MATLAB implementation author(s):

    tim.claridge@chem.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, g2spinach, gparse, liquid, plot_2d, shift_iso, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, noesy, kfigure

import matplotlib.pyplot as plt


def noesy_methanol():
    """NOESY spectrum of 13C methanol."""

    # Spin system properties (vacuum DFT calculation)
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'methanol.log')),
        [['H', '1H'], ['C', '13C']],
        [31.8, 182.4],
        {},
    )

    # Remove the OH proton
    sys['isotopes'] = sys['isotopes'][:-1]
    inter['coordinates'] = inter['coordinates'][:-1]
    inter['zeeman']['matrix'] = inter['zeeman']['matrix'][:-1]

    # Put all chemical shifts on resonance
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], [0, 1, 2, 3], [0, 0, 0, 0])

    # Magnet field
    sys['magnet'] = 14.1

    # Assign J-couplings
    n = 4
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 141
    inter['coupling']['scalar'][0][2] = 141
    inter['coupling']['scalar'][0][3] = 141
    inter['coupling']['scalar'][1][2] = -11
    inter['coupling']['scalar'][2][3] = -11
    inter['coupling']['scalar'][1][3] = -11

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'IME'
    inter['temperature'] = 298
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [50e-12]

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['tmix'] = 0.5
    parameters['offset'] = 0
    parameters['sweep'] = [300, 300]
    parameters['npoints'] = [256, 256]
    parameters['zerofill'] = [1024, 1024]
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
    plot_2d(spin_system, -np.real(spectrum), parameters, 20, [0.05, 0.5, 0.05, 0.5], 2, 256, 6, 'both')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    noesy_methanol()
