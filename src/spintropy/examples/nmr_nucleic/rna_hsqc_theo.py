"""
1H-13C HSQC spectrum of the example RNA molecule provided by
the Wagner group.

Calculation time: minutes

Shunsuke Imai
Scott Robson
Gerhard Wagner
Zenawi Welderufael

Translated from rna_hsqc_theo.m

MATLAB implementation author(s):

    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, liquid, nuclacid, plot_2d, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, hsqc, kfigure

import matplotlib.pyplot as plt


def rna_hsqc_theo():
    """1H-13C HSQC spectrum of the example RNA molecule."""

    # Import RNA data
    options = {'noshift': 'delete', 'deut_list': []}
    sys, inter = nuclacid(
        demodata_path('pdb', 'example.pdb'), demodata_path('txt', 'example_nucleic_shifts.txt'), options
    )

    # Magnet field
    sys['magnet'] = 17.62

    # Tolerances
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 5.0}
    sys['disable'] = ['krylov', 'colorbar']
    sys['enable'] = ['zte', 'greedy']

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['connectivity'] = 'scalar_couplings'
    bas['inter_level'] = 4
    bas['prox_level'] = 1

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 5.0

    # Sequence parameters
    parameters = {}
    parameters['J'] = 90
    parameters['sweep'] = [2500, 2000]
    parameters['offset'] = [22000, 6000]
    parameters['npoints'] = [128, 256]
    parameters['zerofill'] = [1024, 1024]
    parameters['spins'] = ['13C', '1H']
    parameters['decouple_f1'] = ['1H']
    parameters['decouple_f2'] = ['13C']
    parameters['axis_units'] = 'ppm'

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Build the basis
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, hsqc, parameters, 'nmr')

    # Apodisation
    fid['pos'] = apodisation(spin_system, fid['pos'], [['cos'], ['cos']])
    fid['neg'] = apodisation(spin_system, fid['neg'], [['cos'], ['cos']])

    # F2 Fourier transform
    f1_pos = fftshift(fft(fid['pos'], parameters['zerofill'][1], axis=0), axes=0)
    f1_neg = fftshift(fft(fid['neg'], parameters['zerofill'][1], axis=0), axes=0)

    # Form States signal
    fid_states = f1_pos + np.conj(f1_neg)

    # F1 Fourier transform
    spectrum = fftshift(fft(fid_states, parameters['zerofill'][0], axis=1), axes=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.1, 0.5, 0.1, 0.5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    rna_hsqc_theo()
