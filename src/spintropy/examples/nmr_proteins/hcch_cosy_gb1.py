"""
3D HCCH COSY experiment on GB1 protein.

Translated from hcch_cosy_gb1.m

Calculation time: hours.

MATLAB implementation author(s):

    m.walker@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, kill_spin, liquid, plot_3d, protein, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import hcch_cosy, kfigure

import matplotlib.pyplot as plt


def hcch_cosy_gb1():
    """3D HCCH COSY experiment on GB1 protein."""

    # Protein data import
    options = {'pdb_mol': 1, 'noshift': 'delete', 'select': 'all'}
    sys, inter, _ = protein(demodata_path('pdb', '2N9K.pdb'), demodata_path('bmrb', '2N9K.bmrb'), options)

    # Magnet field
    sys['magnet'] = 14.1

    # Tolerances
    sys['tols'] = {'inter_cutoff': 20.0, 'prox_cutoff': 4.0}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['connectivity'] = 'scalar_couplings'
    bas['inter_level'] = 4
    bas['prox_level'] = 1

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy', 'prop_cache']

    # Sequence parameters
    parameters = {}
    parameters['J_ch'] = 140
    parameters['J_cc'] = 35
    parameters['delta'] = 1.1e-3
    parameters['sweep'] = [6000, 13000, 6000]
    parameters['spins'] = ['1H', '13C', '1H']
    parameters['offset'] = [2500, 7000, 2500]
    parameters['npoints'] = [128, 128, 128]
    parameters['zerofill'] = [256, 256, 256]
    parameters['decouple_f3'] = ['13C']
    parameters['axis_units'] = 'ppm'

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Kill nitrogens (not relevant)
    kill_mask_n = [iso == '15N' for iso in spin_system['comp']['isotopes']]
    spin_system = kill_spin(spin_system, kill_mask_n)

    # Build the basis
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, hcch_cosy, parameters, 'nmr')

    # Apodisation
    for name in fid:
        fid[name] = apodisation(spin_system, fid[name], [['sqcos'], ['sqcos'], ['sqcos']])

    # F3 Fourier transform
    f3_pos_pos = fftshift(fft(fid['pos_pos'], n=parameters['zerofill'][2], axis=2), axes=2)
    f3_pos_neg = fftshift(fft(fid['pos_neg'], n=parameters['zerofill'][2], axis=2), axes=2)
    f3_neg_pos = fftshift(fft(fid['neg_pos'], n=parameters['zerofill'][2], axis=2), axes=2)
    f3_neg_neg = fftshift(fft(fid['neg_neg'], n=parameters['zerofill'][2], axis=2), axes=2)

    # Absorption part of F3 signal
    f3_pos = f3_pos_pos + np.conj(f3_neg_neg)
    f3_neg = f3_neg_pos + np.conj(f3_pos_neg)

    # F2 Fourier transform
    f3f2_pos = fftshift(fft(f3_pos, n=parameters['zerofill'][1], axis=1), axes=1)
    f3f2_neg = fftshift(fft(f3_neg, n=parameters['zerofill'][1], axis=1), axes=1)

    # Absorption part of F2 signal
    f3f2 = f3f2_pos + np.conj(f3f2_neg)

    # F1 Fourier transform
    spectrum = fftshift(fft(f3f2, n=parameters['zerofill'][0], axis=0), axes=0)

    # Plotting
    kfigure()
    plot_3d(spin_system, np.imag(spectrum), parameters, 10, [0.05, 0.25, 0.05, 0.25], 2, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hcch_cosy_gb1()
