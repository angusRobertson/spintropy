"""
Constant-time HSQC experiment simulation for the GB1 protein.

Simulation time: hours, faster with a Tesla A100 GPU.

Translated from ct_hsqc_gb1.m

MATLAB implementation author(s):

    m.walker@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, kill_spin, liquid, plot_2d, protein, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, ct_hsqc, kfigure

import matplotlib.pyplot as plt


def ct_hsqc_gb1():
    """Constant-time HSQC experiment simulation for the GB1 protein."""

    # Protein data import
    options = {'pdb_mol': 1, 'noshift': 'delete', 'select': 'backbone'}
    sys, inter, _ = protein(demodata_path('pdb', '2N9K.pdb'), demodata_path('bmrb', '2N9K.bmrb'), options)

    # Magnet field
    sys['magnet'] = 14.1

    # Tolerances
    sys['tols'] = {'inter_cutoff': 2.0, 'prox_cutoff': 4.0}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['connectivity'] = 'scalar_couplings'
    bas['inter_level'] = 4
    bas['prox_level'] = 1

    # Algorithmic options ('gpu' may be added to the list)
    sys['enable'] = ['zte', 'greedy']

    # Sequence parameters
    parameters = {}
    parameters['J'] = 90
    parameters['sweep'] = [3000, 3000]
    parameters['offset'] = [-7300, 5100]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['15N', '1H']
    parameters['decouple_f2'] = ['15N']
    parameters['axis_units'] = 'ppm'

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Kill carbons (protein assumed unlabelled)
    kill_mask_c = [iso == '13C' for iso in spin_system['comp']['isotopes']]
    spin_system = kill_spin(spin_system, kill_mask_c)

    # Build the basis
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, ct_hsqc, parameters, 'nmr')

    # Apodisation
    fid['pos'] = apodisation(spin_system, fid['pos'], [['sqcos'], ['sqcos']])
    fid['neg'] = apodisation(spin_system, fid['neg'], [['sqcos'], ['sqcos']])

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
    plot_2d(spin_system, -np.real(spectrum), parameters, 20, [0.1, 0.5, 0.1, 0.5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ct_hsqc_gb1()
