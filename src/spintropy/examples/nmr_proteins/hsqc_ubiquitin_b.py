"""
1H-15N HSQC of human ubiquitin, without 1H decoupling in F1 and
15N decoupling in F2. Nitrogen-proton multiplicity is retained
in both dimensions.

Calculation time: hours, faster with a Tesla A100 GPU.

Zenawi Welderufael

Translated from hsqc_ubiquitin_b.m

MATLAB implementation author(s):

    Luke Edwards
    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, liquid, plot_2d, protein, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, hsqc, kfigure

import matplotlib.pyplot as plt


def hsqc_ubiquitin_b():
    """1H-15N HSQC of human ubiquitin, without N-H decoupling."""

    # Protein data import
    options = {'pdb_mol': 1, 'noshift': 'delete', 'select': 'backbone-hsqc'}
    sys, inter, _ = protein(demodata_path('pdb', '1D3Z.pdb'), demodata_path('bmrb', '1D3Z.bmrb'), options)

    # Magnet field
    sys['magnet'] = 14.1

    # Tolerances
    sys['tols'] = {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['connectivity'] = 'scalar_couplings'
    bas['inter_level'] = 4
    bas['prox_level'] = 1

    # Algorithmic options ('gpu' may be added to the list)
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['J'] = 90
    parameters['sweep'] = [2400, 4800]
    parameters['offset'] = [-7000, 4500]
    parameters['npoints'] = [256, 256]
    parameters['zerofill'] = [1024, 1024]
    parameters['spins'] = ['15N', '1H']
    parameters['decouple_f1'] = ['13C']
    parameters['decouple_f2'] = ['13C']
    parameters['axis_units'] = 'ppm'

    # Simulation
    fid = liquid(spin_system, hsqc, parameters, 'nmr')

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
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.1, 0.5, 0.1, 0.5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hsqc_ubiquitin_b()
