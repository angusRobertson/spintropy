"""
1H-1H NOESY spectrum of ubiquitin with 65 ms mixing time. It is
assumed that the protein is not 13C- or 15N-labelled.

Translated from noesy_ubiquitin.m

Calculation time: hours.

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, kill_spin, liquid, plot_2d, protein, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import scale_figure, noesy, kfigure

import matplotlib.pyplot as plt


def noesy_ubiquitin():
    """1H-1H NOESY spectrum of ubiquitin with 65 ms mixing time."""

    # Protein data import
    options = {'pdb_mol': 1, 'select': 'all', 'noshift': 'delete'}
    # DIV: 1c4477487072a889b7954b
    options['csa_file'] = demodata_path('csa', '1D3Z.csa')
    sys, inter, _ = protein(demodata_path('pdb', '1D3Z.pdb'), demodata_path('bmrb', '1D3Z.bmrb'), options)

    # Magnet field
    sys['magnet'] = 21.1356

    # Tolerances
    sys['tols'] = {'inter_cutoff': 2.0, 'prox_cutoff': 4.0}

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'kite'
    inter['equilibrium'] = 'zero'
    inter['tau_c'] = [5e-9]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['connectivity'] = 'scalar_couplings'
    bas['inter_level'] = 4
    bas['prox_level'] = 3

    # Algorithmic options
    sys['enable'] = ['zte', 'prop_cache', 'greedy']

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Kill carbons and nitrogens (protein assumed unlabelled)
    kill_mask_c = [iso == '13C' for iso in spin_system['comp']['isotopes']]
    spin_system = kill_spin(spin_system, kill_mask_c)
    kill_mask_n = [iso == '15N' for iso in spin_system['comp']['isotopes']]
    spin_system = kill_spin(spin_system, kill_mask_n)

    # Build the basis
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['tmix'] = 0.065
    parameters['offset'] = 4250
    parameters['sweep'] = [11750, 11750]
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'
    parameters['rho0'] = state(spin_system, 'Lz', '1H', 'cheap')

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
    plot_2d(spin_system, -np.real(spectrum), parameters, 20, [0.00125, 0.0125, 0.00125, 0.0125], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    noesy_ubiquitin()
