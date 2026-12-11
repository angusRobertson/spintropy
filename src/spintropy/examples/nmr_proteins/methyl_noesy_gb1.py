"""
1H-1H NOESY spectrum of GB1 with everything deuterated except
methyl groups. Deuteria are kept in the spin system because
they are a part of the coupling network; methyl group rotation
is not accounted for in this simulation.

Translated from methyl_noesy_gb1.m

Calculation time: hours.

MATLAB implementation author(s):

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


def methyl_noesy_gb1():
    """1H-1H NOESY spectrum of GB1 with deuterated non-methyl protons."""

    # Protein data import
    options = {'pdb_mol': 1, 'select': 'all', 'noshift': 'delete', 'deuterate': 'non-Me'}
    # DIV: 0dce2b6ff29011b3aae3df
    options['csa_file'] = demodata_path('csa', '2N9K.csa')
    sys, inter, _ = protein(demodata_path('pdb', '2N9K.pdb'), demodata_path('bmrb', '2N9K.bmrb'), options)

    # Magnet field
    sys['magnet'] = 21.1356

    # Tolerances
    sys['tols'] = {
        # Only significant DD couplings
        'inter_cutoff': 100,
        # Increase till convergence
        'prox_cutoff': 5.0,
    }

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
    # Pairwise approximation
    bas['inter_level'] = 2
    bas['prox_level'] = 2

    # Algorithmic options
    sys['enable'] = ['zte', 'prop_cache', 'op_cache', 'greedy']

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
    parameters['tmix'] = 200e-3
    parameters['offset'] = 750
    parameters['sweep'] = [3000, 3000]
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
    methyl_noesy_gb1()
