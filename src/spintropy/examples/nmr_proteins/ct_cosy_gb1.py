"""
Constant-time COSY experiment simulation for the GB1 protein.

Simulation time: minutes, faster with a Tesla A100 GPU.

Translated from ct_cosy_gb1.m

MATLAB implementation author(s):

    m.walker@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fftn, fftshift

from spintropy import apodisation, basis, create, kill_spin, liquid, plot_2d, protein, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, ct_cosy, kfigure

import matplotlib.pyplot as plt


def ct_cosy_gb1():
    """Constant-time COSY experiment simulation for the GB1 protein."""

    # Protein data import
    options = {'pdb_mol': 1, 'noshift': 'delete', 'select': 'backbone'}
    sys, inter, _ = protein(demodata_path('pdb', '2N9K.pdb'), demodata_path('bmrb', '2N9K.bmrb'), options)

    # Magnet field
    sys['magnet'] = 14.1

    # Tolerances
    sys['tols'] = {'inter_cutoff': 1.0, 'prox_cutoff': 3.0}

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
    parameters['offset'] = 2400
    parameters['sweep'] = [9000, 9000]
    parameters['npoints'] = [256, 256]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'

    # Spinach housekeeping
    spin_system = create(sys, inter)

    # Kill carbons and nitrogens (protein assumed unlabelled)
    kill_mask_c = [iso == '13C' for iso in spin_system['comp']['isotopes']]
    spin_system = kill_spin(spin_system, kill_mask_c)
    kill_mask_n = [iso == '15N' for iso in spin_system['comp']['isotopes']]
    spin_system = kill_spin(spin_system, kill_mask_n)

    # Build the basis
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, ct_cosy, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqcos'], ['sqcos']])

    # Fourier transform
    spectrum = fftshift(fftn(fid, s=parameters['zerofill']))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.01, 0.125, 0.01, 0.125], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ct_cosy_gb1()
