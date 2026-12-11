"""
1H-1H NOESY spectrum of the example RNA molecule provided by
the Gerhard Wagner group at Harvard University.

Calculation time: hours

Shunsuke Imai
Scott Robson
Gerhard Wagner
Zenawi Welderufael

Translated from rna_noesy_theo.m

MATLAB implementation author(s):

    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, kill_spin, liquid, nuclacid, plot_2d, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import scale_figure, noesy, kfigure

import matplotlib.pyplot as plt


def rna_noesy_theo():
    """1H-1H NOESY spectrum of the example RNA molecule."""

    # Import RNA data
    options = {
        'noshift': 'delete',
        'deut_list': ['GUA:H1', 'GUA:H21', 'GUA:H22', 'CYT:H41', 'CYT:H42', 'URI:H3', 'ADE:H61', 'ADE:H62'],
    }
    sys, inter = nuclacid(
        demodata_path('pdb', 'example.pdb'), demodata_path('txt', 'example_nucleic_shifts.txt'), options
    )

    # Magnet field
    sys['magnet'] = 17.62

    # Tolerances
    sys['tols'] = {'inter_cutoff': 1.0, 'prox_cutoff': 5.0}
    sys['disable'] = ['krylov', 'colorbar']
    sys['enable'] = ['zte', 'prop_cache', 'greedy']

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'kite'
    inter['equilibrium'] = 'zero'
    inter['tau_c'] = [3e-9]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['connectivity'] = 'scalar_couplings'
    bas['inter_level'] = 5
    bas['prox_level'] = 3

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Kill carbons and nitrogens (RNA assumed unlabelled)
    kill_mask_c = [iso == '13C' for iso in spin_system['comp']['isotopes']]
    spin_system = kill_spin(spin_system, kill_mask_c)
    kill_mask_n = [iso == '15N' for iso in spin_system['comp']['isotopes']]
    spin_system = kill_spin(spin_system, kill_mask_n)

    # Build the basis
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['tmix'] = 0.200
    parameters['offset'] = 3473
    parameters['sweep'] = [7500, 7500]
    parameters['npoints'] = [512, 1024]
    parameters['zerofill'] = [1024, 4096]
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
    plot_2d(
        spin_system, -np.real(spectrum), parameters, 20, np.array([0.01, 0.5, 0.01, 0.5]) / 200, 2, 256, 6, 'positive'
    )
    plt.show()

    # The spectrum under the name the comparison joins on
    spec = spectrum
    spinach_capture(spec=spec)


if __name__ == '__main__':
    rna_noesy_theo()
