"""
Methyl radical simulation, ORCA import. The uncommon signal
intensity pattern comes from g-HFC cross-correlation.

Translated from orca_import_example.m

MATLAB implementation author(s):

    luca.sementa@pi.ipcf.cnr.it

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    acquire,
    apodisation,
    basis,
    create,
    gauss2mhz,
    kfigure,
    liquid,
    oparse,
    plot_1d,
    spinach_capture,
    state,
)
from spintropy.demodata import demodata_path


def orca_import_example():
    """Methyl radical ESR from ORCA import."""

    # System properties (vacuum DFT calculation)
    props = oparse(demodata_path('gaussian', 'orca_methyl_radical.out'))

    # Isotopes
    sys = {'isotopes': ['E', '1H', '1H', '1H']}

    # Zeeman interactions
    inter = {'zeeman': {'matrix': [None, None, None, None]}}
    inter['zeeman']['matrix'][0] = props['g_tensor']['matrix']

    # Hyperfine couplings
    inter['coupling'] = {'matrix': [[None] * 4 for _ in range(4)]}
    inter['coupling']['matrix'][0][1] = 1e6 * gauss2mhz(props['hfc']['full']['matrix'][1])
    inter['coupling']['matrix'][0][2] = 1e6 * gauss2mhz(props['hfc']['full']['matrix'][2])
    inter['coupling']['matrix'][0][3] = 1e6 * gauss2mhz(props['hfc']['full']['matrix'][3])

    # Magnet induction
    sys['magnet'] = 0.339

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [5e-10]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['E'],
        'rho0': state(spin_system, 'L+', 'E'),
        'coil': state(spin_system, 'L+', 'E'),
        'decouple': [],
        'sweep': 5e8,
        'npoints': 512,
        'zerofill': 1024,
        'axis_units': 'mT',
        'derivative': 1,
        'invert_axis': 0,
    }

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'esr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['none']])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    orca_import_example()
