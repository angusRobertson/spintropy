"""
Pulse-acquire FFT ESR on 2-methoxy-1,4-benzoquinone radical in
liquid state. Set to reproduce Figure 1 in

            http://dx.doi.org/10.1002/mrc.1260280313

Simple common linewidth is used as a relaxation model.

Translated from pulse_acquire_benzoquinone.m

Calculation time: seconds

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    acquire,
    add_citation,
    apodisation,
    basis,
    create,
    kfigure,
    liquid,
    mt2hz,
    plot_1d,
    spinach_capture,
    state,
)


@add_citation('Joela1990', 'Benzoquinone radical ESR and ENDOR parameters')
def pulse_acquire_benzoquinone():
    """Pulse-acquire FFT ESR of 2-methoxy-1,4-benzoquinone radical."""

    # Magnet induction
    sys = {'magnet': 0.33}

    # Isotope list
    sys['isotopes'] = ['E', '1H', '1H', '1H', '1H', '1H', '1H']

    # Zeeman interactions and couplings
    inter = {'zeeman': {'scalar': [2.004577, 0, 0, 0, 0, 0, 0]}}
    inter['coupling'] = {'scalar': [[None] * 7 for _ in range(7)]}
    inter['coupling']['scalar'][1][0] = mt2hz(0.08)
    inter['coupling']['scalar'][2][0] = mt2hz(0.08)
    inter['coupling']['scalar'][3][0] = mt2hz(0.08)
    inter['coupling']['scalar'][4][0] = mt2hz(-0.059)
    inter['coupling']['scalar'][5][0] = mt2hz(-0.364)
    inter['coupling']['scalar'][6][0] = mt2hz(-0.204)

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 1e6

    # Basis set
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'none',
        'longitudinal': [['1H']],
        'projections': [+1],
        'sym_group': ['S3'],
        'sym_spins': [[1, 2, 3]],
    }

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'spins': ['E'],
        'rho0': state(spin_system, 'L+', 'E'),
        'coil': state(spin_system, 'L+', 'E'),
        'decouple': [],
        'offset': -1e7,
        'sweep': 3e7,
        'npoints': 1024,
        'zerofill': 4096,
        'axis_units': 'GHz-labframe',
        'derivative': 1,
        'invert_axis': 1,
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
    pulse_acquire_benzoquinone()
