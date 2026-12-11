"""
NMR spectrum of 17O enriched water inside a fullerene cage. A rather
exotic combination of quadrupolar relaxation on the oxygen and H-O
scalar coupling is driving proton relaxation in this case. 17O quad-
rupolar parameters in gaseous (assumed to be) water are coming from
http://dx.doi.org/10.1063/1.1672122 (Table III).

Translated from quad_scalar_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import acquire, add_citation, basis, create, eeqq2nqi, kfigure, liquid, plot_1d, spinach_capture, state


@add_citation('Spiess1969', 'Water 17O quadrupole coupling parameters')
def quad_scalar_1():
    """17O enriched water NMR with quadrupolar relaxation effects."""

    # System specification
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H', '17O']}
    inter = {'coupling': {'scalar': [[None, None, None], [None, None, None], [None, None, None]]}}
    inter['coupling']['scalar'][0][1] = 0
    inter['coupling']['scalar'][0][2] = 80
    inter['coupling']['scalar'][1][2] = 80
    inter['coupling']['matrix'] = [[None, None, None], [None, None, None], [None, None, None]]
    inter['coupling']['matrix'][2][2] = eeqq2nqi(9.82e6, 0.407, 5 / 2, [0, 0, 0])

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [1e-13]

    # Basis specification
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 500
    parameters['npoints'] = 512
    parameters['zerofill'] = 2048
    parameters['axis_units'] = 'Hz'

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    quad_scalar_1()
