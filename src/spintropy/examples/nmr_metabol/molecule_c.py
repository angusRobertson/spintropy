"""
1H NMR spectrum of a molecule from the GISSMO database.

Translated from molecule_c.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, create, liquid, plot_1d, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import gissmo2spinach, acquire, kfigure

import matplotlib.pyplot as plt


def molecule_c():
    """1H NMR spectrum of a molecule from the GISSMO database."""

    # Import GISSMO dataset
    xml_file = demodata_path('xml', 'molecule_c.xml')
    sys, inter = gissmo2spinach(xml_file, 1)

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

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
    parameters['offset'] = 2500
    parameters['sweep'] = 5000
    parameters['npoints'] = 4096
    parameters['zerofill'] = 16536
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['gauss', 10]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    molecule_c()
