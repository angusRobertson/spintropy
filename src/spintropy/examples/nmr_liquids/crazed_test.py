"""
Long range intermolecular coherences predicted by Warren and
co-workers

        http://dx.doi.org/10.1126/science.8266096

Translated from crazed_test.m

Calculation time: seconds

MATLAB implementation author(s):

    hannah.hogben@chem.ox.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

from spintropy import (
    add_citation,
    apodisation,
    assume,
    basis,
    crazed,
    create,
    crystal,
    equilibrium,
    hamiltonian,
    kfigure,
    plot_2d,
    scale_figure,
    spinach_capture,
)

import matplotlib.pyplot as plt


@add_citation('Warren1993', 'CRAZED distant dipolar field experiment')
def crazed_test():
    """Long range intermolecular coherences (CRAZED experiment)."""

    # Specify system parameters
    sys = {}
    sys['magnet'] = 6.0
    sys['isotopes'] = ['1H', '1H', '1H', '1H']
    inter = {}
    inter['zeeman'] = {'scalar': [2.0, 2.0, 8.0, 8.0]}
    inter['coordinates'] = [
        np.array([0, 0, 0]),
        np.array([1 / 2, 1 / 2, -1 / np.sqrt(2)]) * 1e2,
        np.array([1, 0, 0]) * 1e2,
        np.array([1 / 2, -1 / 2, -1 / np.sqrt(2)]) * 1e2,
    ]
    inter['temperature'] = 100

    # Use the complete basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach code
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['angle'] = np.pi / 2
    parameters['offset'] = 1300
    parameters['sweep'] = 5000
    parameters['npoints'] = [512, 512]
    parameters['zerofill'] = [2048, 2048]
    parameters['spins'] = ['1H']
    parameters['orientation'] = [0, 0, 0]

    # Thermal equilibrium state
    H, Q = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)
    parameters['rho0'] = equilibrium(spin_system, H, Q, [0, 0, 0])

    # CRAZED simulation
    fid = crystal(spin_system, crazed, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['cos'], ['cos']])

    # Fourier transform
    spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    crazed_test()
