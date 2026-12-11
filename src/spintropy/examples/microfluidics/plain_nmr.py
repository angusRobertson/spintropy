"""
NMR spectrum of the reaction mixture in the absence of
chemical kinetics and spatial dynamics.

Translated from plain_nmr.m

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    madhukar.said@ugent.be
    bruno.linclau@ugent.be
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    acquire,
    apodisation,
    basis,
    create,
    dac_reaction,
    kfigure,
    liquid,
    plot_1d,
    spinach_capture,
    state,
)


def plain_nmr():
    """NMR spectrum of the reaction mixture without kinetics."""

    # Import Diels-Alder cycloaddition
    sys, inter, bas, _kin = dac_reaction()

    # Equal concentrations, no solvent
    inter['chem']['concs'] = [1, 1, 1, 1, 0]

    # Magnet field
    sys['magnet'] = 14.1

    # Greedy parallelisation
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters - 1H
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H', 'chem')
    parameters['coil'] = state(spin_system, 'L+', '1H', 'chem')
    parameters['decouple'] = []
    parameters['offset'] = 2328
    parameters['sweep'] = 3500
    parameters['npoints'] = 4096
    parameters['zerofill'] = 16384
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    plain_nmr()
