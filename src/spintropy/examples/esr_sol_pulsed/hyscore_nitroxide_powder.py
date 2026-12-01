"""
Powder-averaged HYSCORE on a 14N nitroxide radical. Time-domain
simulation in Liouville space. Set to reproduce Figure 2a from

          http://dx.doi.org/10.1080/00268979809483260

Translated from hyscore_nitroxide_powder.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    apodisation,
    basis,
    create,
    eeqq2nqi,
    hyscore,
    kfigure,
    plot_2d,
    powder,
    scale_figure,
    spinach_capture,
    state,
)


@add_citation('Szosenfogel1998', 'HYSCORE with ideal and non-ideal pulses')
def hyscore_nitroxide_powder():
    """Powder-averaged HYSCORE on a 14N nitroxide radical."""

    # Magnet field
    sys = {}
    sys['magnet'] = 0.350

    # System specification
    sys['isotopes'] = ['14N', 'E']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0, 2.0000]}
    inter['coupling'] = {'scalar': [[None, None], [None, None]], 'matrix': [[None, None], [None, None]]}
    inter['coupling']['scalar'][0][1] = 5e6
    inter['coupling']['matrix'][0][0] = eeqq2nqi(2.4e6, 0.5, 1, [0, 0, 0])

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Disable trajectory-level SSR algorithms
    sys['disable'] = ['trajlevel', 'colorbar']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set the sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['offset'] = 0
    parameters['nsteps'] = [128, 128]
    parameters['zerofill'] = [256, 256]
    parameters['sweep'] = 20e6
    parameters['tau'] = 136e-9
    parameters['grid'] = 'rep_2ang_800pts_sph'
    parameters['axis_units'] = 'MHz'
    parameters['verbose'] = 0

    # Simulation
    fid = powder(spin_system, hyscore, parameters, 'esr')

    # Centre signal suppression
    fid = fid - np.mean(np.mean(fid))

    # Apodisation
    fid = apodisation(spin_system, fid, [['cos'], ['cos']])

    # Fourier transform
    spectrum = fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.025, 0.5, 0.025, 0.5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hyscore_nitroxide_powder()
