"""
Menthol NMR spectrum from Damien Jeannerat, including the
effect of bad Z1 and Z2 magnet shims.

Translated from pa_menthol.m

Calculation time: minutes.

MATLAB implementation author(s):

    damien.jeannerat@unige.ch

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift
import scipy.io

from spintropy.demodata import demodata_path

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state

import matplotlib.pyplot as plt


def pa_menthol():
    """Menthol NMR spectrum with bad Z1 and Z2 magnet shims."""

    # System and interaction specification
    mat_data = scipy.io.loadmat(demodata_path('mat', 'menthol.mat'), mat_dtype=True, simplify_cells=True)
    sys = mat_data['sys']
    inter = mat_data['inter']

    # Cell arrays as the lists that create() takes
    sys['isotopes'] = sys['isotopes'].tolist()
    sys['labels'] = sys['labels'].tolist()
    inter['zeeman']['scalar'] = inter['zeeman']['scalar'].tolist()
    inter['coupling']['scalar'] = inter['coupling']['scalar'].tolist()

    # Formalism and basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['connectivity'] = 'scalar_couplings'
    bas['approximation'] = 'IK-2'
    bas['prox_level'] = 1
    bas['projections'] = [+1]
    bas['sym_group'] = ['S3', 'S3', 'S3']
    bas['sym_spins'] = [[3, 4, 5], [8, 9, 10], [11, 12, 13]]

    # Algorithms
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters - 1H
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 1000
    parameters['sweep'] = 2000
    parameters['npoints'] = 8192
    parameters['zerofill'] = 65536
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Gaussian apodisation and then bad shims
    fid = apodisation(spin_system, fid, [['gauss', 5]])
    fid = apodisation(spin_system, fid, [['bad-z1', 10]], fp_half=False)
    fid = apodisation(spin_system, fid, [['bad-z2', 40]], fp_half=False)

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    pa_menthol()
