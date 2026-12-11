"""
Triple-channel PANSY experiment on glycine with natural content
of 13C isotope. Coordinates, shieldings, and J-couplings computed
with DFT.

Translated from pansy_triple_ch.m

Calculation time: seconds

MATLAB implementation author(s):

    andrew.porter@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft2, fftshift

from spintropy import apodisation, basis, create, dilute, g2spinach, gparse, liquid, plot_2d, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import kfigure, scale_figure, pansy_triple

import matplotlib.pyplot as plt


def pansy_triple_ch():
    """Triple-channel PANSY experiment on glycine with natural 13C content."""

    # Read the spin system properties (vacuum DFT calculation)
    options = {'min_j': 3.0, 'no_xyz': 1}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'glycine.log')),
        [['H', '1H'], ['C', '13C'], ['N', '15N']],
        [31.5, 189.2, 400.3],
        options,
    )

    # Magnet field
    sys['magnet'] = 5.9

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

    # Sequence parameters
    parameters = {}
    parameters['sweep'] = [1700, 4500, 8000]
    parameters['offset'] = [900, 3200, 4000]
    parameters['npoints'] = [128, 128, 128]
    parameters['zerofill'] = [512, 512, 512]
    parameters['spins'] = ['1H', '13C', '15N']
    parameters['axis_units'] = 'ppm'

    # Preallocate the answer
    spec_a = np.zeros((parameters['zerofill'][0], parameters['zerofill'][0]), dtype=complex)
    spec_b = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)
    spec_c = np.zeros((parameters['zerofill'][2], parameters['zerofill'][0]), dtype=complex)

    # Generate isotopomers
    subsys = dilute(spin_system, '13C')

    # Loop over isotopomers
    for n in range(len(subsys)):
        # Generate isotopomers
        subsubsys = dilute(subsys[n], '15N')

        # Loop over isotopomers
        for k in range(len(subsubsys)):
            # Build the basis
            subsystem = basis(subsubsys[k], bas)

            # Simulation
            fid = liquid(subsystem, pansy_triple, parameters, 'nmr')

            # Apodisation
            fid['aa'] = apodisation(spin_system, fid['aa'], [['sqcos'], ['sqcos']])
            fid['ab'] = apodisation(spin_system, fid['ab'], [['sqcos'], ['sqcos']])
            fid['ac'] = apodisation(spin_system, fid['ac'], [['sqcos'], ['sqcos']])

            # Fourier transforms
            spec_a = spec_a + fftshift(fft2(fid['aa'], s=(parameters['zerofill'][0], parameters['zerofill'][0])))
            spec_b = spec_b + fftshift(fft2(fid['ab'], s=(parameters['zerofill'][1], parameters['zerofill'][0])))
            spec_c = spec_c + fftshift(fft2(fid['ac'], s=(parameters['zerofill'][2], parameters['zerofill'][0])))

    # Store the original spectral axes
    plot_offset = parameters['offset']
    plot_sweep = parameters['sweep']
    plot_zerofill = parameters['zerofill']
    plot_spins = parameters['spins']

    # Plotting - 1H-15N block
    kfigure()
    scale_figure(np.array([3.0, 1.5]))
    plt.subplot(1, 3, 3)
    parameters['offset'] = [plot_offset[0], plot_offset[2]]
    parameters['sweep'] = [plot_sweep[0], plot_sweep[2]]
    parameters['zerofill'] = [plot_zerofill[0], plot_zerofill[2]]
    parameters['spins'] = [plot_spins[0], plot_spins[2]]
    plot_2d(spin_system, np.real(spec_c), parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'both')

    # Plotting - 1H-13C block
    plt.subplot(1, 3, 2)
    parameters['offset'] = [plot_offset[0], plot_offset[1]]
    parameters['sweep'] = [plot_sweep[0], plot_sweep[1]]
    parameters['zerofill'] = [plot_zerofill[0], plot_zerofill[1]]
    parameters['spins'] = [plot_spins[0], plot_spins[1]]
    plot_2d(spin_system, np.real(spec_b), parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'both')

    # Plotting - 1H-1H block
    plt.subplot(1, 3, 1)
    parameters['sweep'] = plot_sweep[0]
    parameters['offset'] = plot_offset[0]
    parameters['zerofill'] = plot_zerofill[0]
    parameters['spins'] = [plot_spins[0]]
    plot_2d(spin_system, np.real(spec_a), parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'both')
    plt.show()

    spinach_capture(spec_c=spec_c, spec_b=spec_b, spec_a=spec_a)


if __name__ == '__main__':
    pansy_triple_ch()
