"""
Earth's field NMR Simulation for 2,6-difluoropyridine; replicates
simulated spectra in Figure 7 of

            https://doi.org/10.1016/j.jmr.2023.107540

without the weighted addition of the uncoupled 1H signal.

Translated from earth_field_dfp.m

Calculation time: seconds.

MATLAB implementation author(s):

    adamaltenhof@gmail.com
    kaseman1@llnl.gov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    add_citation,
    basis,
    create,
    idxof,
    kfigure,
    kgrid,
    kxlabel,
    liquid,
    scale_figure,
    spin,
    spinach_capture,
    sweep2ticks,
    zerofield,
)

import matplotlib.pyplot as plt


@add_citation('Altenhof2023', 'Quadrupolar relaxation in Earth field NMR')
def earth_field_dfp():
    """Earth's field NMR simulation for 2,6-difluoropyridine."""

    # Earth's field
    sys = {}
    sys['magnet'] = 2 * np.pi * 2312.45 / spin('1H')[1]

    # Isotopes and labels
    sys['isotopes'] = ['1H', '1H', '1H', '19F', '19F', '14N']
    sys['labels'] = ['H3', 'H4', 'H5', 'F2', 'F6', 'N1']

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [6.98, 8.06, 6.98, -70.69, -70.69, 0]}

    # J-couplings (experimental); Table 2 makes no sense for H3-N1 and H5-N1
    inter['coupling'] = {'scalar': [[None] * 6 for _ in range(6)]}
    inter['coupling']['scalar'][idxof(sys, 'F2')][idxof(sys, 'N1')] = 37.35
    inter['coupling']['scalar'][idxof(sys, 'F6')][idxof(sys, 'N1')] = 37.35
    inter['coupling']['scalar'][idxof(sys, 'H3')][idxof(sys, 'N1')] = (1.03 + 0.71) / 2
    inter['coupling']['scalar'][idxof(sys, 'H5')][idxof(sys, 'N1')] = (1.03 + 0.71) / 2
    inter['coupling']['scalar'][idxof(sys, 'H3')][idxof(sys, 'F2')] = -2.47
    inter['coupling']['scalar'][idxof(sys, 'H5')][idxof(sys, 'F6')] = -2.47
    inter['coupling']['scalar'][idxof(sys, 'H4')][idxof(sys, 'F2')] = 8.08
    inter['coupling']['scalar'][idxof(sys, 'H4')][idxof(sys, 'F6')] = 8.08
    inter['coupling']['scalar'][idxof(sys, 'H5')][idxof(sys, 'F2')] = 1.29
    inter['coupling']['scalar'][idxof(sys, 'H3')][idxof(sys, 'F6')] = 1.29
    inter['coupling']['scalar'][idxof(sys, 'F2')][idxof(sys, 'F6')] = -12.23
    inter['coupling']['scalar'][idxof(sys, 'H3')][idxof(sys, 'H4')] = 7.92
    inter['coupling']['scalar'][idxof(sys, 'H5')][idxof(sys, 'H4')] = 7.92
    inter['coupling']['scalar'][idxof(sys, 'H3')][idxof(sys, 'H5')] = 0.55

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'

    # Sequence parameters
    parameters = {}
    parameters['sweep'] = 1e4
    parameters['npoints'] = 60000
    parameters['zerofill'] = 2**19
    parameters['offset'] = 0
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 0
    parameters['detection'] = 'uniaxial'
    parameters['flip_angle'] = np.pi / 2

    # Enable zero track elimination, with optional GPU arithmetic
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # 14N relaxation rates, Hz
    R_14N = [0, 10, 100, 500, 1e3, 1e4, 1e5, 1e6]

    # Get the figure going
    kfigure()
    scale_figure(np.array([1.0, 2.0]))

    # Loop over 14N relaxation rates
    for n in range(len(R_14N)):
        # Set relaxation rates
        inter['r1_rates'] = [0.22, 0.22, 0.22, 0.22, 0.22, R_14N[n]]
        inter['r2_rates'] = [0.22, 0.22, 0.22, 0.22, 0.22, R_14N[n]]

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Simulation
        fid = liquid(spin_system, zerofield, parameters, 'labframe')

        # Fourier transform
        spectrum = fftshift(fft(fid, parameters['zerofill']))
        spectrum = np.real(spectrum) / np.max(np.real(spectrum))

        # Frequency axis
        axis_hz = sweep2ticks(parameters['offset'], parameters['sweep'], parameters['zerofill'])

        # Plotting
        plt.plot(axis_hz, spectrum - (n + 1) / 3)
        plt.xlim([2303, 2322])
        kxlabel('Frequency, Hz')
        plt.gca().set_yticks([])
        kgrid()
        plt.draw()
        plt.pause(0.01)

    plt.show()

    spinach_capture(axis_hz=axis_hz, spectrum=spectrum)


if __name__ == '__main__':
    earth_field_dfp()
