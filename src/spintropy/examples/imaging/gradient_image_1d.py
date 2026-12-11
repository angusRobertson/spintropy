"""
1D imaging experiment with a hard pulse in
the presence of diffusion and flow.

Translated from gradient_image_1d.m

Calculation time: seconds.

MATLAB implementation author(s):

    Ahmed Allami
    Ilya Kuprov

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift, ifftshift
import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    basic_1d_hard,
    basis,
    create,
    imaging,
    kfigure,
    plot_1d,
    relaxation,
    spinach_capture,
    state,
)


def gradient_image_1d():
    """1D imaging experiment with a hard pulse, diffusion and flow."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['1H']

    # Magnetic induction
    sys['magnet'] = 5.9

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [1.0]}

    # Relaxation model
    inter['relaxation'] = ['t1_t2']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['r1_rates'] = [0.5]
    inter['r2_rates'] = [2.0]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 500000
    parameters['npoints'] = 128
    parameters['zerofill'] = 128
    parameters['axis_units'] = 'kHz'
    parameters['invert_axis'] = 1
    parameters['ro_grad_amp'] = 30e-3

    # Sample geometry
    parameters['dims'] = 0.30
    parameters['npts'] = 100
    parameters['deriv'] = ['period', 3]

    # Relaxation phantom
    parameters['rlx_ph'] = [np.zeros((parameters['npts'], 1))]
    parameters['rlx_op'] = [relaxation(spin_system)]

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Diffusion and flow
    parameters['u'] = 1e-2 * np.ones((parameters['npts'], 1))
    parameters['diff'] = 5e-6

    # Run the simulation
    fid = imaging(spin_system, basic_1d_hard, parameters)

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqsin']])

    # Run the Fourier transform
    mri = np.real(fftshift(fft(ifftshift(fid))))

    # Plotting
    kfigure()
    plot_1d(spin_system, mri, parameters)
    plt.show()

    spinach_capture(mri=mri)


if __name__ == '__main__':
    gradient_image_1d()
