"""
Diffusion attenuation during soft pulses in a simplified model sequence
of the Zangger-Sterk pure shift iDOSY with fitting using a modified
version of the Stejskal-Tanner equation, as described in:

    https://doi.org/10.1016/j.jmr.2019.02.010

Translated from idosyzs_test_1.m

Calculation time: seconds on NVidia Tesla A100, much longer on CPU

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il
    gareth.morris@manchester.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    idosyzs,
    kfigure,
    kgrid,
    num2str,
    parfor,
    spin,
    spinach_capture,
    state,
)
from spintropy.examples.nmr_spen.gradient_amp_intensity import gradient_amp_intensity


@add_citation('Concilio2019', 'Zangger-Sterk pure shift iDOSY')
def idosyzs_test_1():
    """iDOSY Zangger-Sterk diffusion attenuation test with S-T fitting."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 11.7426

    # Isotopes
    sys['isotopes'] = ['1H']

    # Chemical shift
    inter = {}
    inter['zeeman'] = {'scalar': [4.6]}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Algorithmic options ('gpu' may be added to the list)
    sys['disable'] = ['pt']
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sample geometry, length in m
    parameters = {}
    parameters['dims'] = 0.015
    parameters['npts'] = 4000
    parameters['deriv'] = ['period', 7]

    # Diffusion coefficient, m^2/s
    parameters['diff'] = 18e-10

    # Relaxation phantom
    parameters['rlx_ph'] = []
    parameters['rlx_op'] = []

    # White margins on the initial condition
    parameters['rho0_ph'] = [np.concatenate([np.zeros((1000, 1)), np.ones((2000, 1)), np.zeros((1000, 1))])]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Sequence parameters: working spins, transmitter offset, inversion pulse phase
    parameters['spins'] = ['1H']
    parameters['offset'] = 2500
    parameters['rf_phi'] = np.pi

    # Soft pulse shape, its number of points and its duration
    parameters['filename'] = 'gaussian_1000.pk'
    parameters['pulse_npoints'] = 100
    parameters['rf_dur'] = 0.045

    # Gradient duration, diffusion delay duration and the ZS gradient amplitude
    parameters['delta_sml'] = 0.002
    parameters['delta_big'] = 0.1
    parameters['sel_g_amp'] = 0.0053

    # Gradient amplitude list, T/m
    grad_amps = np.linspace(0.01, 0.40, 20)

    # Compute a series of spectra with different gradient amplitudes
    inten = np.zeros(len(grad_amps))
    # KEEP: 824715d1734a6df365d1ba
    inten[:] = parfor(
        gradient_amp_intensity,
        range(len(grad_amps)),
        (parameters, grad_amps, spin_system, idosyzs),
    )

    # Normalise intensities
    inten = np.real(inten / inten[0])

    # Stejskal-Tanner fitting function
    gamma = spin(parameters['spins'][0])[1]
    expfactor = (gamma * parameters['delta_sml']) ** 2 * (parameters['delta_big'] - parameters['delta_sml'] / 3) * 1e-10

    def st_model(x, g):
        """Stejskal-Tanner model: x = [amplitude, D, gradient_shift]."""
        return x[0] * np.exp(-x[1] * expfactor * (g - x[2]) ** 2)

    # Run Stejskal-Tanner fitting (least squares)
    def residuals(x):
        return st_model(x, grad_amps) - inten

    result = least_squares(residuals, [1.0, 18.0, 0.01], verbose=2)
    x = result.x

    # Plot simulation data
    kfigure()
    plt.plot(grad_amps, inten, 'ro', label='simulation')

    # Plot fitting data
    g_axis = np.linspace(grad_amps.min(), grad_amps.max(), 100)
    plt.plot(g_axis, st_model(x, g_axis), 'b-', label='fitting')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    plt.xlabel('gradient amplitude, T/m')
    plt.legend()

    # Report the parameters
    print('Fitted D:       ' + num2str(x[1] * 1e-10))
    print('Gradient shift: ' + num2str(x[2]))

    plt.show()

    spinach_capture(grad_amps=grad_amps, inten=inten, g_axis=g_axis, x=x)


if __name__ == '__main__':
    idosyzs_test_1()
