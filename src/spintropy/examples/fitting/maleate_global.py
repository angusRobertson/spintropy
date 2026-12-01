"""
Simultaneous fitting of 1H and 13C NMR spectra of a slightly
asymmetric maleate diester.

Translated from maleate_global.m

Calculation time: hours

MATLAB implementation author(s):

    g.pileio@soton.ac.uk
    g.stevanato@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift
from scipy.optimize import fmin
from scipy.interpolate import PchipInterpolator
from scipy.io import loadmat
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    acquire,
    apodisation,
    basis,
    create,
    kfigure,
    kgrid,
    kxlabel,
    liquid,
    spin,
    spinach_capture,
    state,
    sweep2ticks,
)


def maleate_global():
    """Simultaneous fitting of 1H and 13C NMR spectra of maleate."""

    # Load experimental data
    data_1h = loadmat(demodata_path('mat', 'maleate_1h.mat'))
    data_13c = loadmat(demodata_path('mat', 'maleate_13c.mat'))
    axis_expt_h = data_1h['axis_hz'].flatten()
    spec_expt_h = data_1h['data_expt'].flatten()
    axis_expt_c = data_13c['axis_hz'].flatten()
    spec_expt_c = data_13c['data_expt'].flatten()

    # Normalise the data
    spec_expt_h = spec_expt_h / np.max(spec_expt_h)
    spec_expt_c = spec_expt_c / np.max(spec_expt_c)

    # Set the guess
    guess = np.array(
        [-0.0560, 0.0358, 0.0005, -0.0013, 71.6099, -1.1646, 166.5465, 11.9548, 0.0385, 0.0344, 10.1085, 6.2780]
    )

    # Get a figure going
    # DIV: c538b92b505c7c97ed4b7c
    kfigure()
    ax1 = plt.subplot(2, 1, 1)
    ax2 = plt.subplot(2, 1, 2)

    def errfun(params):
        """Least squares error function."""

        # Silence Spinach
        sys = {}
        sys['output'] = 'hush'
        sys['disable'] = ['hygiene']

        # Absorb parameters
        c_shift_1 = params[0]
        c_shift_2 = params[1]
        h_shift_1 = params[2]
        h_shift_2 = params[3]
        j_cc = params[4]
        j_ch_far = params[5]
        j_ch_near = params[6]
        j_hh = params[7]
        a_h = params[8]
        a_c = params[9]
        lw_h = params[10]
        lw_c = params[11]

        # Spin system
        sys['isotopes'] = ['1H', '13C', '13C', '1H']

        # Magnet field
        sys['magnet'] = 2 * np.pi * 500.101412e6 / spin('1H')[1]

        # Chemical shifts
        inter = {}
        inter['zeeman'] = {'scalar': [h_shift_1, c_shift_1, c_shift_2, h_shift_2]}

        # Scalar couplings
        inter['coupling'] = {
            'scalar': [
                [0.0, j_ch_near, j_ch_far, j_hh],
                [0.0, 0.0, j_cc, j_ch_far],
                [0.0, 0.0, 0.0, j_ch_near],
                [0.0, 0.0, 0.0, 0.0],
            ]
        }

        # Basis set
        bas = {}
        bas['formalism'] = 'zeeman-hilb'
        bas['approximation'] = 'none'

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Sequence parameters - 1H
        parameters_h = {}
        parameters_h['spins'] = ['1H']
        parameters_h['rho0'] = state(spin_system, 'L+', '1H')
        parameters_h['coil'] = state(spin_system, 'L+', '1H')
        parameters_h['decouple'] = []
        parameters_h['offset'] = 0
        parameters_h['sweep'] = 600
        parameters_h['npoints'] = 1024
        parameters_h['zerofill'] = 4096
        parameters_h['axis_units'] = 'Hz'

        # Sequence parameters - 13C
        parameters_c = {}
        parameters_c['spins'] = ['13C']
        parameters_c['rho0'] = state(spin_system, 'L+', '13C')
        parameters_c['coil'] = state(spin_system, 'L+', '13C')
        parameters_c['decouple'] = []
        parameters_c['offset'] = 0
        parameters_c['sweep'] = 600
        parameters_c['npoints'] = 1024
        parameters_c['zerofill'] = 4096
        parameters_c['axis_units'] = 'Hz'

        # Simulation
        fid_h = liquid(spin_system, acquire, parameters_h, 'nmr')
        fid_c = liquid(spin_system, acquire, parameters_c, 'nmr')

        # Apodisation and scaling
        fid_h = apodisation(spin_system, fid_h, [['exp', lw_h]]) / 10
        fid_c = apodisation(spin_system, fid_c, [['exp', lw_c]]) / 10

        # Fourier transform
        spec_theo_h = a_h * np.real(fftshift(fft(fid_h, parameters_h['zerofill'])))
        spec_theo_c = a_c * np.real(fftshift(fft(fid_c, parameters_c['zerofill'])))

        # Axis unification and interpolation
        axis_theo_h = sweep2ticks(parameters_h['offset'], parameters_h['sweep'], parameters_h['zerofill'])
        axis_theo_c = sweep2ticks(parameters_c['offset'], parameters_c['sweep'], parameters_c['zerofill'])
        sort_h = np.argsort(axis_theo_h)
        spec_theo_h = PchipInterpolator(axis_theo_h[sort_h], spec_theo_h[sort_h])(axis_expt_h)
        sort_c = np.argsort(axis_theo_c)
        spec_theo_c = PchipInterpolator(axis_theo_c[sort_c], spec_theo_c[sort_c])(axis_expt_c)

        # Plotting
        ax1.cla()
        ax1.plot(axis_expt_h, spec_expt_h, 'r.', markersize=1)
        ax1.plot(axis_expt_h, spec_theo_h, 'b-')
        ax1.set_xmargin(0.0)
        kxlabel('Chemical shift, Hz', ax=ax1)
        kgrid(ax1)

        ax2.cla()
        ax2.plot(axis_expt_c, spec_expt_c, 'r.', markersize=1)
        ax2.plot(axis_expt_c, spec_theo_c, 'b-')
        ax2.set_xmargin(0.0)
        kxlabel('Chemical shift, Hz', ax=ax2)
        kgrid(ax2)

        plt.draw()
        plt.pause(0.01)

        # Error functional
        err = np.linalg.norm(spec_expt_h - spec_theo_h) ** 2 + np.linalg.norm(spec_expt_c - spec_theo_c) ** 2

        return err

    # Run the optimisation
    answer = fmin(errfun, guess, maxiter=5000, maxfun=np.inf)

    # Display the result
    print(answer)

    # Record the outputs for parity comparison
    spinach_capture(
        axis_expt_h=axis_expt_h,
        spec_expt_h=spec_expt_h,
        axis_expt_c=axis_expt_c,
        spec_expt_c=spec_expt_c,
        answer=answer,
    )


if __name__ == '__main__':
    maleate_global()
