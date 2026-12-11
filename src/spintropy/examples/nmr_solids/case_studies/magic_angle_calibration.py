"""
Magic angle is usually calibrated using KBr powder. When
the angle is not correctly set, the spinning sideband pat-
tern is blurred. This simulation demonstrates the effect.

Translated from magic_angle_calibration.m

Calculation time: seconds

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import (
    acquire,
    apodisation,
    basis,
    create,
    eeqq2nqi,
    euler2dcm,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    num2str,
    plot_1d,
    scale_figure,
    singlerot,
    spinach_capture,
    state,
)


def magic_angle_calibration():
    """Magic angle calibration using KBr spinning sidebands."""

    # Magnet field
    sys = {'magnet': 9.4}

    # Isotopes
    sys['isotopes'] = ['79Br']

    # Quadrupolar coupling tensor
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(-92.4e3, -0.79, 3 / 2, np.array([0, 0, 0]))

    # Chemical shift
    inter['zeeman'] = {'scalar': [60.0933]}

    # Formalism and basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment setup
    parameters = {
        'spins': ['79Br'],
        'rate': 4000,
        'max_rank': 25,
        'grid': 'rep_2ang_1600pts_sph',
        'sweep': 1e5,
        'npoints': 2048,
        'zerofill': 4096,
        'offset': 6000,
        'axis_units': 'Hz',
        'invert_axis': 1,
        'rho0': state(spin_system, 'L+', '79Br'),
        'coil': state(spin_system, 'L+', '79Br'),
    }

    # Convert magic angle errors to radians
    ma_errors = np.deg2rad(np.array([-1.00, -0.25, 0.00, 0.25, 1.00]))

    # Get a figure going and compute the time axis
    fig = kfigure()
    axes = fig.subplots(len(ma_errors), 2)
    scale_figure(np.array([2.5, 2.5]))
    time_axis = np.arange(parameters['npoints']) / parameters['sweep']

    # Loop over angle errors
    for n in range(len(ma_errors)):
        # Tilt the spinning axis away from the magic angle
        ma_axis = np.array([np.sqrt(2 / 3), 0, np.sqrt(1 / 3)])
        parameters['axis'] = ma_axis @ euler2dcm(0, ma_errors[n], 0).T

        # Run the MAS simulation
        fid = singlerot(spin_system, acquire, parameters, 'nmr')

        # Apodisation
        fid = apodisation(spin_system, fid, [['exp', 6]])

        # Fourier transform
        spectrum = fftshift(fft(fid, parameters['zerofill']))

        # Plot the time domain signal
        axes[n, 0].plot(time_axis, np.real(fid))
        axes[n, 0].set_xlim([time_axis[0], time_axis[-1]])
        klegend(['error: ' + num2str(np.rad2deg(ma_errors[n])) + ' deg'], ax=axes[n, 0])
        kxlabel('time, seconds', ax=axes[n, 0])
        kgrid(axes[n, 0])

        # Plot the spectrum
        plt.sca(axes[n, 1])
        plot_1d(spin_system, np.real(spectrum), parameters)
        klegend(['error: ' + num2str(np.rad2deg(ma_errors[n])) + ' deg'], ax=axes[n, 1])
        kgrid(axes[n, 1])
        axes[n, 1].set_xmargin(0.0)
        kxlabel('frequency, Hz', ax=axes[n, 1])

    plt.show()

    spinach_capture(time_axis=time_axis, fid=fid, spectrum=spectrum)


if __name__ == '__main__':
    magic_angle_calibration()
