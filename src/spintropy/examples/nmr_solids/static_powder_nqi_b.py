"""
Static powder 79Br NMR spectrum of potassium bromide. At least
3 quadrupolar tensors are necessary to reproduce the experimen-
tal shape, likely due to a distribution of electrostatic envi-
ronments in the powder.

Translated from static_powder_nqi_b.m

Calculation time: seconds.

MATLAB implementation author(s):

    sanjay.vinod-kumar@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import acquire, apodisation, basis, create, kfigure, plot_1d, powder, spinach_capture, state
import matplotlib.pyplot as plt


def static_powder_nqi_b():
    """Static 79Br powder pattern of potassium bromide, three quadrupolar sites."""

    # Magnet field
    sys = {'magnet': 9.3659}

    # Spin system
    sys['isotopes'] = ['79Br', '79Br', '79Br']

    # Chemical shift, ppm
    inter = {'zeeman': {'scalar': [60.0933, 60.0933, 60.0933]}}

    # Quadrupolar coupling
    inter['coupling'] = {'matrix': [[None, None, None], [None, None, None], [None, None, None]]}
    inter['coupling']['matrix'][0][0] = 1e3 * np.diag([13.7569, 1.6424, -(13.7569 + 1.6424)])
    inter['coupling']['matrix'][1][1] = 1e3 * np.diag([4.0779, 4.5179, -(4.0779 + 4.5179)])
    inter['coupling']['matrix'][2][2] = 1e3 * np.diag([1.5885, 0.9449, -(1.5885 + 0.9449)])

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 1, 'projections': [+1]}

    # Algorithmic options
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'grid': 'icos_2ang_163842pts',
        'spins': ['79Br'],
        'decouple': [],
        'axis_units': 'Hz',
        'invert_axis': 1,
        # Receiver offset and sweep width (Hz), points to acquire and zerofill to
        'offset': 6034.96,
        'sweep': 1e5,
        'npoints': 1024,
        'zerofill': 4096,
    }
    # DIV: 60828d89237ca100a6af89
    parameters['rho0'] = (
        40 * state(spin_system, ['L+'], [0])
        + 32 * state(spin_system, ['L+'], [1])
        + 28 * state(spin_system, ['L+'], [2])
    )
    parameters['coil'] = state(spin_system, 'L+', '79Br')

    # Simulation
    fid = powder(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spec = np.real(fftshift(fft(fid, parameters['zerofill'])))

    # Plotting
    kfigure()
    plot_1d(spin_system, spec, parameters)
    plt.ylim([-10, 1000])
    plt.show()

    spinach_capture(spec=spec)


if __name__ == '__main__':
    static_powder_nqi_b()
