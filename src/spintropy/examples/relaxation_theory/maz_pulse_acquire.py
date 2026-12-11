"""
Methylaziridine pulse-acquire, showing the effect of the scalar
relaxation of the second kind due to the fast quadrupolar rela-
xation of the 14N nuclei.

Translated from maz_pulse_acquire.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    tim.claridge@chem.ox.ac.uk
    barbara.odell@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import acquire, apodisation, basis, create, kfigure, liquid, plot_1d, spinach_capture, state


def maz_pulse_acquire():
    """Methylaziridine pulse-acquire with SRSK effects."""

    # Magnet induction
    sys = {'magnet': 11.75}

    # Isotopes
    sys['isotopes'] = ['1H', '1H', '1H', '14N', '1H', '1H', '1H', '1H']

    # Absolute shielding (vacuum DFT) of H3, H2, H4, N, HN and the three Me protons, in that order
    inter = {'zeeman': {'matrix': [None] * 8}}
    inter['zeeman']['matrix'][0] = np.array(
        [
            [32.7075, 6.1977, -3.6061],
            [3.3757, 29.2462, -0.8672],
            [-6.8603, -3.1603, 29.2097],
        ]
    )
    inter['zeeman']['matrix'][1] = np.array(
        [
            [27.5505, -0.4604, -3.9670],
            [2.4491, 30.8072, 3.5941],
            [0.0951, 5.9399, 33.5623],
        ]
    )
    inter['zeeman']['matrix'][2] = np.array(
        [
            [27.8325, -1.3662, -3.4664],
            [-0.3195, 23.8084, -0.9356],
            [1.9567, -0.5013, 39.0966],
        ]
    )
    inter['zeeman']['matrix'][3] = np.array(
        [
            [257.9722, 16.9286, -28.3305],
            [22.7951, 157.2701, 18.5357],
            [-13.8903, -20.6605, 275.1264],
        ]
    )
    inter['zeeman']['matrix'][4] = np.array(
        [
            [28.3494, 3.7981, -3.9745],
            [-1.0065, 31.8697, -4.2119],
            [-1.1997, -10.1395, 38.9642],
        ]
    )
    inter['zeeman']['matrix'][5] = np.array(
        [
            [33.2953, 4.3402, 0.8099],
            [3.3922, 29.9675, 1.2225],
            [-0.7891, 0.1926, 26.6461],
        ]
    )
    inter['zeeman']['matrix'][6] = np.array(
        [
            [33.2302, -4.7306, 1.2366],
            [-3.6419, 30.0443, -1.1180],
            [-0.3469, -0.7420, 26.5551],
        ]
    )
    inter['zeeman']['matrix'][7] = np.array(
        [
            [31.4875, 0.1078, -2.9339],
            [0.1534, 27.9566, 0.6704],
            [-3.2188, 0.7748, 35.7251],
        ]
    )

    # Assign isotropic components from the experiment
    expt_shift = [1.3, 1.7, 1.9, 0.0, 0.1, 1.2, 1.2, 1.2]
    for n in range(len(inter['zeeman']['matrix'])):
        M = inter['zeeman']['matrix'][n]
        M = M - np.eye(3) * np.trace(M) / 3
        inter['zeeman']['matrix'][n] = np.eye(3) * expt_shift[n] - M

    # Quadrupole couplings (vacuum DFT)
    n = 8
    inter['coupling'] = {'matrix': [[None] * n for _ in range(n)]}
    inter['coupling']['matrix'][3][3] = (
        np.array([[-1.2932, 0.6251, 1.8700], [0.6251, 1.7170, -2.3127], [1.8700, -2.3127, -0.4238]]) * 1e6
    )

    # Scalar couplings (vacuum DFT)
    inter['coupling']['scalar'] = [[None] * n for _ in range(n)]
    inter['coupling']['scalar'][0][1] = -11.6
    inter['coupling']['scalar'][0][2] = 5.5
    inter['coupling']['scalar'][0][4] = 7.5
    inter['coupling']['scalar'][1][2] = 1.5
    inter['coupling']['scalar'][1][4] = 12.7
    inter['coupling']['scalar'][2][5] = 4.5
    inter['coupling']['scalar'][2][6] = 4.5
    inter['coupling']['scalar'][2][7] = 4.5
    inter['coupling']['scalar'][3][0] = 4.4
    inter['coupling']['scalar'][3][2] = 5.2
    inter['coupling']['scalar'][3][4] = 44.8
    inter['coupling']['scalar'][4][5] = 1.0
    inter['coupling']['scalar'][4][6] = 1.0
    inter['coupling']['scalar'][4][7] = 1.0

    # Coordinates (Angstrom, vacuum DFT)
    inter['coordinates'] = [
        np.array([-1.812977, -1.098554, 0.444452]),
        np.array([-0.842255, -1.116468, -1.122812]),
        np.array([0.176983, -0.023347, 1.610045]),
        np.array([-0.907675, 0.811819, -0.038237]),
        np.array([-0.590140, 1.188036, -0.936471]),
        np.array([2.093648, 0.832363, 0.088912]),
        np.array([2.084298, -0.944150, 0.159225]),
        np.array([1.387021, -0.108214, -1.250363]),
    ]

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'connectivity': 'scalar_couplings', 'prox_level': 3}

    # Relaxation superoperator
    inter['relaxation'] = ['redfield', 'SRSK']
    inter['equilibrium'] = 'zero'
    inter['srsk_sources'] = 3
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [200e-12]

    # Algorithmic options
    sys['tols'] = {'inter_cutoff': 2.0, 'prox_cutoff': 4.0}
    sys['disable'] = ['krylov']

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 500
    parameters['sweep'] = 1400
    parameters['npoints'] = 4096
    parameters['zerofill'] = 16536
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
    maz_pulse_acquire()
