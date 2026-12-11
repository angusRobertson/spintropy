"""
Methylaziridine NOESY, including the effects of the scalar relaxation
of the first kind (caused by the modulation of J-coupling by the nit-
rogen centre inversion process) and second kind (caused by the rapid
quadrupolar relaxation of the 14N nucleus). The calculation illustra-
tes the effect described in:

              http://dx.doi.org/10.1002/ange.201410271

Translated from maz_noesy_2.m

Calculation time: minutes.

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

from spintropy import (
    add_citation,
    apodisation,
    basis,
    create,
    kfigure,
    liquid,
    noesy,
    plot_2d,
    scale_figure,
    spinach_capture,
    state,
)


@add_citation('Kuprov2015', 'Scalar relaxation effects in aziridines')
def maz_noesy_2():
    """Methylaziridine NOESY with SRFK and SRSK effects."""

    # Magnet induction
    sys = {'magnet': 11.75}

    # Isotopes
    sys['isotopes'] = ['1H', '1H', '1H', '14N', '1H', '1H', '1H', '1H']

    # Absolute shielding tensors (vacuum DFT) of H3, H2, H4, N, HN and the three Me protons, in that order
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
    inter['coupling']['scalar'][1][4] = 12.7
    inter['coupling']['scalar'][2][5] = 4.5
    inter['coupling']['scalar'][2][6] = 4.5
    inter['coupling']['scalar'][2][7] = 4.5
    inter['coupling']['scalar'][3][0] = 4.4
    inter['coupling']['scalar'][3][2] = 5.2
    inter['coupling']['scalar'][3][4] = 44.8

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

    # Algorithmic options
    sys['tols'] = {'inter_cutoff': 2.0, 'prox_cutoff': 4.0}
    sys['disable'] = ['krylov']

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'prox_level': 4, 'connectivity': 'scalar_couplings'}

    # Relaxation superoperator
    inter['relaxation'] = ['redfield', 'SRFK', 'SRSK']
    inter['equilibrium'] = 'zero'
    inter['srsk_sources'] = 3
    inter['tau_c'] = [25e-12]
    inter['rlx_keep'] = 'kite'
    inter['srfk_tau_c'] = [[1.0, 1e-3]]
    inter['srfk_mdepth'] = [[None] * n for _ in range(n)]
    inter['srfk_mdepth'][0][4] = 15.0
    inter['srfk_mdepth'][1][4] = 15.0
    inter['srfk_mdepth'][2][4] = 15.0

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 500
    parameters['sweep'] = [1400, 1400]
    parameters['tmix'] = 2.0
    parameters['npoints'] = [256, 256]
    parameters['zerofill'] = [1024, 1024]
    parameters['axis_units'] = 'ppm'
    parameters['rho0'] = state(spin_system, 'Lz', '1H')

    # Simulation
    fid = liquid(spin_system, noesy, parameters, 'nmr')

    # Apodisation
    fid['cos'] = apodisation(spin_system, fid['cos'], [['cos'], ['cos']])
    fid['sin'] = apodisation(spin_system, fid['sin'], [['cos'], ['cos']])

    # F2 Fourier transform
    f1_cos = np.real(fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0))
    f1_sin = np.real(fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0))

    # States signal
    f1_states = f1_cos - 1j * f1_sin

    # F1 Fourier transform
    spectrum = fftshift(fft(f1_states, parameters['zerofill'][0], axis=1), axes=1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, -np.real(spectrum), parameters, 40, [0.025, 0.50, 0.025, 0.50], 2, 256, 6, 'both')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    maz_noesy_2()
