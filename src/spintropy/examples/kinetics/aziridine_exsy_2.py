"""
NOESY/EXSY experiment on phenylaziridine, including scalar relaxation
of the second kind induced by the 14N nucleus, in a situation where
the chemical exchange is intermediate, lines are broadened and scalar
relaxation of the first kind must be accounted for. Set to reproduce
Figures 1a and 4a from

              http://dx.doi.org/10.1002/ange.201410271

All parameters, except for the isotropic chemical shifts, exchange
rates and correlation times come from a DFT calculation.

Translated from aziridine_exsy_2.m

Calculation time: minutes on a Tesla V100 GPU, much longer on CPU

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    barbara.odell@chem.ox.ac.uk
    tim.claridge@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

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
    shift_iso,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


@add_citation('Kuprov2015', 'Scalar relaxation effects in aziridines')
def aziridine_exsy_2():
    """NOESY/EXSY on phenylaziridine with intermediate exchange, SRFK and SRSK."""

    # Magnet induction
    sys = {'magnet': 11.75}

    # Isotopes (two copies of the 10-spin system for exchange)
    sys['isotopes'] = [
        '1H',
        '1H',
        '1H',
        '14N',
        '1H',
        '1H',
        '1H',
        '1H',
        '1H',
        '1H',
        '1H',
        '1H',
        '1H',
        '14N',
        '1H',
        '1H',
        '1H',
        '1H',
        '1H',
        '1H',
    ]

    # Coordinates (Angstrom)
    inter = {}
    inter['coordinates'] = [
        [-3.41285300, 0.73156000, 1.07036600],
        [-2.18218300, -0.53340100, 1.62534100],
        [-1.83251000, 1.55844200, -0.65127900],
        [-2.51263500, -0.53063900, -0.50722600],
        [-3.28847400, -0.19858900, -1.08239500],
        [0.45545168, 2.23095146, -0.76407436],
        [-0.46596257, -1.76861142, 0.49251865],
        [2.88380973, 1.74814805, -0.56768603],
        [1.97436454, -2.26233655, 0.71081156],
        [3.65174100, -0.50071826, 0.17866774],
        [-3.41285300, 0.73156000, 1.07036600],
        [-2.18218300, -0.53340100, 1.62534100],
        [-1.83251000, 1.55844200, -0.65127900],
        [-2.51263500, -0.53063900, -0.50722600],
        [-3.28847400, -0.19858900, -1.08239500],
        [0.45545168, 2.23095146, -0.76407436],
        [-0.46596257, -1.76861142, 0.49251865],
        [2.88380973, 1.74814805, -0.56768603],
        [1.97436454, -2.26233655, 0.71081156],
        [3.65174100, -0.50071826, 0.17866774],
    ]

    # 14N quadrupolar coupling matrices
    Q_14N = 1e6 * np.array(
        [[-2.108e000, 1.299e000, -1.434e000], [1.299e000, 1.326e000, 2.141e000], [-1.434e000, 2.141e000, 7.820e-001]]
    )
    inter['coupling'] = {'matrix': [[None] * 20 for _ in range(20)]}
    inter['coupling']['matrix'][3][3] = Q_14N
    inter['coupling']['matrix'][13][13] = Q_14N.copy()

    # Scalar couplings
    inter['coupling']['scalar'] = [[None] * 20 for _ in range(20)]
    inter['coupling']['scalar'][1][0] = -1.122e001
    inter['coupling']['scalar'][2][0] = 5.824e000
    inter['coupling']['scalar'][2][1] = 1.867e000
    inter['coupling']['scalar'][3][0] = 4.404e000
    inter['coupling']['scalar'][3][1] = -5.709e-001
    inter['coupling']['scalar'][3][2] = 5.049e000
    inter['coupling']['scalar'][4][0] = 7.729e000
    inter['coupling']['scalar'][4][1] = 1.308e001
    inter['coupling']['scalar'][4][2] = 8.069e000
    inter['coupling']['scalar'][5][2] = -1.481e000
    inter['coupling']['scalar'][6][2] = -1.548e000
    inter['coupling']['scalar'][9][2] = -1.753e000
    inter['coupling']['scalar'][4][3] = 4.456e001
    inter['coupling']['scalar'][7][5] = 1.020e001
    inter['coupling']['scalar'][7][6] = 1.228e000
    inter['coupling']['scalar'][8][5] = 1.249e000
    inter['coupling']['scalar'][8][6] = 1.011e001
    inter['coupling']['scalar'][9][7] = 9.900e000
    inter['coupling']['scalar'][9][8] = 9.964e000
    inter['coupling']['scalar'][11][10] = -1.122e001
    inter['coupling']['scalar'][12][10] = 5.824e000
    inter['coupling']['scalar'][12][11] = 1.867e000
    inter['coupling']['scalar'][13][10] = 4.404e000
    inter['coupling']['scalar'][13][11] = -5.709e-001
    inter['coupling']['scalar'][13][12] = 5.049e000
    inter['coupling']['scalar'][14][10] = 7.729e000
    inter['coupling']['scalar'][14][11] = 1.308e001
    inter['coupling']['scalar'][14][12] = 8.069e000
    inter['coupling']['scalar'][15][12] = -1.481e000
    inter['coupling']['scalar'][16][12] = -1.548e000
    inter['coupling']['scalar'][19][12] = -1.753e000
    inter['coupling']['scalar'][14][13] = 4.456e001
    inter['coupling']['scalar'][17][15] = 1.020e001
    inter['coupling']['scalar'][17][16] = 1.228e000
    inter['coupling']['scalar'][18][15] = 1.249e000
    inter['coupling']['scalar'][18][16] = 1.011e001
    inter['coupling']['scalar'][19][17] = 9.900e000
    inter['coupling']['scalar'][19][18] = 9.964e000

    # Chemical shift tensors
    inter['zeeman'] = {'matrix': [None] * 20}
    inter['zeeman']['matrix'][0] = -np.array(
        [[3.486e001, 4.615e000, 4.067e000], [4.615e000, 2.935e001, 1.088e000], [4.067e000, 1.088e000, 2.604e001]]
    )
    inter['zeeman']['matrix'][1] = -np.array(
        [[2.949e001, -1.201e000, 2.228e000], [-1.201e000, 3.119e001, -4.875e000], [2.228e000, -4.875e000, 2.956e001]]
    )
    inter['zeeman']['matrix'][2] = -np.array(
        [[2.793e001, -1.604e000, 5.846e000], [0.124e000, 2.394e001, -0.814e000], [2.463e000, -1.065e000, 3.525e001]]
    )
    inter['zeeman']['matrix'][3] = -np.array(
        [[2.703e002, 2.576e001, 2.657e001], [2.576e001, 1.598e002, -9.804e000], [2.657e001, -9.804e000, 2.627e002]]
    )
    inter['zeeman']['matrix'][4] = -np.array(
        [[3.127e001, 3.101e000, 4.521e000], [3.101e000, 2.988e001, 5.836e000], [4.521e000, 5.836e000, 3.643e001]]
    )
    inter['zeeman']['matrix'][5] = -np.array(
        [[2.763e001, 3.900e000, 2.213e-001], [3.900e000, 2.405e001, 4.991e-001], [2.213e-001, 4.991e-001, 2.065e001]]
    )
    inter['zeeman']['matrix'][6] = -np.array(
        [
            [2.772e001, -3.706e000, 2.839e-001],
            [-3.706e000, 2.450e001, -5.738e-001],
            [2.839e-001, -5.738e-001, 2.076e001],
        ]
    )
    inter['zeeman']['matrix'][7] = -np.array(
        [
            [2.703e001, -1.538e000, 9.105e-001],
            [-1.538e000, 2.444e001, -1.979e-001],
            [9.105e-001, -1.979e-001, 2.145e001],
        ]
    )
    inter['zeeman']['matrix'][8] = -np.array(
        [[2.719e001, 1.483e000, 8.995e-001], [1.483e000, 2.445e001, 1.705e-001], [8.995e-001, 1.705e-001, 2.145e001]]
    )
    inter['zeeman']['matrix'][9] = -np.array(
        [
            [2.391e001, 9.055e-002, 4.221e-001],
            [9.055e-002, 2.764e001, -5.050e-003],
            [4.221e-001, -5.050e-003, 2.159e001],
        ]
    )
    inter['zeeman']['matrix'][10] = -np.array(
        [[3.486e001, 4.615e000, 4.067e000], [4.615e000, 2.935e001, 1.088e000], [4.067e000, 1.088e000, 2.604e001]]
    )
    inter['zeeman']['matrix'][11] = -np.array(
        [[2.949e001, -1.201e000, 2.228e000], [-1.201e000, 3.119e001, -4.875e000], [2.228e000, -4.875e000, 2.956e001]]
    )
    inter['zeeman']['matrix'][12] = -np.array(
        [[2.793e001, -1.604e000, 5.846e000], [0.124e000, 2.394e001, -0.814e000], [2.463e000, -1.065e000, 3.525e001]]
    )
    inter['zeeman']['matrix'][13] = -np.array(
        [[2.703e002, 2.576e001, 2.657e001], [2.576e001, 1.598e002, -9.804e000], [2.657e001, -9.804e000, 2.627e002]]
    )
    inter['zeeman']['matrix'][14] = -np.array(
        [[3.127e001, 3.101e000, 4.521e000], [3.101e000, 2.988e001, 5.836e000], [4.521e000, 5.836e000, 3.643e001]]
    )
    inter['zeeman']['matrix'][15] = -np.array(
        [[2.763e001, 3.900e000, 2.213e-001], [3.900e000, 2.405e001, 4.991e-001], [2.213e-001, 4.991e-001, 2.065e001]]
    )
    inter['zeeman']['matrix'][16] = -np.array(
        [
            [2.772e001, -3.706e000, 2.839e-001],
            [-3.706e000, 2.450e001, -5.738e-001],
            [2.839e-001, -5.738e-001, 2.076e001],
        ]
    )
    inter['zeeman']['matrix'][17] = -np.array(
        [
            [2.703e001, -1.538e000, 9.105e-001],
            [-1.538e000, 2.444e001, -1.979e-001],
            [9.105e-001, -1.979e-001, 2.145e001],
        ]
    )
    inter['zeeman']['matrix'][18] = -np.array(
        [[2.719e001, 1.483e000, 8.995e-001], [1.483e000, 2.445e001, 1.705e-001], [8.995e-001, 1.705e-001, 2.145e001]]
    )
    inter['zeeman']['matrix'][19] = -np.array(
        [
            [2.391e001, 9.055e-002, 4.221e-001],
            [9.055e-002, 2.764e001, -5.050e-003],
            [4.221e-001, -5.050e-003, 2.159e001],
        ]
    )

    # Experimental chemical shifts (override isotropic parts)
    inter['zeeman']['matrix'] = shift_iso(
        inter['zeeman']['matrix'],
        list(range(20)),
        [
            2.237,
            1.576,
            2.970,
            0.0,
            1.134,
            7.250,
            7.250,
            7.250,
            7.320,
            7.320,
            2.060,
            2.111,
            2.843,
            0.0,
            0.536,
            7.250,
            7.250,
            7.250,
            7.320,
            7.320,
        ],
    )

    # Chemical kinetics (intermediate exchange regime)
    kplus = 1.2e3
    kminus = 1.2e3
    inter['chem'] = {
        'parts': [list(range(0, 10)), list(range(10, 20))],
        'rates': [[-kplus, kminus], [kplus, -kminus]],
        'concs': [kminus, kplus],
    }

    # Relaxation theory (Redfield + SRFK + SRSK)
    inter['relaxation'] = ['redfield', 'SRFK', 'SRSK']
    inter['equilibrium'] = 'zero'
    inter['srsk_sources'] = [3, 13]
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [50e-12, 50e-12]

    # Scalar relaxation of the first kind parameters
    inter['srfk_tau_c'] = [[1.0, 1.0 / kplus]]
    inter['srfk_mdepth'] = [[None] * 20 for _ in range(20)]
    inter['srfk_mdepth'][4][0] = 15
    inter['srfk_mdepth'][4][1] = 15
    inter['srfk_mdepth'][4][2] = 15
    inter['srfk_mdepth'][1][2] = 3
    inter['srfk_mdepth'][0][2] = 2.5
    inter['srfk_mdepth'][14][10] = 15
    inter['srfk_mdepth'][14][11] = 15
    inter['srfk_mdepth'][14][12] = 15
    inter['srfk_mdepth'][11][12] = 3
    inter['srfk_mdepth'][10][12] = 2.5

    # Basis set
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'IK-1',
        'connectivity': 'scalar_couplings',
        'inter_level': 4,
        'prox_level': 3,
    }

    # Disable Krylov algorithm
    sys['disable'] = ['krylov']
    sys['enable'] = ['zte', 'greedy']

    # Proximity cut-off
    sys['tols'] = {'prox_cutoff': 10.0}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['offset'] = 2000
    parameters['sweep'] = [4000, 4000]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'ppm'
    parameters['tmix'] = 0.800

    # Concentration-aware initial state
    parameters['rho0'] = state(spin_system, 'Lz', '1H', 'chem')

    # Simulation
    fid = liquid(spin_system, noesy, parameters, 'nmr')

    # Apodisation
    fid['cos'] = apodisation(spin_system, fid['cos'], [['sqcos'], ['sqcos']])
    fid['sin'] = apodisation(spin_system, fid['sin'], [['sqcos'], ['sqcos']])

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
    plot_2d(spin_system, -np.real(spectrum), parameters, 20, [0.0005, 0.01, 0.025, 0.25], 2, 256, 6, 'both')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    aziridine_exsy_2()
