"""
2D EXSY of transmembrane exchange of 2,2,3,3-tetrafluoroglucose. See
the fitting example set for the script that yielded the parameters
used below.

Translated from glucose_exsy_a.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    dmitry.shishmarev@sydney.edu.au
    philip.kuchel@sydney.edu.au

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

from spintropy.demodata import demodata_path
from spintropy.matlab.histcounts import histcounts
from spintropy import (
    apodisation,
    basis,
    create,
    equilibrate,
    keep_rank,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    liquid,
    noesy,
    plot_2d,
    scale_figure,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def glucose_exsy_a():
    """2D EXSY of transmembrane exchange of tetrafluoroglucose."""

    # Magnet field
    sys = {'magnet': 9.4}

    # Isotopes (4 subsystems of 4 fluorines each)
    sys['isotopes'] = [
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
        '19F',
    ]

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {
        'scalar': [
            -120.5380,
            -133.9429,
            -129.3169,
            -129.5320,  # Alpha, inside
            -120.8361,
            -134.2763,
            -129.5988,
            -129.7528,  # Alpha, outside
            -136.4639,
            -139.5340,
            -131.8536,
            -132.1196,  # Beta,  inside
            -136.7790,
            -139.6982,
            -132.2901,
            -132.1922,  # Beta,  outside
        ]
    }

    # J-couplings
    inter['coupling'] = {'scalar': [[None] * 16 for _ in range(16)]}

    # Alpha, inside
    inter['coupling']['scalar'][0][1] = 271.2924
    inter['coupling']['scalar'][2][3] = 271.2924
    inter['coupling']['scalar'][0][2] = 0.5401
    inter['coupling']['scalar'][0][3] = -25.9884
    inter['coupling']['scalar'][1][2] = 9.9625
    inter['coupling']['scalar'][1][3] = -40.7675

    # Alpha, outside
    inter['coupling']['scalar'][4][5] = 271.2924
    inter['coupling']['scalar'][6][7] = 271.2924
    inter['coupling']['scalar'][4][6] = 0.5401
    inter['coupling']['scalar'][4][7] = -25.9884
    inter['coupling']['scalar'][5][6] = 9.9625
    inter['coupling']['scalar'][5][7] = -40.7675

    # Beta, inside
    inter['coupling']['scalar'][8][9] = 263.2659
    inter['coupling']['scalar'][10][11] = 263.2659
    inter['coupling']['scalar'][8][10] = 1.5172
    inter['coupling']['scalar'][8][11] = -28.4799
    inter['coupling']['scalar'][9][10] = 3.6493
    inter['coupling']['scalar'][9][11] = -22.9903

    # Beta, outside
    inter['coupling']['scalar'][12][13] = 263.2659
    inter['coupling']['scalar'][14][15] = 263.2659
    inter['coupling']['scalar'][12][14] = 1.5172
    inter['coupling']['scalar'][12][15] = -28.4799
    inter['coupling']['scalar'][13][14] = 3.6493
    inter['coupling']['scalar'][13][15] = -22.9903

    # Cartesian coordinates
    inter['coordinates'] = [
        [-0.0551, -1.2087, -1.6523],  # Alpha, inside
        [-0.8604, -2.3200, -0.0624],
        [-2.4464, -0.1125, -0.9776],
        [-1.9914, -0.0836, 1.0743],
        [-0.0551, -1.2087, -1.6523],  # Alpha, outside
        [-0.8604, -2.3200, -0.0624],
        [-2.4464, -0.1125, -0.9776],
        [-1.9914, -0.0836, 1.0743],
        [0.3831, -0.4876, 1.8363],  # Beta,  inside
        [1.3928, -1.9042, 0.6634],
        [2.3946, 0.8398, 0.6811],
        [2.1450, -0.1131, -1.1770],
        [0.3831, -0.4876, 1.8363],  # Beta,  outside
        [1.3928, -1.9042, 0.6634],
        [2.3946, 0.8398, 0.6811],
        [2.1450, -0.1131, -1.1770],
    ]

    # Chemical subsystems
    inter['chem'] = {
        'parts': [
            list(range(0, 4)),  # Alpha, inside
            list(range(4, 8)),  # Alpha, outside
            list(range(8, 12)),  # Beta,  inside
            list(range(12, 16)),  # Beta,  outside
        ]
    }

    # Reaction rate matrix
    inter['chem']['rates'] = np.array(
        [[-1.0045, 1.7738, 0, 0], [1.0045, -1.7738, 0, 0], [0, 0, -0.9304, 1.4586], [0, 0, 0.9304, -1.4586]],
        dtype=float,
    )

    # Equilibrate translocation with alpha-beta imbalance as the start
    inter['chem']['concs'] = equilibrate(inter['chem']['rates'], [3.2258, 0, 3.1902, 0]).ravel().tolist()

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [
        4.137e-9,  # Alpha, inside
        0.951e-9,  # Alpha, outside
        4.137e-9,  # Beta,  inside
        0.951e-9,  # Beta,  outside
    ]

    # Do not draw colorbars
    sys['disable'] = ['colorbar']

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['tmix'] = 0.5
    parameters['offset'] = -49000
    parameters['sweep'] = [8000, 8000]
    parameters['npoints'] = [256, 256]
    parameters['zerofill'] = [1024, 512]
    parameters['spins'] = ['19F']
    parameters['axis_units'] = 'ppm'
    parameters['rho0'] = state(spin_system, 'Lz', '19F', 'chem')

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

    # Real part and sign flip
    spectrum = -np.real(spectrum)

    # Process the experimental spectrum
    from scipy.io import loadmat

    data = loadmat(demodata_path('expt', 'glucose_expt_a.mat'))
    expt_spec = np.rot90(data['Expression1'], 2) / 5
    expt_spec = keep_rank(expt_spec, 50)

    # Plotting - theory vs experiment
    kfigure()
    scale_figure(np.array([2.1, 1.2]))
    plt.subplot(1, 2, 1)
    plot_2d(spin_system, spectrum, parameters, 20, [0.01, 0.2, 0.01, 0.2], 2, 256, 6, 'positive')
    ktitle('simulated spectrum')
    plt.subplot(1, 2, 2)
    plot_2d(spin_system, expt_spec, parameters, 20, [0.01, 0.2, 0.01, 0.2], 2, 256, 6, 'positive')
    ktitle('experimental spectrum')

    # Plotting - deviation histogram
    deviation = spectrum.flatten(order='F') - expt_spec.flatten(order='F')
    _, edges = histcounts(deviation)
    kfigure()
    plt.hist(deviation, bins=edges)
    kxlabel('deviation')
    kylabel('point count')
    ktitle('difference histogram')
    kgrid()
    plt.xlim([-300, 300])

    plt.show()

    spinach_capture(spectrum=spectrum, expt_spec=expt_spec)


if __name__ == '__main__':
    glucose_exsy_a()
