"""
2D EXSY of transmembrane exchange of 3,3-difluoroglucose. See
the fitting example set for the script that yielded the para-
meters used below.

Translated from glucose_exsy_b.m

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
    atranspose,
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


def glucose_exsy_b():
    """2D EXSY of transmembrane exchange of difluoroglucose."""

    # Magnet field
    sys = {'magnet': 9.3933}

    # Isotopes (4 subsystems of 2 fluorines each)
    sys['isotopes'] = ['19F', '19F', '19F', '19F', '19F', '19F', '19F', '19F']

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {
        'scalar': [
            -113.6784,
            -129.6771,  # Alpha, inside
            -113.8796,
            -129.8002,  # Alpha, outside
            -116.2744,
            -134.2341,  # Beta,  inside
            -116.4564,
            -134.3244,  # Beta,  outside
        ]
    }

    # J-couplings: alpha inside, alpha outside, beta inside, beta outside
    inter['coupling'] = {'scalar': [[None] * 8 for _ in range(8)]}
    inter['coupling']['scalar'][0][1] = 238.0633
    inter['coupling']['scalar'][2][3] = 238.0633
    inter['coupling']['scalar'][4][5] = 239.2315
    inter['coupling']['scalar'][6][7] = 239.2315

    # Cartesian coordinates
    inter['coordinates'] = [
        [-0.0551, -1.2087, -1.6523],  # Alpha, inside
        [-0.8604, -2.3200, -0.0624],
        [-0.0551, -1.2087, -1.6523],  # Alpha, outside
        [-0.8604, -2.3200, -0.0624],
        [0.3831, -0.4876, 1.8363],  # Beta,  inside
        [1.3928, -1.9042, 0.6634],
        [0.3831, -0.4876, 1.8363],  # Beta,  outside
        [1.3928, -1.9042, 0.6634],
    ]

    # Chemical subsystems
    inter['chem'] = {
        'parts': [
            list(range(0, 2)),  # Alpha, inside
            list(range(2, 4)),  # Alpha, outside
            list(range(4, 6)),  # Beta,  inside
            list(range(6, 8)),  # Beta,  outside
        ]
    }

    # Reaction rate matrix
    inter['chem']['rates'] = np.array(
        [[-0.3438, 0.1550, 0, 0], [0.3438, -0.1550, 0, 0], [0, 0, -0.7995, 0.4350], [0, 0, 0.7995, -0.4350]],
        dtype=float,
    )

    # Equilibrium concentrations with alpha-beta imbalance
    inter['chem']['concs'] = equilibrate(inter['chem']['rates'], [3.8034, 0, 14.2442, 0]).ravel().tolist()

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield', 't1_t2']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [
        0.9601e-9,  # Alpha, inside
        0.5255e-9,  # Alpha, outside
        0.9601e-9,  # Beta,  inside
        0.5255e-9,  # Beta,  outside
    ]
    inter['r1_rates'] = [0, 0, 0, 0, 0, 0, 0, 0]
    inter['r2_rates'] = [34.0359] * 8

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
    parameters['offset'] = -46681
    parameters['sweep'] = [8650, 8650]
    parameters['npoints'] = [512, 1024]
    parameters['zerofill'] = [1024, 1024]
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

    # Real part
    spectrum = -np.real(spectrum)

    # Process the experimental spectrum
    from scipy.io import loadmat

    data = loadmat(demodata_path('expt', 'glucose_expt_b.mat'))
    expt_spec = keep_rank(atranspose(data['spec']), 25)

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
    glucose_exsy_b()
