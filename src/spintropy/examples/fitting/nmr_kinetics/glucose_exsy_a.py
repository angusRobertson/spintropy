"""
Fitting of 2,2,3,3-tetrafluoroglucose NOESY with respect to the
reaction rates in a chemical exchange problem and the rotational
correlation time within Redfield theory.

Translated from glucose_exsy_a.m

Calculation time: minutes (iteration count is limited
in this example file)

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    dmitry.shishmarev@sydney.edu.au
    philip.kuchel@sydney.edu.au

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
from scipy.optimize import fmin
from scipy.io import loadmat
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    apodisation,
    basis,
    create,
    equilibrate,
    keep_rank,
    kfigure,
    ktitle,
    liquid,
    noesy,
    plot_2d,
    scale_figure,
    spinach_capture,
    state,
)


def glucose_exsy_a():
    """Fitting tetrafluoroglucose NOESY with chemical exchange."""

    # Get a figure going
    kfigure()
    scale_figure(np.array([1.75, 1.00]))

    # The panels of the simulated and the experimental spectrum
    ax1 = plt.subplot(1, 2, 1)
    ax2 = plt.subplot(1, 2, 2)

    # Load experimental data
    expt_data = loadmat(demodata_path('expt', 'glucose_expt_a.mat'))
    expt_spec = np.rot90(expt_data['Expression1'], 2) / 5

    # Set the initial guess
    guess = np.array(
        [
            0.9448,
            1.6667,
            -8.4603,
            -9.0902,
            1.0074,
            0.1052,
            0.1032,
            0.0787,
            0.1125,
            0.1076,
            0.1273,
            0.0636,
            0.1367,
            0.0952,
            0.1171,
            0.0818,
            0.1226,
            0.1223,
            0.1079,
            0.1548,
            0.0500,
            -5.8355,
            -17.7155,
            16.7992,
            -51.4794,
            52.2778,
            -4.8695,
            -38.2804,
            32.1033,
            2.8853,
            -38.9973,
            0.9992,
            0.8724,
            1.3650,
            0.6937,
            26.6705,
        ]
    )

    def exsy_err(params):
        """Error function for EXSY fitting."""

        # Hush up Spinach
        sys = {}
        sys['output'] = 'hush'
        sys['disable'] = ['hygiene']
        sys['enable'] = ['zte', 'greedy']

        # Magnet field
        sys['magnet'] = 9.4

        # Isotopes (16 spins)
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

        # Chemical shifts with parameter adjustments
        base_shifts = np.array(
            [
                -120.5429,
                -133.9455,
                -129.3219,
                -129.5137,  # Alpha, inside
                -120.8449,
                -134.3029,
                -129.6334,
                -129.7151,  # Alpha, outside
                -136.4588,
                -139.5504,
                -131.8493,
                -132.1227,  # Beta,  inside
                -136.8020,
                -139.7067,
                -132.2969,
                -132.1936,  # Beta,  outside
            ]
        )
        shift_adjustments = params[5:21] - 0.1 * np.ones(16)
        inter = {}
        inter['zeeman'] = {'scalar': list(base_shifts + shift_adjustments)}

        # J-couplings (16x16)
        inter['coupling'] = {'scalar': [[None] * 16 for _ in range(16)]}

        # Alpha, inside (spins 0,1,2,3)
        inter['coupling']['scalar'][0][1] = -265 + params[21]
        inter['coupling']['scalar'][2][3] = -265 + params[21]
        inter['coupling']['scalar'][0][2] = 1.3 + params[22]
        inter['coupling']['scalar'][0][3] = 4.7 + params[23]
        inter['coupling']['scalar'][1][2] = 13.1 + params[24]
        inter['coupling']['scalar'][1][3] = 1.4 + params[25]

        # Alpha, outside (spins 4,5,6,7)
        inter['coupling']['scalar'][4][5] = -265 + params[21]
        inter['coupling']['scalar'][6][7] = -265 + params[21]
        inter['coupling']['scalar'][4][6] = 1.3 + params[22]
        inter['coupling']['scalar'][4][7] = 4.7 + params[23]
        inter['coupling']['scalar'][5][6] = 13.1 + params[24]
        inter['coupling']['scalar'][5][7] = 1.4 + params[25]

        # Beta, inside (spins 8,9,10,11)
        inter['coupling']['scalar'][8][9] = -258 + params[26]
        inter['coupling']['scalar'][10][11] = -258 + params[26]
        inter['coupling']['scalar'][8][10] = 1.0 + params[27]
        inter['coupling']['scalar'][8][11] = 12.1 + params[28]
        inter['coupling']['scalar'][9][10] = 3.7 + params[29]
        inter['coupling']['scalar'][9][11] = 25 + params[30]

        # Beta, outside (spins 12,13,14,15)
        inter['coupling']['scalar'][12][13] = -258 + params[26]
        inter['coupling']['scalar'][14][15] = -258 + params[26]
        inter['coupling']['scalar'][12][14] = 1.0 + params[27]
        inter['coupling']['scalar'][12][15] = 12.1 + params[28]
        inter['coupling']['scalar'][13][14] = 3.7 + params[29]
        inter['coupling']['scalar'][13][15] = 25 + params[30]

        # Coordinates
        inter['coordinates'] = [
            [-0.0551, -1.2087, -1.6523],
            [-0.8604, -2.3200, -0.0624],
            [-2.4464, -0.1125, -0.9776],
            [-1.9914, -0.0836, 1.0743],
            [-0.0551, -1.2087, -1.6523],
            [-0.8604, -2.3200, -0.0624],
            [-2.4464, -0.1125, -0.9776],
            [-1.9914, -0.0836, 1.0743],
            [0.3831, -0.4876, 1.8363],
            [1.3928, -1.9042, 0.6634],
            [2.3946, 0.8398, 0.6811],
            [2.1450, -0.1131, -1.1770],
            [0.3831, -0.4876, 1.8363],
            [1.3928, -1.9042, 0.6634],
            [2.3946, 0.8398, 0.6811],
            [2.1450, -0.1131, -1.1770],
        ]

        # Chemical subsystems
        inter['chem'] = {}
        inter['chem']['parts'] = [
            [0, 1, 2, 3],  # Alpha, inside
            [4, 5, 6, 7],  # Alpha, outside
            [8, 9, 10, 11],  # Beta,  inside
            [12, 13, 14, 15],  # Beta,  outside
        ]

        # Reaction rate matrix
        inter['chem']['rates'] = [
            [-params[0], params[1], 0, 0],
            [params[0], -params[1], 0, 0],
            [0, 0, -params[32], params[33]],
            [0, 0, params[32], -params[33]],
        ]

        # Equilibrium concentrations with alpha-beta imbalance
        inter['chem']['concs'] = equilibrate(inter['chem']['rates'], [6 - params[31], 0, 4 + params[31], 0])

        # Basis set
        bas = {}
        bas['formalism'] = 'sphten-liouv'
        bas['approximation'] = 'none'

        # Relaxation theory parameters
        inter['relaxation'] = ['redfield', 't1_t2']
        inter['equilibrium'] = 'zero'
        inter['rlx_keep'] = 'secular'
        inter['tau_c'] = [
            10 ** params[2],
            10 ** params[3],
            10 ** params[2],
            10 ** params[3],
        ]
        inter['r1_rates'] = [params[34]] * 16
        inter['r2_rates'] = [params[35]] * 16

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

        # Real part
        spectrum = -params[4] * np.real(spectrum)

        # Compute the least squares error and display parameters
        err = 1e-6 * np.sum((spectrum - expt_spec) ** 2)
        print(params)

        # Cosmetic SVD denoising for plotting
        expt_spec_plot = keep_rank(expt_spec, 50)

        # Theory vs experiment
        ax1.cla()
        plot_2d(
            spin_system,
            spectrum,
            parameters,
            20,
            [0.01, 0.2, 0.5, 1.0],
            2,
            256,
            6,
            'both',
            ax=ax1,
        )
        ktitle('simulated spectrum', ax=ax1)

        ax2.cla()
        plot_2d(
            spin_system,
            expt_spec_plot,
            parameters,
            20,
            [0.01, 0.2, 0.5, 1.0],
            2,
            256,
            6,
            'positive',
            ax=ax2,
        )
        ktitle('experimental spectrum', ax=ax2)

        plt.draw()
        plt.pause(0.01)

        return err

    # Run the optimisation
    answer = fmin(exsy_err, guess, maxiter=10, maxfun=np.inf)

    # Display the result
    print(answer)

    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    glucose_exsy_a()
