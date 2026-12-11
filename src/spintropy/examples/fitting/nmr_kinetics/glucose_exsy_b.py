"""
Fitting of 3,3-difluoroglucose NOESY with respect to the reaction
rates in a chemical exchange and the rotational correlation times
within Redfield theory.

Translated from glucose_exsy_b.m

Calculation time: hours (iteration count is limited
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
    atranspose,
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


def glucose_exsy_b():
    """Fitting difluoroglucose NOESY with chemical exchange."""

    # Get a figure going
    kfigure()
    scale_figure(np.array([1.75, 1.00]))

    # The panels of the simulated and the experimental spectrum
    ax1 = plt.subplot(1, 2, 1)
    ax2 = plt.subplot(1, 2, 2)

    # Load experimental data
    expt_data = loadmat(demodata_path('expt', 'glucose_expt_b.mat'))
    expt_spec = atranspose(expt_data['spec'])

    # Set the initial guess
    guess = np.array(
        [
            0.2331,
            0.1114,
            6.8446,
            0.1210,
            0.1423,
            0.1205,
            0.1697,
            0.0755,
            0.1158,
            0.0936,
            0.1256,
            26.9142,
            18.7751,
            25.5476,
            0.7948,
            0.4331,
            -9.0277,
            -9.2828,
            1.1924,
            32.9179,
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
        sys['magnet'] = 9.3933

        # Isotopes (8 spins)
        sys['isotopes'] = ['19F', '19F', '19F', '19F', '19F', '19F', '19F', '19F']

        # Chemical shifts with parameter adjustments
        base_shifts = np.array(
            [
                -113.70,
                -129.72,  # Alpha, inside
                -113.90,
                -129.87,  # Alpha, outside
                -116.25,
                -134.25,  # Beta,  inside
                -116.45,
                -134.35,  # Beta,  outside
            ]
        )
        shift_adjustments = params[3:11] - 0.1 * np.ones(8)
        inter = {}
        inter['zeeman'] = {'scalar': list(base_shifts + shift_adjustments)}

        # J-couplings (8x8), one line each for alpha inside, alpha outside, beta inside and beta outside
        inter['coupling'] = {'scalar': [[None] * 8 for _ in range(8)]}
        inter['coupling']['scalar'][0][1] = -265 + params[11]
        inter['coupling']['scalar'][2][3] = -265 + params[11]
        inter['coupling']['scalar'][4][5] = -258 + params[12]
        inter['coupling']['scalar'][6][7] = -258 + params[12]

        # Coordinates
        inter['coordinates'] = [
            [-0.0551, -1.2087, -1.6523],
            [-0.8604, -2.3200, -0.0624],
            [-0.0551, -1.2087, -1.6523],
            [-0.8604, -2.3200, -0.0624],
            [0.3831, -0.4876, 1.8363],
            [1.3928, -1.9042, 0.6634],
            [0.3831, -0.4876, 1.8363],
            [1.3928, -1.9042, 0.6634],
        ]

        # Chemical subsystems
        inter['chem'] = {}
        inter['chem']['parts'] = [
            [0, 1],  # Alpha, inside
            [2, 3],  # Alpha, outside
            [4, 5],  # Beta,  inside
            [6, 7],  # Beta,  outside
        ]

        # Reaction rate matrix
        inter['chem']['rates'] = [
            [-params[0], params[1], 0, 0],
            [params[0], -params[1], 0, 0],
            [0, 0, -params[14], params[15]],
            [0, 0, params[14], -params[15]],
        ]

        # Equilibrium concentrations with alpha-beta imbalance
        inter['chem']['concs'] = equilibrate(inter['chem']['rates'], [params[2], 0, params[13], 0])

        # Basis set
        bas = {}
        bas['formalism'] = 'sphten-liouv'
        bas['approximation'] = 'none'

        # Relaxation theory parameters
        inter['relaxation'] = ['redfield', 't1_t2']
        inter['equilibrium'] = 'zero'
        inter['rlx_keep'] = 'secular'
        inter['tau_c'] = [10 ** params[16], 10 ** params[17], 10 ** params[16], 10 ** params[17]]
        inter['r1_rates'] = [params[18]] * 8
        inter['r2_rates'] = [params[19]] * 8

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

        # Compute the least squares error and display parameters
        err = 1e-6 * np.sum((spectrum - expt_spec) ** 2)
        print(params)

        # Cosmetic SVD denoising for plotting
        expt_spec_plot = keep_rank(expt_spec, 25)

        # Theory vs experiment
        ax1.cla()
        plot_2d(spin_system, spectrum, parameters, 20, [0.01, 0.2, 0.5, 1.0], 2, 256, 6, 'both', ax=ax1)
        ktitle('simulated spectrum', ax=ax1)

        ax2.cla()
        plot_2d(spin_system, expt_spec_plot, parameters, 20, [0.01, 0.2, 0.5, 1.0], 2, 256, 6, 'positive', ax=ax2)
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
    glucose_exsy_b()
