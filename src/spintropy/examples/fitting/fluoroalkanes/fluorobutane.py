"""
Fitting of 1H NMR spectrum of 2-fluorobutane with respect
to J-couplings. See our paper for further details:

       https://doi.org/doi/10.1021/acs.joc.4c00670

Translated from fluorobutane.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    neil.wells@soton.ac.uk
    bruno.linclau@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
from scipy.optimize import fmin
from scipy.interpolate import PchipInterpolator
from scipy.io import loadmat
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    acquire,
    add_citation,
    apodisation,
    basis,
    create,
    kfigure,
    kgrid,
    kxlabel,
    liquid,
    scale_figure,
    spin,
    spinach_capture,
    state,
)


@add_citation('Poole2024', 'Conformational analysis of 1,3-difluorinated alkanes')
def fluorobutane():
    """Fitting 1H NMR spectrum of 2-fluorobutane."""

    # Load experimental data
    data_f = loadmat(demodata_path('mat', 'fluoroalkanes', 'fluorobutane_fluorine.mat'))
    spec_f = data_f['spec_f'].flatten()
    axis_f = data_f['axis_f'].flatten()
    data_h = loadmat(demodata_path('mat', 'fluoroalkanes', 'fluorobutane_proton.mat'))
    spec_ch = data_h['spec_ch'].flatten()
    axis_ch = data_h['axis_ch'].flatten()
    spec_ch2 = data_h['spec_ch2'].flatten()
    axis_ch2 = data_h['axis_ch2'].flatten()

    # Normalise the data
    spec_ch = -1 * spec_ch / np.trapezoid(spec_ch, axis_ch)
    spec_ch2 = -2 * spec_ch2 / np.trapezoid(spec_ch2, axis_ch2)
    spec_f = -1 * spec_f / np.trapezoid(spec_f, axis_f)

    # Concatenate spectral intervals
    spec_h = np.concatenate([spec_ch, spec_ch2])
    axis_h = np.concatenate([axis_ch, axis_ch2])

    # Set the guess
    guess = np.array([23.9529, 6.2219, 7.4903, 7.1692, 4.9608, 17.4939, 26.2802, 48.6869, -14.0924, 1.8099, 4.3571])

    # Set up figure
    fig = kfigure()
    ax1, ax2, ax3 = fig.subplots(3, 1)
    scale_figure(np.array([2.00, 1.75]))

    def errfun(params):
        """Least squares error function."""

        # Silence Spinach
        sys = {}
        sys['output'] = 'hush'
        sys['disable'] = ['hygiene']

        # Absorb parameters
        j_f_ch3 = params[0]
        j_h_ch3_near = params[1]
        j_h_ch3_far = params[2]
        j3_h_h_one = params[3]
        j3_h_h_two = params[4]
        j3_f_h_one = params[5]
        j3_f_h_two = params[6]
        j2_f_h = params[7]
        j2_h_h = params[8]
        A = params[9]
        B = params[10]

        # Spin system
        sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '19F']

        # Magnet field
        sys['magnet'] = 11.7464

        # Chemical shifts
        inter = {}
        inter['zeeman'] = {'scalar': [None] * 10}
        # CH3 far
        inter['zeeman']['scalar'][0] = 0.982
        inter['zeeman']['scalar'][1] = 0.982
        inter['zeeman']['scalar'][2] = 0.982
        # CH3 near
        inter['zeeman']['scalar'][3] = 1.333
        inter['zeeman']['scalar'][4] = 1.333
        inter['zeeman']['scalar'][5] = 1.333
        # CHF
        inter['zeeman']['scalar'][6] = 4.6075
        # CH2
        inter['zeeman']['scalar'][7] = 1.5949
        inter['zeeman']['scalar'][8] = 1.6890
        # Fluorine
        inter['zeeman']['scalar'][9] = -173.184

        # Scalar couplings (10x10)
        inter['coupling'] = {'scalar': [[None] * 10 for _ in range(10)]}
        inter['coupling']['scalar'][0][8] = j_h_ch3_far
        inter['coupling']['scalar'][1][8] = j_h_ch3_far
        inter['coupling']['scalar'][2][8] = j_h_ch3_far
        inter['coupling']['scalar'][0][7] = j_h_ch3_far
        inter['coupling']['scalar'][1][7] = j_h_ch3_far
        inter['coupling']['scalar'][2][7] = j_h_ch3_far
        inter['coupling']['scalar'][3][6] = j_h_ch3_near
        inter['coupling']['scalar'][4][6] = j_h_ch3_near
        inter['coupling']['scalar'][5][6] = j_h_ch3_near
        inter['coupling']['scalar'][3][9] = j_f_ch3
        inter['coupling']['scalar'][4][9] = j_f_ch3
        inter['coupling']['scalar'][5][9] = j_f_ch3
        inter['coupling']['scalar'][6][7] = j3_h_h_two
        inter['coupling']['scalar'][6][8] = j3_h_h_one
        inter['coupling']['scalar'][6][9] = j2_f_h
        inter['coupling']['scalar'][7][8] = j2_h_h
        inter['coupling']['scalar'][7][9] = j3_f_h_two
        inter['coupling']['scalar'][8][9] = j3_f_h_one

        # Basis set and symmetry
        bas = {}
        bas['formalism'] = 'zeeman-hilb'
        bas['approximation'] = 'none'
        bas['sym_group'] = ['S3', 'S3']
        bas['sym_spins'] = [[0, 1, 2], [3, 4, 5]]

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Sequence parameters (1H)
        parameters_h = {}
        parameters_h['spins'] = ['1H']
        parameters_h['rho0'] = state(spin_system, 'L+', '1H')
        parameters_h['coil'] = state(spin_system, 'L+', '1H')
        parameters_h['decouple'] = []
        parameters_h['offset'] = 1400
        parameters_h['sweep'] = 2000
        parameters_h['npoints'] = 4096
        parameters_h['zerofill'] = 32768
        parameters_h['axis_units'] = 'ppm'
        parameters_h['invert_axis'] = 1

        # Simulation (1H)
        fid = liquid(spin_system, acquire, parameters_h, 'nmr')

        # Apodisation and scaling
        fid = apodisation(spin_system, fid, [['gauss', 6.0]]) / 2e3

        # Fourier transform
        sim_h = A * fftshift(fft(fid, parameters_h['zerofill']))

        # Axis generation
        ax_h = np.linspace(-parameters_h['sweep'] / 2, parameters_h['sweep'] / 2, len(sim_h)) + parameters_h['offset']
        ax_h = 1000000 * (2 * np.pi) * ax_h / (spin(parameters_h['spins'][0])[1] * spin_system['inter']['magnet'])

        # Axis unification
        sort_idx = np.argsort(ax_h)
        sim_h = PchipInterpolator(ax_h[sort_idx], np.real(sim_h[sort_idx]))(axis_h)

        # Cut-out point
        sim_h[3769:3820] = 0
        expt_h_cut = spec_h.copy()
        expt_h_cut[3769:3820] = 0

        # Plotting (1H)
        ax1.cla()
        ax1.plot(axis_h, np.real(expt_h_cut), 'ro', markersize=1)
        ax1.plot(axis_h, np.real(sim_h), 'b-')
        ax1.set_xlim([1.5, 1.8])
        kgrid(ax1)
        ax1.invert_xaxis()
        kxlabel('chemical shift, ppm', ax=ax1)

        ax2.cla()
        ax2.plot(axis_h, np.real(expt_h_cut), 'ro', markersize=1)
        ax2.plot(axis_h, np.real(sim_h), 'b-')
        ax2.set_xlim([4.51, 4.70])
        kgrid(ax2)
        ax2.invert_xaxis()
        kxlabel('chemical shift, ppm', ax=ax2)

        # Sequence parameters (19F)
        parameters_19f = {}
        parameters_19f['spins'] = ['19F']
        parameters_19f['rho0'] = state(spin_system, 'L+', '19F')
        parameters_19f['coil'] = state(spin_system, 'L+', '19F')
        parameters_19f['decouple'] = []
        parameters_19f['offset'] = -81529
        parameters_19f['sweep'] = 250
        parameters_19f['npoints'] = 512
        parameters_19f['zerofill'] = 2048
        parameters_19f['axis_units'] = 'ppm'
        parameters_19f['invert_axis'] = 1

        # Simulation (19F)
        fid = liquid(spin_system, acquire, parameters_19f, 'nmr')

        # Apodisation and scaling
        fid = apodisation(spin_system, fid, [['gauss', 6.0]]) / 1e3

        # Fourier transform
        sim_f = B * fftshift(fft(fid, parameters_19f['zerofill']))

        # Axis generation
        ax_19f = (
            np.linspace(-parameters_19f['sweep'] / 2, parameters_19f['sweep'] / 2, len(sim_f))
            + parameters_19f['offset']
        )
        ax_19f = 1000000 * (2 * np.pi) * ax_19f / (spin(parameters_19f['spins'][0])[1] * spin_system['inter']['magnet'])

        # Axis unification
        sort_idx = np.argsort(ax_19f)
        sim_f = PchipInterpolator(ax_19f[sort_idx], np.real(sim_f[sort_idx]))(axis_f)

        # Plotting (19F)
        ax3.cla()
        ax3.plot(axis_f, np.real(spec_f), 'r.', markersize=1)
        ax3.plot(axis_f, np.real(sim_f), 'b-')
        ax3.set_xlim([-173.4, -172.95])
        kgrid(ax3)
        ax3.invert_xaxis()
        kxlabel('chemical shift, ppm', ax=ax3)

        # Print the parameters
        print(params)
        plt.draw()
        plt.pause(0.01)

        # Error functional
        err = (
            np.linalg.norm(np.real(expt_h_cut) - np.real(sim_h)) ** 2
            + np.linalg.norm(np.real(spec_f) - np.real(sim_f)) ** 2
        )

        return err

    # Run the optimisation
    answer = fmin(errfun, guess, maxiter=5000, maxfun=np.inf)

    # Display the result
    print(answer)

    spinach_capture(axis_h=axis_h, spec_f=spec_f, answer=answer)


if __name__ == '__main__':
    fluorobutane()
