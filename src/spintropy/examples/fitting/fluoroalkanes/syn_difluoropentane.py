"""
Fitting of 1H NMR spectrum of syn-2,4-difluoropentane with
respect to J-couplings. See our paper for further details:

       https://doi.org/doi/10.1021/acs.joc.4c00670

Translated from syn_difluoropentane.m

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
    klegend,
    kxlabel,
    liquid,
    scale_figure,
    spinach_capture,
    state,
    sweep2ticks,
)


@add_citation('Poole2024', 'Conformational analysis of 1,3-difluorinated alkanes')
def syn_difluoropentane():
    """Fitting 1H NMR spectrum of syn-2,4-difluoropentane."""

    # Load experimental data
    data_f = loadmat(demodata_path('mat', 'fluoroalkanes', 'syn_dfp_fluorine.mat'))
    axis_expt_f = data_f['axis_ppm'].flatten()
    spec_expt_f = data_f['spec'].flatten()
    data_ha = loadmat(demodata_path('mat', 'fluoroalkanes', 'syn_dfp_proton_a.mat'))
    axis_expt_ha = data_ha['axis_ppm'].flatten()
    spec_expt_ha = data_ha['spec'].flatten()
    data_hb = loadmat(demodata_path('mat', 'fluoroalkanes', 'syn_dfp_proton_b.mat'))
    axis_expt_hb = data_hb['axis_ppm'].flatten()
    spec_expt_hb = data_hb['spec'].flatten()

    # Normalise and shift the data
    spec_expt_f = 7 * spec_expt_f / np.max(spec_expt_f)
    spec_expt_ha = 4 * spec_expt_ha / np.max(spec_expt_ha) - 0.1
    spec_expt_hb = 10 * spec_expt_hb / np.max(spec_expt_hb)

    # Set the guess
    guess = np.array(
        [6.2780, 23.5067, 5.1361, 7.0537, 24.9899, 16.9264, 48.0475, 1.6017, -14.5413, 0.7437, 0.8771, 0.6311]
    )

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

        # Optional GPU arithmetic

        # sys['enable'] = ['gpu']

        # Magnet induction
        sys['magnet'] = 11.7464

        # Isotopes (12 spins)
        sys['isotopes'] = ['1H', '1H', '1H', '1H', '19F', '1H', '1H', '1H', '19F', '1H', '1H', '1H']

        # Chemical shifts
        inter = {}
        inter['zeeman'] = {'scalar': [None] * 12}
        inter['zeeman']['scalar'][0] = 1.0189
        inter['zeeman']['scalar'][1] = 1.0189
        inter['zeeman']['scalar'][2] = 1.0189
        inter['zeeman']['scalar'][9] = 1.0189
        inter['zeeman']['scalar'][10] = 1.0189
        inter['zeeman']['scalar'][11] = 1.0189
        inter['zeeman']['scalar'][3] = 4.8515
        inter['zeeman']['scalar'][7] = 4.8515
        inter['zeeman']['scalar'][4] = -173.4592
        inter['zeeman']['scalar'][8] = -173.4592
        inter['zeeman']['scalar'][5] = 1.7910
        inter['zeeman']['scalar'][6] = 2.1519

        # J-couplings (12x12)
        inter['coupling'] = {'scalar': [[None] * 12 for _ in range(12)]}
        inter['coupling']['scalar'][0][3] = params[0]
        inter['coupling']['scalar'][1][3] = params[0]
        inter['coupling']['scalar'][2][3] = params[0]
        inter['coupling']['scalar'][7][9] = params[0]
        inter['coupling']['scalar'][7][10] = params[0]
        inter['coupling']['scalar'][7][11] = params[0]
        inter['coupling']['scalar'][0][4] = params[1]
        inter['coupling']['scalar'][1][4] = params[1]
        inter['coupling']['scalar'][2][4] = params[1]
        inter['coupling']['scalar'][8][9] = params[1]
        inter['coupling']['scalar'][8][10] = params[1]
        inter['coupling']['scalar'][8][11] = params[1]
        inter['coupling']['scalar'][3][5] = params[2]
        inter['coupling']['scalar'][7][5] = params[2]
        inter['coupling']['scalar'][3][6] = params[3]
        inter['coupling']['scalar'][7][6] = params[3]
        inter['coupling']['scalar'][4][5] = params[4]
        inter['coupling']['scalar'][8][5] = params[4]
        inter['coupling']['scalar'][4][6] = params[5]
        inter['coupling']['scalar'][8][6] = params[5]
        inter['coupling']['scalar'][3][4] = params[6]
        inter['coupling']['scalar'][7][8] = params[6]
        inter['coupling']['scalar'][4][8] = params[7]
        inter['coupling']['scalar'][5][6] = params[8]

        # Basis set and symmetry
        bas = {}
        bas['formalism'] = 'zeeman-hilb'
        bas['approximation'] = 'none'
        bas['sym_group'] = ['S3', 'S3']
        bas['sym_spins'] = [[0, 1, 2], [9, 10, 11]]

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Sequence parameters (19F)
        parameters_f = {}
        parameters_f['spins'] = ['19F']
        parameters_f['rho0'] = state(spin_system, 'L+', '19F')
        parameters_f['coil'] = state(spin_system, 'L+', '19F')
        parameters_f['decouple'] = []
        parameters_f['offset'] = -81655
        parameters_f['sweep'] = 300
        parameters_f['npoints'] = 512
        parameters_f['zerofill'] = 2048
        parameters_f['axis_units'] = 'ppm'
        parameters_f['invert_axis'] = 1

        # Sequence parameters (1H A)
        parameters_ha = {}
        parameters_ha['spins'] = ['1H']
        parameters_ha['rho0'] = state(spin_system, ['L+'], [3]) + state(spin_system, ['L+'], [7])
        parameters_ha['coil'] = state(spin_system, ['L+'], [3]) + state(spin_system, ['L+'], [7])
        parameters_ha['decouple'] = []
        parameters_ha['offset'] = 2426
        parameters_ha['sweep'] = 128
        parameters_ha['npoints'] = 256
        parameters_ha['zerofill'] = 1024
        parameters_ha['axis_units'] = 'ppm'
        parameters_ha['invert_axis'] = 1

        # Sequence parameters (1H B)
        parameters_hb = {}
        parameters_hb['spins'] = ['1H']
        parameters_hb['rho0'] = state(spin_system, ['L+'], [5]) + state(spin_system, ['L+'], [6])
        parameters_hb['coil'] = state(spin_system, ['L+'], [5]) + state(spin_system, ['L+'], [6])
        parameters_hb['decouple'] = []
        parameters_hb['offset'] = 986
        parameters_hb['sweep'] = 350
        parameters_hb['npoints'] = 512
        parameters_hb['zerofill'] = 2048
        parameters_hb['axis_units'] = 'ppm'
        parameters_hb['invert_axis'] = 1

        # Simulation
        fid_f = liquid(spin_system, acquire, parameters_f, 'nmr')
        fid_ha = liquid(spin_system, acquire, parameters_ha, 'nmr')
        fid_hb = liquid(spin_system, acquire, parameters_hb, 'nmr')

        # Apodisation and scaling
        fid_f = params[9] * apodisation(spin_system, fid_f, [['gauss', 7.0]]) / 4e3
        fid_ha = params[10] * apodisation(spin_system, fid_ha, [['gauss', 7.0]]) / 4e3
        fid_hb = params[11] * apodisation(spin_system, fid_hb, [['gauss', 6.0]]) / 4e3

        # Fourier transform
        spec_theo_f = np.real(fftshift(fft(fid_f, parameters_f['zerofill'])))
        spec_theo_f = spec_theo_f[::-1]
        spec_theo_ha = np.real(fftshift(fft(fid_ha, parameters_ha['zerofill'])))
        spec_theo_ha = spec_theo_ha[::-1]
        spec_theo_hb = np.real(fftshift(fft(fid_hb, parameters_hb['zerofill'])))
        spec_theo_hb = spec_theo_hb[::-1]

        # Axis unification and interpolation
        axis_theo_f = sweep2ticks(parameters_f['offset'], parameters_f['sweep'], parameters_f['zerofill'])
        axis_theo_ha = sweep2ticks(parameters_ha['offset'], parameters_ha['sweep'], parameters_ha['zerofill'])
        axis_theo_hb = sweep2ticks(parameters_hb['offset'], parameters_hb['sweep'], parameters_hb['zerofill'])

        # Convert to ppm (index 4 is 19F, index 0 is 1H)
        axis_theo_f = -2 * np.pi * 1e6 * axis_theo_f / spin_system['inter']['basefrqs'][4]
        axis_theo_ha = -2 * np.pi * 1e6 * axis_theo_ha / spin_system['inter']['basefrqs'][0]
        axis_theo_hb = -2 * np.pi * 1e6 * axis_theo_hb / spin_system['inter']['basefrqs'][0]

        # Interpolate onto experimental axes
        sort_f = np.argsort(axis_theo_f)
        spec_theo_f = PchipInterpolator(axis_theo_f[sort_f], spec_theo_f[sort_f])(axis_expt_f)
        sort_ha = np.argsort(axis_theo_ha)
        spec_theo_ha = PchipInterpolator(axis_theo_ha[sort_ha], spec_theo_ha[sort_ha])(axis_expt_ha)
        sort_hb = np.argsort(axis_theo_hb)
        spec_theo_hb = PchipInterpolator(axis_theo_hb[sort_hb], spec_theo_hb[sort_hb])(axis_expt_hb)

        # Plotting
        ax1.cla()
        ax1.plot(axis_expt_f, spec_expt_f, 'ro', markersize=1)
        ax1.plot(axis_expt_f, spec_theo_f, 'b-')
        ax1.set_xmargin(0.0)
        ax1.set_ymargin(0.0)
        ax1.set_xlim(ax1.get_xlim()[::-1])
        kxlabel('chemical shift, ppm', ax=ax1)
        kgrid(ax1)

        ax2.cla()
        ax2.plot(axis_expt_ha, spec_expt_ha, 'ro', markersize=1)
        ax2.plot(axis_expt_ha, spec_theo_ha, 'b-')
        ax2.set_xmargin(0.0)
        ax2.set_ymargin(0.0)
        ax2.set_xlim(ax2.get_xlim()[::-1])
        kxlabel('chemical shift, ppm', ax=ax2)
        kgrid(ax2)

        ax3.cla()
        ax3.plot(axis_expt_hb, spec_expt_hb, 'ro', markersize=1)
        ax3.plot(axis_expt_hb, spec_theo_hb, 'b-')
        ax3.set_xmargin(0.0)
        ax3.set_ymargin(0.0)
        ax3.set_xlim(ax3.get_xlim()[::-1])
        kxlabel('chemical shift, ppm', ax=ax3)
        kgrid(ax3)
        klegend(['experiment', 'simulation'], ax=ax3)

        print(params)
        plt.draw()
        plt.pause(0.01)

        # Error functional
        err = (
            np.linalg.norm(spec_expt_f - spec_theo_f) ** 2
            + np.linalg.norm(spec_expt_ha - spec_theo_ha) ** 2
            + np.linalg.norm(spec_expt_hb - spec_theo_hb) ** 2
        )

        return err

    # Run the optimisation
    answer = fmin(errfun, guess, maxiter=5000, maxfun=np.inf)

    # Display the result
    print(answer)

    # Record the outputs for parity comparison
    spinach_capture(
        axis_expt_f=axis_expt_f,
        spec_expt_f=spec_expt_f,
        axis_expt_ha=axis_expt_ha,
        spec_expt_ha=spec_expt_ha,
        axis_expt_hb=axis_expt_hb,
        spec_expt_hb=spec_expt_hb,
        answer=answer,
    )


if __name__ == '__main__':
    syn_difluoropentane()
