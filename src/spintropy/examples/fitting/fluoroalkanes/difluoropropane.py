"""
Fitting of 1H and 19F NMR spectrums of 1,3-difluoropropane with
respect to J-couplings. See our paper for further details:

          https://doi.org/doi/10.1021/acs.joc.4c00670

Translated from difluoropropane.m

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
from scipy.optimize import minimize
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
    spinach_capture,
    state,
    sweep2ticks,
)


@add_citation('Poole2024', 'Conformational analysis of 1,3-difluorinated alkanes')
def difluoropropane():
    """Fitting 1H and 19F NMR spectra of 1,3-difluoropropane."""

    # Load experimental data
    data_f = loadmat(demodata_path('mat', 'fluoroalkanes', 'difluoropropane_fluorine.mat'))
    axis_expt_f = data_f['axis_ppm'].flatten()
    spec_expt_f = data_f['spec'].flatten()
    data_ha = loadmat(demodata_path('mat', 'fluoroalkanes', 'difluoropropane_proton_a.mat'))
    axis_expt_ha = data_ha['axis_ppm'].flatten()
    spec_expt_ha = data_ha['spec'].flatten()
    data_hb = loadmat(demodata_path('mat', 'fluoroalkanes', 'difluoropropane_proton_b.mat'))
    axis_expt_hb = data_hb['axis_ppm'].flatten()
    spec_expt_hb = data_hb['spec'].flatten()

    # Normalise the data
    spec_expt_f = spec_expt_f / np.max(spec_expt_f)
    spec_expt_ha = spec_expt_ha / np.max(spec_expt_ha)
    spec_expt_hb = spec_expt_hb / np.max(spec_expt_hb)

    # Set the guess
    guess = np.array([0.3023, 1.1605, 0.7390, 47.0061, 5.7870, 25.7705])

    # Set up figure
    fig = kfigure()
    ax1, ax2, ax3 = fig.subplots(3, 1)
    scale_figure(np.array([2.00, 1.75]))

    def errfun(params):
        """Least squares error function."""

        # Silence the output
        sys = {}
        sys['output'] = 'hush'
        sys['disable'] = ['hygiene']

        # Magnet induction
        sys['magnet'] = 11.7464

        # Isotopes (8 spins)
        sys['isotopes'] = ['1H', '1H', '19F', '1H', '1H', '19F', '1H', '1H']

        # Shifts
        inter = {}
        inter['zeeman'] = {'scalar': [None] * 8}
        inter['zeeman']['scalar'][0] = 4.6075
        inter['zeeman']['scalar'][1] = 4.6075
        inter['zeeman']['scalar'][2] = -223.5314
        inter['zeeman']['scalar'][3] = 2.1011
        inter['zeeman']['scalar'][4] = 2.1011
        inter['zeeman']['scalar'][5] = -223.5314
        inter['zeeman']['scalar'][6] = 4.6075
        inter['zeeman']['scalar'][7] = 4.6075

        # J-couplings (8x8)
        inter['coupling'] = {'scalar': [[None] * 8 for _ in range(8)]}
        inter['coupling']['scalar'][0][2] = params[3]
        inter['coupling']['scalar'][1][2] = params[3]
        inter['coupling']['scalar'][5][6] = params[3]
        inter['coupling']['scalar'][5][7] = params[3]
        inter['coupling']['scalar'][0][3] = params[4]
        inter['coupling']['scalar'][0][4] = params[4]
        inter['coupling']['scalar'][1][3] = params[4]
        inter['coupling']['scalar'][1][4] = params[4]
        inter['coupling']['scalar'][3][6] = params[4]
        inter['coupling']['scalar'][3][7] = params[4]
        inter['coupling']['scalar'][4][6] = params[4]
        inter['coupling']['scalar'][4][7] = params[4]
        inter['coupling']['scalar'][2][3] = params[5]
        inter['coupling']['scalar'][2][4] = params[5]
        inter['coupling']['scalar'][3][5] = params[5]
        inter['coupling']['scalar'][4][5] = params[5]

        # Basis set and symmetry
        bas = {}
        bas['formalism'] = 'zeeman-hilb'
        bas['approximation'] = 'none'
        bas['sym_group'] = ['S2', 'S2']
        bas['sym_spins'] = [[0, 1], [6, 7]]

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Sequence parameters (19F)
        parameters_f = {}
        parameters_f['spins'] = ['19F']
        parameters_f['rho0'] = state(spin_system, 'L+', [2, 5])
        parameters_f['coil'] = state(spin_system, 'L+', [2, 5])
        parameters_f['decouple'] = []
        parameters_f['offset'] = -105059
        parameters_f['sweep'] = 600
        parameters_f['npoints'] = 2048
        parameters_f['zerofill'] = 4096
        parameters_f['axis_units'] = 'ppm'
        parameters_f['invert_axis'] = 1

        # Sequence parameters (1H A)
        parameters_ha = {}
        parameters_ha['spins'] = ['1H']
        parameters_ha['rho0'] = state(spin_system, 'L+', [0, 1, 6, 7])
        parameters_ha['coil'] = state(spin_system, 'L+', [0, 1, 6, 7])
        parameters_ha['decouple'] = []
        parameters_ha['offset'] = 2300
        parameters_ha['sweep'] = 128
        parameters_ha['npoints'] = 512
        parameters_ha['zerofill'] = 1024
        parameters_ha['axis_units'] = 'ppm'
        parameters_ha['invert_axis'] = 1

        # Sequence parameters (1H B)
        parameters_hb = {}
        parameters_hb['spins'] = ['1H']
        parameters_hb['rho0'] = state(spin_system, 'L+', [3, 4])
        parameters_hb['coil'] = state(spin_system, 'L+', [3, 4])
        parameters_hb['decouple'] = []
        parameters_hb['offset'] = 1050
        parameters_hb['sweep'] = 300
        parameters_hb['npoints'] = 1024
        parameters_hb['zerofill'] = 2048
        parameters_hb['axis_units'] = 'ppm'
        parameters_hb['invert_axis'] = 1

        # Simulation
        fid_f = liquid(spin_system, acquire, parameters_f, 'nmr')
        fid_ha = liquid(spin_system, acquire, parameters_ha, 'nmr')
        fid_hb = liquid(spin_system, acquire, parameters_hb, 'nmr')

        # Apodisation and scaling
        fid_f = params[0] * apodisation(spin_system, fid_f, [['exp', 8.0]]) / 3e2
        fid_ha = params[1] * apodisation(spin_system, fid_ha, [['exp', 9.0]]) / 3e2
        fid_hb = params[2] * apodisation(spin_system, fid_hb, [['exp', 6]]) / 3e2

        # Fourier transform
        spec_theo_f = 0.05 * np.real(fftshift(fft(fid_f, parameters_f['zerofill'])))
        spec_theo_f = spec_theo_f[::-1]
        spec_theo_ha = 0.05 * np.real(fftshift(fft(fid_ha, parameters_ha['zerofill'])))
        spec_theo_ha = spec_theo_ha[::-1]
        spec_theo_hb = 0.05 * np.real(fftshift(fft(fid_hb, parameters_hb['zerofill'])))
        spec_theo_hb = spec_theo_hb[::-1]

        # Axis unification and interpolation
        axis_theo_f = sweep2ticks(parameters_f['offset'], parameters_f['sweep'], parameters_f['zerofill'])
        axis_theo_ha = sweep2ticks(parameters_ha['offset'], parameters_ha['sweep'], parameters_ha['zerofill'])
        axis_theo_hb = sweep2ticks(parameters_hb['offset'], parameters_hb['sweep'], parameters_hb['zerofill'])

        # Convert to ppm (index 2 is 19F, index 0 is 1H)
        axis_theo_f = -2 * np.pi * 1e6 * axis_theo_f / spin_system['inter']['basefrqs'][2]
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
        ax1.plot(axis_expt_f, spec_expt_f, 'r.')
        ax1.plot(axis_expt_f, spec_theo_f, 'b-')
        ax1.set_xmargin(0.0)
        ax1.set_xlim(ax1.get_xlim()[::-1])
        kxlabel('chemical shift, ppm', ax=ax1)
        kgrid(ax1)

        ax2.cla()
        ax2.plot(axis_expt_ha, spec_expt_ha, 'r.')
        ax2.plot(axis_expt_ha, spec_theo_ha, 'b-')
        ax2.set_xmargin(0.0)
        ax2.set_xlim(ax2.get_xlim()[::-1])
        kxlabel('chemical shift, ppm', ax=ax2)
        kgrid(ax2)

        ax3.cla()
        ax3.plot(axis_expt_hb, spec_expt_hb, 'r.')
        ax3.plot(axis_expt_hb, spec_theo_hb, 'b-')
        ax3.set_xmargin(0.0)
        ax3.set_xlim(ax3.get_xlim()[::-1])
        kxlabel('chemical shift, ppm', ax=ax3)
        kgrid(ax3)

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
    # DIV: c2413ec0a5a735a2bca371
    result = minimize(errfun, guess, method='BFGS', jac='2-point', options={'disp': True, 'maxiter': 5000})
    answer = result.x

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
    difluoropropane()
