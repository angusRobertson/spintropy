"""
Fitting of 1H NMR spectrum of anti-2,3-difluorobutane with
respect to J-couplings. See our paper for further details:

       https://doi.org/doi/10.1021/acs.joc.4c00670

Translated from anti_difluorobutane.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    neil.wells@soton.ac.uk
    bruno.linclau@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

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
def anti_difluorobutane():
    """Fitting 1H NMR spectrum of anti-2,3-difluorobutane."""

    # Load experimental data
    data = loadmat(demodata_path('mat', 'fluoroalkanes', 'anti_dfb_proton.mat'))
    ch_axis_hz = data['ch_axis_hz'].flatten()
    ch_expt_data = data['ch_expt_data'].flatten()
    me_axis_hz = data['me_axis_hz'].flatten()
    me_expt_data = data['me_expt_data'].flatten()

    # Normalise the data
    ch_expt_data = -2 * ch_expt_data / np.trapezoid(ch_expt_data, ch_axis_hz)
    me_expt_data = -6 * me_expt_data / np.trapezoid(me_expt_data, me_axis_hz)

    # Concatenate spectral intervals
    expt_data = np.concatenate([ch_expt_data, me_expt_data])
    axis_hz = np.concatenate([ch_axis_hz, me_axis_hz])

    # Broaden out Z1 shim problem
    filt = np.exp(-10 * np.linspace(-1, 1, 100) ** 2)
    # KEEP: 83f20f95b258d39be2edc1
    first = len(filt) // 2
    expt_data = np.convolve(expt_data, filt)[first : first + len(expt_data)] / np.sum(filt)

    # Set the guess
    guess = np.array([24.08, 6.49, 1.44, 3.59, 15.73, 47.76, -13.58, 26.56, 1.7])

    # Get a figure going
    fig = kfigure()
    ax1, ax2 = fig.subplots(2, 1)
    scale_figure(np.array([1.0, 1.5]))

    def errfun(params):
        """Least squares error function."""

        # Silence Spinach
        sys = {}
        sys['output'] = 'hush'
        sys['disable'] = ['hygiene']

        # Absorb parameters
        j_f_ch3_near = params[0]
        j_h_ch3 = params[1]
        j_f_ch3_far = params[2]
        j3_h_h = params[3]
        j3_f_h = params[4]
        j2_f_h = params[5]
        j3_f_f = params[6]
        lw = params[7]
        A = params[8]

        # Spin system
        sys['isotopes'] = ['1H', '1H', '1H', '1H', '1H', '1H', '1H', '1H', '19F', '19F']

        # Magnet field
        sys['magnet'] = 11.7464

        # Chemical shifts
        inter = {}
        inter['zeeman'] = {'scalar': [None] * 10}
        inter['zeeman']['scalar'][0] = 1.32375
        inter['zeeman']['scalar'][1] = 1.32375
        inter['zeeman']['scalar'][2] = 1.32375
        inter['zeeman']['scalar'][3] = 1.32375
        inter['zeeman']['scalar'][4] = 1.32375
        inter['zeeman']['scalar'][5] = 1.32375
        inter['zeeman']['scalar'][6] = 4.61040
        inter['zeeman']['scalar'][7] = 4.61040
        inter['zeeman']['scalar'][8] = 0.00
        inter['zeeman']['scalar'][9] = 0.00

        # Scalar couplings
        inter['coupling'] = {'scalar': [[None] * 10 for _ in range(10)]}
        inter['coupling']['scalar'][0][8] = j_f_ch3_near
        inter['coupling']['scalar'][1][8] = j_f_ch3_near
        inter['coupling']['scalar'][2][8] = j_f_ch3_near
        inter['coupling']['scalar'][3][9] = j_f_ch3_near
        inter['coupling']['scalar'][4][9] = j_f_ch3_near
        inter['coupling']['scalar'][5][9] = j_f_ch3_near
        inter['coupling']['scalar'][0][9] = j_f_ch3_far
        inter['coupling']['scalar'][1][9] = j_f_ch3_far
        inter['coupling']['scalar'][2][9] = j_f_ch3_far
        inter['coupling']['scalar'][3][8] = j_f_ch3_far
        inter['coupling']['scalar'][4][8] = j_f_ch3_far
        inter['coupling']['scalar'][5][8] = j_f_ch3_far
        inter['coupling']['scalar'][0][6] = j_h_ch3
        inter['coupling']['scalar'][1][6] = j_h_ch3
        inter['coupling']['scalar'][2][6] = j_h_ch3
        inter['coupling']['scalar'][3][7] = j_h_ch3
        inter['coupling']['scalar'][4][7] = j_h_ch3
        inter['coupling']['scalar'][5][7] = j_h_ch3
        inter['coupling']['scalar'][6][7] = j3_h_h
        inter['coupling']['scalar'][7][8] = j3_f_h
        inter['coupling']['scalar'][6][9] = j3_f_h
        inter['coupling']['scalar'][6][8] = j2_f_h
        inter['coupling']['scalar'][7][9] = j2_f_h
        inter['coupling']['scalar'][8][9] = j3_f_f

        # Basis set and symmetry
        bas = {}
        bas['formalism'] = 'zeeman-hilb'
        bas['approximation'] = 'none'
        bas['sym_group'] = ['S3', 'S3']
        bas['sym_spins'] = [[0, 1, 2], [3, 4, 5]]

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Sequence parameters
        parameters = {}
        parameters['spins'] = ['1H']
        parameters['rho0'] = state(spin_system, 'L+', '1H')
        parameters['coil'] = state(spin_system, 'L+', '1H')
        parameters['decouple'] = []
        parameters['offset'] = 1500
        parameters['sweep'] = 1800
        parameters['npoints'] = 4096
        parameters['zerofill'] = 32768
        parameters['axis_units'] = 'Hz'
        parameters['invert_axis'] = 1

        # Simulation
        fid = liquid(spin_system, acquire, parameters, 'nmr')

        # Apodisation
        fid = apodisation(spin_system, fid, [['gauss', lw]])

        # Fourier transform
        sim_spec = A * fftshift(fft(fid, parameters['zerofill'])) / 1e6
        sim_spec = sim_spec[::-1]

        # Axis unification
        sim_axis = sweep2ticks(parameters['offset'], parameters['sweep'], parameters['zerofill'])
        sort_idx = np.argsort(sim_axis)
        sim_spec = PchipInterpolator(sim_axis[sort_idx], np.real(sim_spec[sort_idx]))(axis_hz)

        # Plotting
        ax1.cla()
        ax1.plot(axis_hz, np.real(expt_data), 'ro', markersize=1)
        ax1.plot(axis_hz, np.real(sim_spec), 'b-')
        ax1.set_xlim([2255, 2355])
        kgrid(ax1)
        kxlabel('Frequency, Hz', ax=ax1)
        klegend(['experiment', 'simulation'], ax=ax1)

        ax2.cla()
        ax2.plot(axis_hz, np.real(expt_data), 'ro', markersize=1)
        ax2.plot(axis_hz, np.real(sim_spec), 'b-')
        ax2.set_xlim([635, 690])
        kgrid(ax2)
        kxlabel('Frequency, Hz', ax=ax2)
        klegend(['experiment', 'simulation'], ax=ax2)

        plt.draw()
        plt.pause(0.01)

        # Error functional
        err = np.linalg.norm(np.real(expt_data) - np.real(sim_spec)) ** 2

        return err

    # Run the optimisation
    answer = fmin(errfun, guess, maxiter=5000, maxfun=np.inf)

    # Display the result
    print(answer)

    spinach_capture(axis_hz=axis_hz, expt_data=expt_data, answer=answer)


if __name__ == '__main__':
    anti_difluorobutane()
