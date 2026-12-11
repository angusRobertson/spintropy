"""
Simultaneous fitting of multiple 51V MAS NMR spectra with
respect to the chemical shielding anisotropy and quadrupole
coupling tensor parameters.

Translated from vfit_4sim_ik.m

Calculation time: hours, much faster with a GPU.

MATLAB implementation author(s):

    m.carravetta@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.optimize import fmin

from spintropy import basis, create, eeqq2nqi, singlerot, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import apodisation, scale_figure, acquire, kfigure, kgrid, kxlabel


def vfit_4sim_ik():
    """Simultaneous fitting of multiple 51V MAS NMR spectra."""

    # Load and filter the data
    s29 = np.loadtxt(demodata_path('spc', 'v12_29_dec15.spc'))
    s29 = savgol_filter(s29, window_length=51, polyorder=3, axis=0)
    s31 = np.loadtxt(demodata_path('spc', 'v12_31_dec15.spc'))
    s31 = savgol_filter(s31, window_length=51, polyorder=3, axis=0)
    s33 = np.loadtxt(demodata_path('spc', 'v12_33_dec15.spc'))
    s33 = savgol_filter(s33, window_length=51, polyorder=3, axis=0)
    s35 = np.loadtxt(demodata_path('spc', 'v12_35_dec15.spc'))
    s35 = savgol_filter(s35, window_length=51, polyorder=3, axis=0)

    # Set spectral ranges
    kstart = 6199
    kend_a = 9999
    nrpoints_a = kend_a - kstart + 1
    nrpoints_b = 4096

    # Preprocess the spectra: extract axis and normalised intensity
    A35 = s35[kstart : kstart + nrpoints_b, 0].copy()
    S35 = np.zeros(nrpoints_b)
    S35[:nrpoints_a] = s35[kstart : kstart + nrpoints_a, 1] / np.max(s35[kstart : kstart + nrpoints_a, 1])

    A33 = s33[kstart : kstart + nrpoints_b, 0].copy()
    S33 = np.zeros(nrpoints_b)
    S33[:nrpoints_a] = s33[kstart : kstart + nrpoints_a, 1] / np.max(s33[kstart : kstart + nrpoints_a, 1])

    A31 = s31[kstart : kstart + nrpoints_b, 0].copy()
    S31 = np.zeros(nrpoints_b)
    S31[:nrpoints_a] = s31[kstart : kstart + nrpoints_a, 1] / np.max(s31[kstart : kstart + nrpoints_a, 1])

    A29 = s29[kstart : kstart + nrpoints_b, 0].copy()
    S29 = np.zeros(nrpoints_b)
    S29[:nrpoints_a] = s29[kstart : kstart + nrpoints_a, 1] / np.max(s29[kstart : kstart + nrpoints_a, 1])

    # Set the initial guess
    # [CSiso, CSaniso, CSeta, CSAeul_a, CSAeul_b, CSAeul_c, Qcc(MHz), Qeta]
    guess = np.array([-669.0, 564.0, 0.255, 82.0, 180.0, 19.0, 3.72, 0.62])

    # Get a figure going
    fig = kfigure()
    axes = fig.subplots(2, 2)
    scale_figure(np.array([1.75, 1.50]))

    def errfun(params):
        """Least squares error function."""

        # Display the parameters
        print(params)

        # Silence Spinach
        sys = {'output': 'hush', 'disable': ['hygiene']}
        sys['enable'] = ['zte']

        # sys['enable'] = ['zte', 'gpu']

        # Data dimensions
        sf_o1 = 157.7815
        sw_ppm = A35[nrpoints_b - 1] - A35[0]
        sw_hz = sw_ppm * sf_o1

        # Absorb parameters
        CS_iso = params[0]
        CS_aniso = -params[1]
        CS_eta = params[2]
        CSA_eul_a = (np.pi / 180) * params[3]
        CSA_eul_b = (np.pi / 180) * params[4]
        CSA_eul_c = (np.pi / 180) * params[5]
        Q_cc = params[6] * 1.0e6
        Q_eta = params[7]
        lw = 13000.0

        # Spin system
        sys['isotopes'] = ['51V']
        sys['magnet'] = 14.1

        # Chemical shifts (eigenvalues from Haeberlen convention)
        CSA_a = CS_iso - 0.5 * CS_aniso * (CS_eta + 1.0)
        CSA_b = CS_iso + 0.5 * CS_aniso * (CS_eta - 1.0)
        CSA_c = CS_iso + CS_aniso

        # Interaction specification
        inter = {
            'zeeman': {
                'eigs': [np.array([CSA_a, CSA_b, CSA_c]) + 456.818],
                'euler': [np.array([CSA_eul_a, CSA_eul_b, CSA_eul_c])],
            }
        }

        # Quadrupolar coupling
        inter['coupling'] = {'matrix': [[None]]}
        inter['coupling']['matrix'][0][0] = eeqq2nqi(Q_cc, Q_eta, 3.5, np.array([0, 0, 0]))

        # Basis set
        bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Experiment parameters
        parameters = {
            'axis': [1, 1, 1],
            'max_rank': 30,
            'grid': 'rep_2ang_200pts_oct',
            'sweep': sw_hz,
            'npoints': nrpoints_b,
            'zerofill': nrpoints_b,
            'offset': 0.5 * (A31[nrpoints_b - 1] + A31[0]),
            'spins': ['51V'],
            'decouple': [],
            'axis_units': 'ppm',
            'invert_axis': 1,
            'rho0': state(spin_system, 'L+', '51V'),
            'coil': state(spin_system, 'L+', '51V'),
        }

        # Simulation A (41 kHz MAS)
        parameters['rate'] = 41000
        fid_a = singlerot(spin_system, acquire, parameters, 'nmr')
        fid_a = apodisation(spin_system, fid_a, [['gauss', lw]])
        sim_spec_a = fftshift(fft(fid_a, parameters['zerofill']))
        # KEEP: 110e82603c7723d9467f05
        sim_spec_a = sim_spec_a / np.max(np.abs(sim_spec_a))

        # Simulation B (38.5 kHz MAS)
        parameters['rate'] = 38500
        fid_b = singlerot(spin_system, acquire, parameters, 'nmr')
        fid_b = apodisation(spin_system, fid_b, [['gauss', lw]])
        sim_spec_b = fftshift(fft(fid_b, parameters['zerofill']))
        sim_spec_b = sim_spec_b / np.max(np.abs(sim_spec_b))

        # Simulation C (36 kHz MAS)
        parameters['rate'] = 36000
        fid_c = singlerot(spin_system, acquire, parameters, 'nmr')
        fid_c = apodisation(spin_system, fid_c, [['gauss', lw]])
        sim_spec_c = fftshift(fft(fid_c, parameters['zerofill']))
        sim_spec_c = sim_spec_c / np.max(np.abs(sim_spec_c))

        # Simulation D (34 kHz MAS)
        parameters['rate'] = 34000
        fid_d = singlerot(spin_system, acquire, parameters, 'nmr')
        fid_d = apodisation(spin_system, fid_d, [['gauss', lw]])
        sim_spec_d = fftshift(fft(fid_d, parameters['zerofill']))
        sim_spec_d = sim_spec_d / np.max(np.abs(sim_spec_d))

        # Plotting
        axes[0, 0].cla()
        axes[0, 0].plot(A35, np.real(S35), 'ro', markersize=1)
        axes[0, 0].plot(A35, np.real(sim_spec_a))
        axes[0, 0].set_xlim(A35[0], A35[-1])
        axes[0, 0].set_ymargin(0.0)
        kxlabel('chemical shift, ppm', ax=axes[0, 0])
        kgrid(axes[0, 0])

        axes[0, 1].cla()
        axes[0, 1].plot(A33, np.real(S33), 'ro', markersize=1)
        axes[0, 1].plot(A33, np.real(sim_spec_b))
        axes[0, 1].set_xlim(A33[0], A33[-1])
        axes[0, 1].set_ymargin(0.0)
        kxlabel('chemical shift, ppm', ax=axes[0, 1])
        kgrid(axes[0, 1])

        axes[1, 0].cla()
        axes[1, 0].plot(A31, np.real(S31), 'ro', markersize=1)
        axes[1, 0].plot(A31, np.real(sim_spec_c))
        axes[1, 0].set_xlim(A31[0], A31[-1])
        axes[1, 0].set_ymargin(0.0)
        kxlabel('chemical shift, ppm', ax=axes[1, 0])
        kgrid(axes[1, 0])

        axes[1, 1].cla()
        axes[1, 1].plot(A29, np.real(S29), 'ro', markersize=1)
        axes[1, 1].plot(A29, np.real(sim_spec_d))
        axes[1, 1].set_xlim(A29[0], A29[-1])
        axes[1, 1].set_ymargin(0.0)
        kxlabel('chemical shift, ppm', ax=axes[1, 1])
        kgrid(axes[1, 1])

        plt.draw()
        plt.pause(0.01)

        # Error functional
        err = (
            np.linalg.norm(np.real(S35) - np.real(sim_spec_a)) ** 2
            + np.linalg.norm(np.real(S33) - np.real(sim_spec_b)) ** 2
            + np.linalg.norm(np.real(S31) - np.real(sim_spec_c)) ** 2
            + np.linalg.norm(np.real(S29) - np.real(sim_spec_d)) ** 2
        )
        return err

    # Run the optimisation
    fmin(errfun, guess, maxiter=5000, maxfun=np.inf)

    spinach_capture(A35=A35, S35=S35, A33=A33, S33=S33, A31=A31, S31=S31, A29=A29, S29=S29)


if __name__ == '__main__':
    vfit_4sim_ik()
