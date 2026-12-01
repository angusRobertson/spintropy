"""
Fitting of a 79Br MAS NMR spectrum of potassium bromide
with respect to the quadrupole coupling constant.

The spectrum cannot be fitted with a single quadrupolar
tensor; at least 3 are necessary, likely due to a dist-
ribution of electrostatic environments in the powder.

Translated from kbr_mas_fitting.m

Calculation time: hours.

MATLAB implementation author(s):

    sanjay.vinod-kumar@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt
from scipy.optimize import fmin

from spintropy import basis, create, singlerot, spinach_capture, state
from spintropy.demodata import demodata_path
from spintropy import apodisation, plot_1d, scale_figure, acquire, kfigure


def kbr_mas_fitting():
    """Fitting 79Br MAS NMR with multiple quadrupolar tensors."""

    # Load and normalise the data
    kbr_data = np.loadtxt(demodata_path('txt', 'KBr_400MHz_2kHz.txt'), delimiter=',')
    spec_expt = np.flipud(kbr_data[:, 1]) / 100

    # Set instrumental variables: magnet field (Tesla), MAS rate, receiver
    # offset and sweep width (Hz), points to acquire and zerofill to
    sys = {'magnet': 9.3659}
    parameters = {
        'rate': 2000,
        'offset': 6034.96,
        'sweep': 1e5,
        'npoints': 4096,
        'zerofill': 32768,
    }

    guess = np.array(
        [
            60.0933,  # chemical shift, ppm
            13.7569,  # three sets of XX, YY NQI eigenvalues, kHz
            1.6424,
            4.0779,
            4.5179,
            1.5885,
            0.9449,
            263.9835,  # relaxation rate (Hz)
            40,  # component weights
            32,
            28,
        ]
    )

    # Get a figure going
    kfigure()
    scale_figure(np.array([1.75, 1.50]))

    def errfun(params):
        """Least squares error function."""

        # Silence Spinach
        local_sys = dict(sys)
        local_sys['output'] = 'hush'
        local_sys['disable'] = ['hygiene', 'trajlevel']

        # Spin system
        local_sys['isotopes'] = ['79Br', '79Br', '79Br']

        # Chemical shift, ppm
        inter = {'zeeman': {'scalar': [params[0], params[0], params[0]]}}

        # Quadrupolar coupling
        inter['coupling'] = {'matrix': [[None, None, None], [None, None, None], [None, None, None]]}
        inter['coupling']['matrix'][0][0] = 1e3 * np.diag([params[1], params[2], -(params[1] + params[2])])
        inter['coupling']['matrix'][1][1] = 1e3 * np.diag([params[3], params[4], -(params[3] + params[4])])
        inter['coupling']['matrix'][2][2] = 1e3 * np.diag([params[5], params[6], -(params[5] + params[6])])

        # Basis set
        bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 1, 'projections': [+1]}

        # Relaxation theory
        inter['relaxation'] = ['t1_t2']
        inter['r1_rates'] = [params[7], params[7], params[7]]
        inter['r2_rates'] = [params[7], params[7], params[7]]
        inter['equilibrium'] = 'zero'
        inter['rlx_keep'] = 'diagonal'

        # Spinach housekeeping
        spin_system = create(local_sys, inter)
        spin_system = basis(spin_system, bas)

        # Experiment parameters
        local_par = dict(parameters)
        local_par['axis'] = [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]
        local_par['max_rank'] = 50
        local_par['grid'] = 'rep_2ang_200pts_oct'
        local_par['spins'] = ['79Br']
        local_par['decouple'] = []
        local_par['axis_units'] = 'Hz'
        local_par['invert_axis'] = 1
        local_par['rho0'] = (
            params[8] * state(spin_system, ['L+'], [0])
            + params[9] * state(spin_system, ['L+'], [1])
            + params[10] * state(spin_system, ['L+'], [2])
        )
        local_par['coil'] = state(spin_system, 'L+', '79Br')

        # Simulation
        fid = singlerot(spin_system, acquire, local_par, 'nmr')

        # Apodisation
        fid = apodisation(spin_system, fid, [['none']])

        # Fourier transform and scaling
        spec_theo = np.real(fftshift(fft(fid, local_par['zerofill'])))

        # Plotting
        plt.clf()
        plot_1d(spin_system, spec_expt, local_par, 'r.')
        plot_1d(spin_system, spec_theo, local_par, 'b-')

        # Display the parameters
        print(params)
        plt.draw()
        plt.pause(0.01)

        # Error functional
        err = np.linalg.norm(spec_expt - spec_theo, 2) ** 2
        return err

    # Run the optimisation
    best_fit = fmin(errfun, guess, maxiter=5000, maxfun=np.inf)

    # Plot and print the fitted parameters
    errfun(best_fit)

    plt.show()

    spinach_capture(spec_expt=spec_expt)


if __name__ == '__main__':
    kbr_mas_fitting()
