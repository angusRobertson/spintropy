"""
Three-pulse DEER simulation for a three-electron system. Soft
pulses are simulated using the Fokker-Planck formalism.

Translated from soft_3_pulse_deer_3e.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import matplotlib.pyplot as plt
import numpy as np

from spintropy import basis, create, deer_3p_soft_diag, spinach_capture, state


def soft_3_pulse_deer_3e():
    """Three-pulse DEER simulation for a three-electron system with soft pulses."""

    # Magnet field
    sys = {}
    sys['magnet'] = 0.3451805

    # Isotopes
    sys['isotopes'] = ['E', 'E', 'E']

    # Zeeman interactions
    inter = {}
    inter['zeeman'] = {'eigs': [None, None, None], 'euler': [None, None, None]}
    inter['zeeman']['eigs'][0] = [2.284, 2.123, 2.075]
    inter['zeeman']['euler'][0] = [135 * (np.pi / 180), 90 * (np.pi / 180), 45 * (np.pi / 180)]
    inter['zeeman']['eigs'][1] = [2.035, 2.013, 1.975]
    inter['zeeman']['euler'][1] = [30 * (np.pi / 180), 60 * (np.pi / 180), 120 * (np.pi / 180)]
    inter['zeeman']['eigs'][2] = [1.935, 1.895, 1.895]
    inter['zeeman']['euler'][2] = [60 * (np.pi / 180), 40 * (np.pi / 180), 20 * (np.pi / 180)]

    # Spin-orbit corrections
    # to the DD couplings
    sys['enable'] = ['sodd']

    # Coordinates (Angstrom)
    inter['coordinates'] = [[0.00, 0.00, 0.00], [20.00, 0.00, 0.00], [0.00, 0.00, 20.00]]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Algorithmic options
    sys['disable'] = ['trajlevel']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['grid'] = 'rep_2ang_6400pts_sph'
    parameters['method'] = 'expm'
    parameters['verbose'] = 0

    # EPR parameters
    parameters['offset'] = -4e8
    parameters['sweep'] = 3e9
    parameters['npoints'] = 256
    parameters['zerofill'] = 2048
    parameters['axis_units'] = 'GHz-labframe'
    parameters['derivative'] = 0
    parameters['invert_axis'] = 1
    parameters['assumptions'] = 'deer'

    # DEER pulse parameters
    parameters['pulse_rnk'] = [2, 2, 2]
    parameters['pulse_dur'] = [20e-9, 50e-9, 40e-9]
    parameters['pulse_phi'] = [np.pi / 2, np.pi / 2, np.pi / 2]
    parameters['pulse_pwr'] = 2 * np.pi * np.array([8e6, 8e6, 8e6])
    parameters['pulse_frq'] = [9.720e9, 10.255e9, 9.720e9]

    # DEER echo timing parameters
    parameters['p1_p3_gap'] = 1e-6
    parameters['p2_nsteps'] = 100
    parameters['echo_time'] = 50e-9
    parameters['echo_npts'] = 100

    # Simulation and plotting
    deer_3p_soft_diag(spin_system, parameters)

    # Read the drawn results back from the four figures
    # DIV: 97132732a41c74fec964c5
    spectra_figure, _, echoes_figure, traces_figure = (plt.figure(number) for number in plt.get_fignums()[-4:])
    spectrum_a, spectrum_b, spectrum_c, spectrum_d = (axes.lines[0].get_ydata() for axes in spectra_figure.axes)
    deer_echoes_1 = echoes_figure.axes[0].lines[0].get_ydata()
    deer_traces_1 = traces_figure.axes[0].lines[0].get_ydata()

    # Record the outputs for parity comparison
    spinach_capture(
        spectrum_a=spectrum_a,
        spectrum_b=spectrum_b,
        spectrum_c=spectrum_c,
        spectrum_d=spectrum_d,
        deer_echoes_1=deer_echoes_1,
        deer_traces_1=deer_traces_1,
    )


if __name__ == '__main__':
    soft_3_pulse_deer_3e()
