"""
Four-pulse DEER simulation for a three-electron system. Soft
pulses are simulated using the Fokker-Planck formalism.

Translated from soft_4_pulse_deer_3e.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import matplotlib.pyplot as plt
import numpy as np

from spintropy import basis, create, deer_4p_soft_diag, spinach_capture, state


def soft_4_pulse_deer_3e():
    """Four-pulse DEER simulation for a three-electron system with soft pulses."""

    # Magnet field
    sys = {}
    sys['magnet'] = 0.3451805

    # Isotopes
    sys['isotopes'] = ['E', 'E', 'E']

    # Zeeman interactions
    inter = {}
    inter['zeeman'] = {
        'eigs': [np.array([2.284, 2.123, 2.075]), np.array([2.035, 2.013, 1.975]), np.array([1.935, 1.895, 1.895])],
        'euler': [
            np.array([135, 90, 45]) * (np.pi / 180),
            np.array([30, 60, 120]) * (np.pi / 180),
            np.array([60, 40, 20]) * (np.pi / 180),
        ],
    }

    # Spin-orbit corrections
    # to the DD couplings
    sys['enable'] = ['sodd']

    # Coordinates (Angstrom)
    inter['coordinates'] = [np.array([0.00, 0.00, 0.00]), np.array([20.00, 0.00, 0.00]), np.array([0.00, 0.00, 20.00])]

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
    parameters['pulse_rnk'] = [2, 2, 2, 2]
    parameters['pulse_dur'] = [20e-9, 40e-9, 50e-9, 40e-9]
    parameters['pulse_phi'] = [np.pi / 2, np.pi / 2, np.pi / 2, np.pi / 2]
    parameters['pulse_pwr'] = 2 * np.pi * np.array([8e6, 8e6, 8e6, 8e6])
    parameters['pulse_frq'] = [9.720e9, 9.720e9, 10.255e9, 9.720e9]

    # DEER echo timing parameters
    parameters['p1_p2_gap'] = 0.5e-6
    parameters['p2_p4_gap'] = 1.5e-6
    parameters['p3_nsteps'] = 100
    parameters['echo_time'] = 120e-9
    parameters['echo_npts'] = 240

    # Simulation and plotting
    deer_4p_soft_diag(spin_system, parameters)

    # Read the drawn results back from the four figures
    # DIV: d586f9ddf1ed87bac190a2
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
    soft_4_pulse_deer_3e()
