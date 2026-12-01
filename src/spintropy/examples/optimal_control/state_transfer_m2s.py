"""
A transfer of coherence from longitudinal magnetization into a
two-spin singlet state in allyl pyruvate with a distribution of
B1 powers and transmitter offsets. XX and YY components of the
singlet dephase rapidly in this system, and are therefore dropped
from the target state specification.

Translated from state_transfer_m2s.m

Calculation time: many hours.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.acharya@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import (
    allyl_pyruvate,
    apodisation,
    assume,
    basis,
    create,
    fmaxnewton,
    frqoffset,
    grape_xy,
    hamiltonian,
    homospoil,
    hp_acquire,
    idxof,
    kfigure,
    liquid,
    num2str,
    operator,
    optimcon,
    plot_1d,
    scale_figure,
    shaped_pulse_xy,
    spinach_capture,
    state,
)


def state_transfer_m2s():
    """LBFGS-GRAPE magnetisation-to-singlet transfer in allyl pyruvate."""

    # Get the spin system
    sys, inter = allyl_pyruvate(['1H'])

    # Kill the methyl group
    sys['isotopes'] = sys['isotopes'][0:5]
    sys['labels'] = sys['labels'][0:5]
    inter['zeeman']['scalar'] = inter['zeeman']['scalar'][0:5]
    inter['zeeman']['matrix'] = inter['zeeman']['matrix'][0:5]
    inter['coordinates'] = inter['coordinates'][0:5]
    inter['coupling']['scalar'] = [row[0:5] for row in inter['coupling']['scalar'][0:5]]

    # Magnetic field (500.13 MHz)
    sys['magnet'] = 11.7464

    # Formalism and basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up and normalise the initial state
    rho_init = state(spin_system, 'Lz', 'all')

    # Set up and normalise target state
    rho_targ = -state(spin_system, ['Lz', 'Lz'], [idxof(sys, 'Hb'), idxof(sys, 'Hc')])

    # Get the control operators
    LxH = operator(spin_system, 'Lx', '1H')
    LyH = operator(spin_system, 'Ly', '1H')

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Transmitter offset
    parameters = {'spins': ['1H'], 'offset': 2670}
    H = frqoffset(spin_system, H, parameters)

    # Offset distribution generator
    Hz = operator(spin_system, 'Lz', '1H')

    # Define control parameters
    control = {}
    control['isotopes'] = ['1H']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [LxH, LyH]

    # Offset operator and offset distribution
    control['off_ops'] = [Hz]
    control['offsets'] = [np.linspace(-10, 10, 5)]

    # Starting and destination states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Pulse power ensemble and slice durations
    control['pwr_levels'] = 2 * np.pi * np.array([480, 490, 500, 510, 520])
    control['pulse_dt'] = 1e-3 * np.ones(300)

    # Penalties, optimisation method and termination condition
    control['penalties'] = ['NS', 'SNS']
    control['p_weights'] = [1, 10]
    control['method'] = 'lbfgs'
    control['max_iter'] = 3000

    # Plots during optimisation
    control['plotting'] = [
        'correlation_order',
        'coherence_order',
        'xy_controls',
        'local_each_spin',
        'amp_controls',
        'spectrogram',
    ]

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess - smack all spins
    time_axis = np.cumsum(control['pulse_dt'])
    pulse = 0.05 * np.vstack([np.cos(2 * np.pi * 300 * time_axis), np.ones_like(time_axis) / 2])

    # Run the optimisation, get normalised pulse
    pulse, _ = fmaxnewton(spin_system, grape_xy, pulse)

    ## Simple pulse-acquire

    # Parameters
    parameters['rho0'] = rho_init
    parameters['coil'] = state(spin_system, 'L+', 'all')
    parameters['pulse_op'] = operator(spin_system, 'Ly', 'all')
    parameters['pulse_angle'] = np.pi / 4
    parameters['sweep'] = 1000
    parameters['npoints'] = 2048
    parameters['zerofill'] = 4096
    parameters['axis_units'] = 'Hz'

    # Simulation
    fid = liquid(spin_system, hp_acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    fig = kfigure()
    scale_figure(np.array([2.5, 0.75]))
    ax1, ax2 = fig.subplots(1, 2)
    plt.sca(ax1)
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.gca().set_xmargin(0.0)
    plt.ylim([-40, 40])

    ## Optimal control pulse

    # Apply power level scaling
    pulse = np.mean(control['pwr_levels']) * pulse
    pulse = [pulse[0, :], pulse[1, :]]

    # Run a test simulation using the optimal pulse
    print('running test simulation...')
    rho, _, _ = shaped_pulse_xy(spin_system, H, control['operators'], pulse, control['pulse_dt'], rho_init, 'expv-pwc')
    rho = homospoil(spin_system, rho, 'destroy')
    fidelity = np.real(rho_targ.conj().T @ rho).item()
    print(f'Re[<target|rho(T)>] = {num2str(fidelity)}')

    # New initial condition
    parameters['rho0'] = rho

    # Simulation
    fid = liquid(spin_system, hp_acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    plt.sca(ax2)
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.gca().set_xmargin(0.0)
    plt.ylim([-40, 40])
    plt.show()

    spinach_capture(spectrum=spectrum, fidelity=fidelity)


if __name__ == '__main__':
    state_transfer_m2s()
