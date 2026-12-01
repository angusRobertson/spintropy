"""
Gadolinium(III) DEER experiment. The calculation is done by brute-
force time propagation and powder averaging. Outermost ZFS transi-
tion is excited by the probe pulse and the central transition is
excited by the pump pulse. The pulses are assumed to be ideal.

Note: gadolinium spin echo is very sharp and difficult to catch in
      simulations because they do not include zero-field splitting
      distributions found in experimental systems.

Translated from hard_3_pulse_deer_gd_2.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    nurit.manukovsky@weizmann.ac.il
    daniella.goldfarb@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift
import scipy.sparse as sps

import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    basis,
    create,
    deer_3p_hard_deer,
    ft_axis,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    operator,
    pauli,
    powder,
    scale_figure,
    spinach_capture,
    state,
)


def hard_3_pulse_deer_gd_2():
    """Gadolinium(III) DEER experiment with outermost ZFS transition probe."""

    # Spin system properties
    sys = {}
    sys['magnet'] = 3.5
    sys['isotopes'] = ['E8', 'E8']
    inter = {}
    inter['zeeman'] = {'scalar': [2.002319, 2.002319]}
    inter['coupling'] = {'eigs': [[None, None], [None, None]], 'euler': [[None, None], [None, None]]}
    inter['coupling']['eigs'][0][0] = [1e9, 1e9, -2e9]
    inter['coupling']['euler'][0][0] = [0, np.pi / 9, 0]
    inter['coupling']['eigs'][1][1] = [1e9, 1e9, -2e9]
    inter['coupling']['euler'][1][1] = [0, 4 * np.pi / 9, 0]
    inter['coordinates'] = [[0, 0, 0], 30 * np.array([np.sin(np.radians(20)), 0, np.cos(np.radians(20))])]

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Probe pulse operator - bottom transition
    sigma = pauli(2)
    sigma_p = np.zeros((8, 8), dtype=complex)
    sigma_p[6:8, 6:8] = sigma['p'].toarray() if hasattr(sigma['p'], 'toarray') else sigma['p']
    Ep_prob = sps.kron(sps.csc_matrix(sigma_p), sps.eye(8), format='csc')

    # Pump pulse operator - central transition
    sigma = pauli(2)
    sigma_p = np.zeros((8, 8), dtype=complex)
    sigma_p[3:5, 3:5] = sigma['p'].toarray() if hasattr(sigma['p'], 'toarray') else sigma['p']
    Ep_pump = sps.kron(sps.eye(8), sps.csc_matrix(sigma_p), format='csc')

    # Sequence parameters
    parameters = {}
    parameters['rho0'] = state(spin_system, 'Lz', 'E8')
    parameters['ex_prob'] = (Ep_prob + Ep_prob.conj().T) / 2
    parameters['ex_pump'] = (Ep_pump + Ep_pump.conj().T) / 2
    parameters['coil_prob'] = state(spin_system, ['L+'], [0])
    parameters['coil_pump'] = state(spin_system, ['L+'], [1])
    parameters['spectrum_sweep'] = 5e10
    parameters['spectrum_nsteps'] = 1024
    parameters['ex_hard'] = operator(spin_system, 'Lx', 'electrons')
    parameters['spins'] = ['E8']
    parameters['stepsize'] = 2e-8
    parameters['nsteps'] = 100
    parameters['grid'] = 'rep_2ang_1600pts_sph'
    parameters['output'] = 'detailed'

    # Pulse sequence
    deer = powder(spin_system, deer_3p_hard_deer, parameters, 'deer')

    # Apodisation
    deer['hard_pulse_fid'] = apodisation(spin_system, deer['hard_pulse_fid'], [['exp', 6]])
    deer['pump_pulse_fid'] = apodisation(spin_system, deer['pump_pulse_fid'], [['exp', 6]])
    deer['prob_pulse_fid'] = apodisation(spin_system, deer['prob_pulse_fid'], [['exp', 6]])

    # Fourier transforms
    hard_pulse_spec = np.imag(fftshift(fft(deer['hard_pulse_fid'], 4 * parameters['spectrum_nsteps'])))
    pump_pulse_spec = np.imag(fftshift(fft(deer['prob_pulse_fid'], 4 * parameters['spectrum_nsteps'])))
    prob_pulse_spec = np.imag(fftshift(fft(deer['pump_pulse_fid'], 4 * parameters['spectrum_nsteps'])))
    freq_axis_hz = ft_axis(0, parameters['spectrum_sweep'], 4 * parameters['spectrum_nsteps'])

    # Plotting
    kfigure()
    scale_figure(np.array([1.0, 2.0]))
    time_axis = np.arange(parameters['nsteps'] + 1) * parameters['stepsize']

    plt.subplot(4, 1, 1)
    plt.plot(freq_axis_hz, hard_pulse_spec)
    kxlabel('Offset frequency, Hz')
    plt.gca().set_xmargin(0.0)
    kgrid()
    plt.title('frequency swept spectrum')

    plt.subplot(4, 1, 2)
    plt.plot(freq_axis_hz, pump_pulse_spec)
    kxlabel('Offset frequency, Hz')
    plt.gca().set_xmargin(0.0)
    kgrid()
    plt.title('excitation profile, probe spin')

    plt.subplot(4, 1, 3)
    plt.plot(freq_axis_hz, prob_pulse_spec)
    kxlabel('Offset frequency, Hz')
    plt.gca().set_xmargin(0.0)
    kgrid()
    plt.title('excitation profile, pump spin')

    plt.subplot(4, 1, 4)
    plt.plot(time_axis, -np.imag(deer['deer_trace']))
    kxlabel('time, seconds')
    plt.gca().set_xmargin(0.0)
    kgrid()
    ktitle('DEER trace')

    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        freq_axis_hz=freq_axis_hz,
        hard_pulse_spec=hard_pulse_spec,
        pump_pulse_spec=pump_pulse_spec,
        prob_pulse_spec=prob_pulse_spec,
        time_axis=time_axis,
        deer_deer_trace=deer['deer_trace'],
    )


if __name__ == '__main__':
    hard_3_pulse_deer_gd_2()
