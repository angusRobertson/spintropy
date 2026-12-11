"""
Optimal control optimisation for a pulse that is designed to set
deuterium magnetisation in a -CD3 group of alanine up for perfect
rephasing 100 microseconds after the pulse is finished.

The system is a powder (100 orientations) with a B1 distribution
(from 46 to 54 kHz per channel) and transmitter offset error
within 1 kHz of the chemical shift.

Goodwin's very efficient version of the GRAPE Hessian algorithm
is used because propagator dimensions are small; it yields a
sophisticated kind of spin echo.

Translated from static_powder_control.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    u.rasulov@soton.ac.uk
    marina.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import (
    create,
    basis,
    state,
    operator,
    anas2mat,
    optimcon,
    fmaxnewton,
    grape_xy,
    drifts,
    powder,
    parfor,
    apodisation,
    kfigure,
    klegend,
    kxlabel,
)
from spintropy.examples.optimal_control.drift_member_echo import drift_member_echo


def static_powder_control():
    """Goodwin GRAPE for deuterium pre-phasing pulse in a static powder."""

    # 600 MHz magnet
    sys = {'magnet': 14.1}

    # Isotopes
    sys['isotopes'] = ['2H']

    # Alanine CD3 NQI parameters
    inter = {'coupling': {'matrix': [[None]]}}
    inter['coupling']['matrix'][0][0] = anas2mat(0, 40e3, 0, 0, 0, 0)

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Powder context parameters
    parameters = {}
    parameters['spins'] = ['2H']
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['rframes'] = [['2H', 2]]
    parameters['verbose'] = 0

    # Drift Liouvillians for the ensemble
    control = {}
    control['drifts'], _ = drifts(spin_system, powder, parameters, 'labframe')

    # Set up and normalise the initial state
    rho_init = state(spin_system, 'Lz', '2H')
    rho_init = rho_init / spnorm(rho_init)

    # Set up and normalise the target state
    rho_targ = state(spin_system, 'Lx', '2H')
    rho_targ = rho_targ / spnorm(rho_targ)

    # Get deuterium control operators
    Dx = operator(spin_system, 'Lx', '2H')
    Dy = operator(spin_system, 'Ly', '2H')

    # Get deuterium offset operator
    Dz = operator(spin_system, 'Lz', '2H')

    # Define control parameters
    control['isotopes'] = ['2H']
    control['channels'] = [1, 1]
    control['operators'] = [Dx, Dy]

    # Starting and destination states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Power distribution, offset operator and offset distribution
    control['pwr_levels'] = 2 * np.pi * np.array([46, 48, 50, 52, 54]) * 1e3
    control['off_ops'] = [Dz]
    control['offsets'] = [np.linspace(-1e3, 1e3, 5)]

    # Slice duration grid, optimisation method and maximum iterations
    control['pulse_dt'] = 2e-6 * np.ones(100)
    control['method'] = 'goodwin'
    control['max_iter'] = 100

    # Dead time and penalties
    control['dead_time'] = 100e-6
    control['penalties'] = ['NS', 'SNS']
    control['p_weights'] = [0.1, 10]

    # Plotting options
    control['plotting'] = ['xy_controls', 'robustness', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Waveform guess
    guess = np.random.randn(2, 100) / 10

    # Run the optimisation
    pulse_profile, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Get Cartesian components of the pulse
    CLx = np.mean(control['pwr_levels']) * pulse_profile[0, :]
    CLy = np.mean(control['pwr_levels']) * pulse_profile[1, :]

    # The spin system of the test calculation, less the ensemble that optimcon() froze for the optimiser
    # DIV: 57173920f38ba2b53216e9
    loop_system = dict(spin_system)
    loop_system['control'] = {
        name: field
        for name, field in spin_system['control'].items()
        if name not in ('catalog', 'worker_cases', 'invariants', 'drift_slices')
    }

    # Run a test calculation
    fid_optim = np.zeros(500, dtype=complex)
    fid_ideal = np.zeros(500, dtype=complex)
    # DIV: 57173920f38ba2b53216e9
    fid_optim, fid_ideal = parfor(
        drift_member_echo,
        control['drifts'],
        (loop_system, {'pulse_dt': control['pulse_dt']}, Dx, Dy, CLx, CLy, rho_init, rho_targ),
        # KEEP: b2750be523daf78fd5ba70
        reduction=lambda accumulator, item: (accumulator[0] + item[0], accumulator[1] + item[1]),
        initial=(fid_optim, fid_ideal),
    )

    # Plot the echo
    fig = kfigure()
    ax1, ax2 = fig.subplots(1, 2)
    time_axis = np.linspace(0, 250, 500)
    ax1.plot(time_axis, np.real(fid_optim))
    kxlabel(r'time after pulse, $\mu$s', ax=ax1)
    ax1.grid(True)
    ax1.set_xlim([time_axis[0], time_axis[-1]])

    # The OC echo and the ideal FID
    fid_optim_tail = fid_optim[200:]
    fid_ideal_head = fid_ideal[0:300]
    fid_optim_tail = apodisation(spin_system, fid_optim_tail, [['exp', 5]])
    fid_ideal_head = apodisation(spin_system, fid_ideal_head, [['exp', 5]])
    spec_optim = np.real(fftshift(fft(fid_optim_tail)))
    spec_ideal = np.real(fftshift(fft(fid_ideal_head)))

    # Plot Fourier transform comparison
    freq_axis = np.linspace(-1 / 0.5e-6, 1 / 0.5e-6, 300) / 2000
    ax2.grid(True)
    ax2.set_xmargin(0.0)
    ax2.set_ymargin(0.0)
    ax2.plot(freq_axis, spec_optim / np.max(spec_optim), label='half-echo fft')
    ax2.plot(freq_axis, spec_ideal / np.max(spec_ideal), label='ideal fid fft')
    klegend(ax=ax2)
    ax2.set_xlim([-200, 200])
    kxlabel('frequency, kHz', ax=ax2)
    plt.show()


if __name__ == '__main__':
    static_powder_control()
