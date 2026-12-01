"""
1H-15N cross-polarisation experiment in the doubly rotating
frame using (a) tangent-ramped adiabatic CP; (b) numerically
optimised (GRAPE method) shortcut to adiabaticity.

Translated from cp_adiabatic_vs_optimcon.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    cp_contact_hard,
    create,
    drifts,
    fmaxnewton,
    grape_xy,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    operator,
    optimcon,
    powder,
    scale_figure,
    spinach_capture,
    state,
)


def cp_adiabatic_vs_optimcon():
    """Tangent-ramp CP vs GRAPE-optimised shortcut to adiabaticity."""

    # System specification
    sys = {'magnet': 9.394, 'isotopes': ['15N', '1H']}

    # Interactions
    inter = {
        'zeeman': {'scalar': [0.00, 0.00]},
        'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 1.05])],
        'temperature': 298,
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    ## Tangent ramp CP simulation

    # Common experiment parameters
    parameters = {
        'time_steps': 2e-6 * np.ones(500),
        'irr_opers': [operator(spin_system, 'Ly', '1H'), operator(spin_system, 'Lx', '15N')],
        'exc_opers': [operator(spin_system, 'Lx', '1H')],
        'coil': state(spin_system, 'Lx', '15N'),
        'grid': 'rep_2ang_200pts_sph',
        'needs': ['aniso_eq'],
        'spins': ['15N'],
    }

    # Simulate tangent ramped amplitude CP
    ramp_up = np.tan(np.linspace(-1.4, 1.4, 500))
    ramp_up = ramp_up - np.min(ramp_up)
    ramp_up = ramp_up / np.max(ramp_up)
    ramp_down = ramp_up[::-1]
    irr_powers_a = np.vstack([5e4 * ramp_down, 5e4 * ramp_up])
    parameters['irr_powers'] = irr_powers_a
    fid_a = powder(spin_system, cp_contact_hard, parameters, 'nmr')

    # Plotting - waveform
    fig = kfigure()
    axes = fig.subplots(2, 2)
    scale_figure(np.array([1.5, 1.5]))
    time_axis = np.concatenate([[0], np.cumsum(parameters['time_steps'])])

    axes[0, 0].plot(time_axis[1:], irr_powers_a.T)
    axes[0, 0].set_xlim([time_axis[1], time_axis[-1]])
    kgrid(axes[0, 0])
    kxlabel('time, seconds', ax=axes[0, 0])
    kylabel('nutation frequency, Hz', ax=axes[0, 0])
    axes[0, 0].set_ylim([-2e4, 6e4])
    klegend([r'Tangent ramp $^{1}$H', r'Tangent ramp $^{15}$N'], ax=axes[0, 0], loc='best')

    # Plotting - trajectory
    axes[1, 1].plot(time_axis, np.real(fid_a), label='Adiabatic, tan ramp')
    kylabel(r'$S_{\rm{X}}$ expectation value on $^{15}$N', ax=axes[1, 1])
    axes[1, 1].set_xlim([time_axis[0], time_axis[-1]])
    kgrid(axes[1, 1])
    kxlabel('time, seconds', ax=axes[1, 1])

    ## GRAPE optimisation with the same timing

    # Drift Hamiltonians for every system in the powder
    control = {}
    control['isotopes'] = ['1H', '15N']
    control['channels'] = [1, 2]
    control['drifts'], _ = drifts(spin_system, powder, parameters, 'qnmr')

    # Initial state: Ly on 1H
    rho_init = state(spin_system, 'Ly', '1H')
    rho_init = rho_init / spnorm(rho_init)
    control['rho_init'] = [rho_init]

    # Target state: Lx on 15N
    rho_targ = state(spin_system, 'Lx', '15N')
    rho_targ = rho_targ / spnorm(rho_targ)
    control['rho_targ'] = [rho_targ]

    # Control operators
    LyH = operator(spin_system, 'Ly', '1H')
    LxN = operator(spin_system, 'Lx', '15N')
    control['operators'] = [LyH, LxN]

    # Other GRAPE settings: pulse power (rad/s) and slice durations
    control['pwr_levels'] = 2 * np.pi * 5e4
    control['pulse_dt'] = parameters['time_steps']

    # Penalty and penalty weight
    control['penalties'] = ['SNS']
    control['p_weights'] = 100

    # Optimisation method and iteration limit
    control['method'] = 'lbfgs'
    control['max_iter'] = 30

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess from above
    guess = np.vstack([ramp_down, ramp_up])

    # Run the optimisation
    pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Simulate GRAPE CP
    parameters['irr_powers'] = 5e4 * pulse
    fid_b = powder(spin_system, cp_contact_hard, parameters, 'nmr')

    # Plotting
    irr_powers_b = 5e4 * pulse
    axes[0, 1].plot(time_axis[1:], irr_powers_b.T)
    axes[0, 1].set_xlim([time_axis[1], time_axis[-1]])
    kgrid(axes[0, 1])
    kxlabel('time, seconds', ax=axes[0, 1])
    kylabel('nutation frequency, Hz', ax=axes[0, 1])
    axes[0, 1].set_ylim([-2e4, 6e4])
    klegend([r'GRAPE (same time) $^{1}$H', r'GRAPE (same time) $^{15}$N'], ax=axes[0, 1], loc='best')
    axes[1, 1].plot(time_axis, np.real(fid_b), label='GRAPE, same time')

    ## GRAPE optimisation with a half of the time

    # Update the slice durations
    parameters['time_steps'] = parameters['time_steps'] / 2
    control['pulse_dt'] = parameters['time_steps']

    # Re-run the housekeeping
    spin_system = optimcon(spin_system, control)

    # Re-run the optimisation
    pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Simulate GRAPE CP
    parameters['irr_powers'] = 5e4 * pulse
    fid_c = powder(spin_system, cp_contact_hard, parameters, 'nmr')

    # Plotting
    irr_powers_c = 5e4 * pulse
    time_axis = np.concatenate([[0], np.cumsum(control['pulse_dt'])])
    axes[1, 0].plot(time_axis[1:], irr_powers_c.T)
    axes[1, 0].set_xmargin(0.0)
    kgrid(axes[1, 0])
    kxlabel('time, seconds', ax=axes[1, 0])
    kylabel('nutation frequency, Hz', ax=axes[1, 0])
    axes[1, 0].set_xlim([0, 1e-3])
    axes[1, 0].set_ylim([-2e4, 6e4])
    klegend([r'GRAPE (half time) $^{1}$H', r'GRAPE (half time) $^{15}$N'], ax=axes[1, 0], loc='best')
    axes[1, 1].plot(time_axis, np.real(fid_c), label='GRAPE, half time')
    klegend(ax=axes[1, 1], loc='best')

    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        time_axis=time_axis,
        irr_powers_a=irr_powers_a,
        fid_a=fid_a,
        irr_powers_b=irr_powers_b,
        fid_b=fid_b,
        irr_powers_c=irr_powers_c,
        fid_c=fid_c,
    )


if __name__ == '__main__':
    cp_adiabatic_vs_optimcon()
