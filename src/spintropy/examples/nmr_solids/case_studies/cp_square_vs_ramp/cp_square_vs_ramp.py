"""
1H-15N cross-polarisation experiment in the doubly rotating
frame using (a) fixed amplitude CP; (b) linearly ramped CP;
(c) tangent-ramped CP. Static powder simulation demonstra-
ting the advantages of ramped cross-polarisation. For fur-
ther information, see:

        https://doi.org/10.1016/0009-2614(94)00470-6

Translated from cp_square_vs_ramp.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    cp_contact_hard,
    create,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    operator,
    powder,
    scale_figure,
    spinach_capture,
    state,
)


@add_citation('Hediger1994', 'Adiabatic Hartmann-Hahn cross polarization')
def cp_square_vs_ramp():
    """Comparison of fixed, linear-ramp, and tangent-ramp CP."""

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

    # Common experiment parameters
    parameters = {
        'time_steps': 2e-6 * np.ones(500),
        'irr_opers': [operator(spin_system, 'Ly', '1H'), operator(spin_system, 'Lx', '15N')],
        'exc_opers': [operator(spin_system, 'Lx', '1H')],
        'coil': state(spin_system, 'Lx', '15N'),
        'grid': 'rep_2ang_6400pts_sph',
        'needs': ['aniso_eq'],
        'spins': ['15N'],
    }

    # Simulate fixed amplitude CP
    irr_powers_a = np.vstack([5e4 * np.ones(500), 5e4 * np.ones(500)])
    parameters['irr_powers'] = irr_powers_a
    fid_a = powder(spin_system, cp_contact_hard, parameters, 'nmr')

    # Simulate linearly ramped amplitude CP
    ramp_up = np.linspace(0, 1, 500)
    ramp_down = ramp_up[::-1]
    irr_powers_b = np.vstack([5e4 * ramp_down, 5e4 * ramp_up])
    parameters['irr_powers'] = irr_powers_b
    fid_b = powder(spin_system, cp_contact_hard, parameters, 'nmr')

    # Simulate tangent ramped amplitude CP
    ramp_up = np.tan(np.linspace(-1.4, 1.4, 500))
    ramp_up = ramp_up - np.min(ramp_up)
    ramp_up = ramp_up / np.max(ramp_up)
    ramp_down = ramp_up[::-1]
    irr_powers_c = np.vstack([5e4 * ramp_down, 5e4 * ramp_up])
    parameters['irr_powers'] = irr_powers_c
    fid_c = powder(spin_system, cp_contact_hard, parameters, 'nmr')

    # Plotting
    fig = kfigure()
    ax1, ax2 = fig.subplots(1, 2)
    scale_figure(np.array([1.5, 0.75]))
    time_axis = np.concatenate([[0], np.cumsum(parameters['time_steps'])])

    # Plot waveforms
    all_powers = np.vstack([irr_powers_a, irr_powers_b, irr_powers_c])
    for row in all_powers:
        ax1.plot(time_axis[1:], row)
    ax1.set_xlim([time_axis[1], time_axis[-1]])
    kgrid(ax1)
    kxlabel('time, seconds', ax=ax1)
    kylabel('nutation frequency, Hz', ax=ax1)
    ax1.set_ylim([-5e4, 6e4])
    klegend(
        ['constant ampl.', 'constant ampl.', 'linear ramp', 'linear ramp', 'tangent ramp', 'tangent ramp'],
        ax=ax1,
        loc='best',
    )

    # Plot trajectories
    ax2.plot(time_axis, np.real(fid_a))
    ax2.plot(time_axis, np.real(fid_b))
    ax2.plot(time_axis, np.real(fid_c))
    ax2.set_xlim([time_axis[0], time_axis[-1]])
    kgrid(ax2)
    kxlabel('time, seconds', ax=ax2)
    kylabel(r'$S_{\rm{X}}$ expectation value on $^{15}$N', ax=ax2)
    klegend(['constant ampl.', 'linear ramp', 'tangent ramp'], ax=ax2, loc='best')

    plt.show()

    spinach_capture(time_axis=time_axis, fid_a=fid_a, fid_b=fid_b, fid_c=fid_c)


if __name__ == '__main__':
    cp_square_vs_ramp()
