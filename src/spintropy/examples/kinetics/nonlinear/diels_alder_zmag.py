"""
Time-domain Z magnetisation dynamics in the Diels-Alder cycloaddition
of acetylene to butadiene, demonstrating the non-linear kinetics module.

Translated from diels_alder_zmag.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.acharya@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import Akima1DInterpolator
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    basis,
    create,
    cst_display,
    g2spinach,
    gparse,
    iserstep,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    levelpop,
    merge_inp,
    react_gen,
    report,
    scale_figure,
    spinach_capture,
    state,
    step,
)
from spintropy.kernel.backend import to_cpu


def diels_alder_zmag():
    """Z magnetisation dynamics during Diels-Alder cycloaddition."""

    # DFT import options
    options = {'min_j': 2.0, 'style': 'harmonics'}

    # Load and display acetylene (substance A)
    props_a = gparse(demodata_path('gaussian', 'acetylene.out'))
    sys_a, inter_a = g2spinach(props_a, [['H', '1H']], np.array([31.8]), options)
    kfigure()
    scale_figure(np.array([1.0, 1.0]))
    ax_c = plt.subplot(1, 2, 1, projection='3d')
    cst_display(props_a, ['C'], 0.005, None, options, ax_c)
    ax_c.view_init(elev=45, azim=-45)
    ktitle('$^{13}$C CST')
    ax_h = plt.subplot(1, 2, 2, projection='3d')
    cst_display(props_a, ['H'], 0.05, None, options, ax_h)
    ax_h.view_init(elev=45, azim=-45)
    ktitle('$^{1}$H CST')
    plt.draw()

    # Load and display butadiene (substance B)
    props_b = gparse(demodata_path('gaussian', 'butadiene.out'))
    sys_b, inter_b = g2spinach(props_b, [['H', '1H']], np.array([31.8]), options)
    kfigure()
    scale_figure(np.array([1.5, 1.0]))
    ax_c = plt.subplot(1, 2, 1, projection='3d')
    cst_display(props_b, ['C'], 0.01, None, options, ax_c)
    ax_c.view_init(elev=45, azim=-45)
    ktitle('$^{13}$C CST')
    ax_h = plt.subplot(1, 2, 2, projection='3d')
    cst_display(props_b, ['H'], 0.1, None, options, ax_h)
    ax_h.view_init(elev=45, azim=-45)
    ktitle('$^{1}$H CST')
    plt.draw()

    # Load and display cyclohexadiene (substance C)
    props_c = gparse(demodata_path('gaussian', 'cyclohexadiene.out'))
    sys_c, inter_c = g2spinach(props_c, [['H', '1H']], np.array([31.8]), options)
    kfigure()
    scale_figure(np.array([1.5, 1.0]))
    ax_c = plt.subplot(1, 2, 1, projection='3d')
    cst_display(props_c, ['C'], 0.01, None, options, ax_c)
    ax_c.view_init(elev=45, azim=-45)
    ktitle('$^{13}$C CST')
    ax_h = plt.subplot(1, 2, 2, projection='3d')
    cst_display(props_c, ['H'], 0.1, None, options, ax_h)
    ax_h.view_init(elev=45, azim=-45)
    ktitle('$^{1}$H CST')
    plt.draw()

    # Add natural abundance ethanol (substance D)
    sys_d = {'isotopes': ['1H', '1H', '1H', '1H', '1H', '1H']}
    inter_d = {
        'zeeman': {
            'matrix': [
                1.26 * np.eye(3),
                1.26 * np.eye(3),
                1.26 * np.eye(3),
                3.69 * np.eye(3),
                3.69 * np.eye(3),
                2.61 * np.eye(3),
            ]
        },
        'coordinates': [None, None, None, None, None, None],
        'coupling': {'scalar': np.zeros((6, 6)).tolist()},
    }
    # Ethanol J-couplings
    scalar_d = np.zeros((6, 6))
    scalar_d[0, [3, 4]] = 7.0
    scalar_d[1, [3, 4]] = 7.0
    scalar_d[2, [3, 4]] = 7.0
    inter_d['coupling']['scalar'] = scalar_d.tolist()

    # Merge the spin systems
    sys, inter = merge_inp([sys_a, sys_b, sys_c, sys_d], [inter_a, inter_b, inter_c, inter_d])

    # Magnet field
    sys['magnet'] = 14.1

    # Chemical parts and unit concentrations
    inter['chem'] = {
        'parts': [list(range(0, 2)), list(range(2, 8)), list(range(8, 16)), list(range(16, 22))],
        'concs': [1, 1, 1, 1],
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Initial concentrations, mol/L
    A0 = 1e-2
    B0 = 2e-2
    C0 = 0
    D0 = 0.1

    # 2nd order rate constant, mol/(L*s)
    k = 25.0

    # 2nd order reaction generator
    def K(t, x):
        return 1j * np.array([[-k * x[1], 0, 0, 0], [0, -k * x[0], 0, 0], [0, k * x[0], 0, 0], [0, 0, 0, 0]])

    # Time grid (ten seconds)
    nsteps = 100
    tmax = 10.0
    dt = tmax / nsteps
    time_axis = np.linspace(0, tmax, nsteps + 1)

    # Preallocate trajectory
    x = np.zeros((4, nsteps + 1))

    # Define initial concentrations
    x[:, 0] = [A0, B0, C0, D0]

    # Run Lie group solver
    # DIV: 423ee2f9b96c19053f1d52
    for n in range(nsteps):
        # DIV: f6924625ccbc3db60e27d4
        x[:, n + 1] = to_cpu(iserstep(spin_system, [K, n * dt, 'LG4'], x[:, n], dt))

    # Interpolate concentrations as functions of time
    A = Akima1DInterpolator(time_axis, x[0, :], method='makima')
    B = Akima1DInterpolator(time_axis, x[1, :], method='makima')
    C = Akima1DInterpolator(time_axis, x[2, :], method='makima')

    # Plot chemical kinetics, excluding ethanol
    kfigure()
    for idx in range(3):
        plt.plot(time_axis, np.real(x[idx, :]))
    plt.xlim([time_axis[0], time_axis[-1]])
    kgrid()
    kxlabel('time, seconds')
    kylabel('concentration, mol/L')
    klegend(['acetylene', 'butadiene', 'cyclohexadiene'], loc='best')
    scale_figure(np.array([1.00, 0.75]))
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.draw()

    # Build kinetics generators
    reaction = {
        # Which substances are reactants and which are products
        'reactants': [0, 1],
        'products': 2,
        # Which spin on the left hand side of the reaction arrow goes into which spin on the right hand side
        'matching': np.array(
            [
                [0, 8],
                [1, 11],
                [2, 14],
                [3, 15],
                [4, 9],
                [5, 10],
                [6, 13],
                [7, 12],
            ]
        ),
    }
    G = react_gen(spin_system, reaction)

    # Get concentration-weighted initial condition, no solvent
    eta = (
        A(0) * state(spin_system, 'Lz', spin_system['chem']['parts'][0])
        + B(0) * state(spin_system, 'Lz', spin_system['chem']['parts'][1])
        + C(0) * state(spin_system, 'Lz', spin_system['chem']['parts'][2])
    )
    _, P, _ = levelpop('1H', sys['magnet'], 300)
    eta = (0.5 * P[0] - 0.5 * P[1]) * eta

    # Preallocate the trajectory and get it started
    traj = np.zeros((eta.shape[0], nsteps + 1), dtype=complex)
    traj[:, [0]] = eta.toarray()

    # Run the evolution loop
    for n in range(nsteps):
        # Keep the user informed
        report(spin_system, f'time step {n + 1}/{nsteps}')

        # Build the left interval edge composite evolution generator
        F_L = (
            # Reaction from substance A
            1j * k * G[0] * B(time_axis[n])
            # Reaction from substance B
            + 1j * k * A(time_axis[n]) * G[1]
        )

        # Build the right interval edge composite evolution generator
        F_R = (
            # Reaction from substance A
            1j * k * G[0] * B(time_axis[n + 1])
            # Reaction from substance B
            + 1j * k * A(time_axis[n + 1]) * G[1]
        )

        # Take the time step using the two-point Lie quadrature
        # DIV: f07a418963d91132f2fb1b
        traj[:, n + 1] = to_cpu(step(spin_system, [F_L, F_R], traj[:, n], dt))

    # Look at spins in reactants and product
    coil_a = state(spin_system, ['Lz'], [0])
    coil_b = state(spin_system, ['Lz'], [2])
    coil_c = state(spin_system, ['Lz'], [8])

    kfigure()
    plt.plot(time_axis, np.real(coil_a.conj().T @ traj).flatten())
    plt.plot(time_axis, np.real(coil_b.conj().T @ traj).flatten())
    plt.plot(time_axis, np.real(coil_c.conj().T @ traj).flatten())
    plt.xlim([time_axis[0], time_axis[-1]])
    kgrid()
    kxlabel('time, seconds')
    kylabel('conc.-weighted exp. value, 300K')
    klegend(
        [r'Acetylene $\hat L_{\rm{Z}}$', r'Butadiene $\hat L_{\rm{Z}}$', r'Cyclohexadiene $\hat L_{\rm{Z}}$'],
        loc='best',
    )
    scale_figure(np.array([1.00, 0.75]))
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.show()

    spinach_capture(time_axis=time_axis, traj=traj, x=x)


if __name__ == '__main__':
    diels_alder_zmag()
