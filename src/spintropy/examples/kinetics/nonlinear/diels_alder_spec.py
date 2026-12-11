"""
Repeated pulse-acquire experiment during the Diels-Alder cyclo-
addition of acetylene to butadiene, demonstrating the non-linear
kinetics module.

Translated from diels_alder_spec.m

Calculation time: hours, GPU is hard-coded.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.acharya@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
from scipy.interpolate import Akima1DInterpolator
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    apodisation,
    assume,
    axis_1d,
    basis,
    create,
    cst_display,
    frqoffset,
    g2spinach,
    gparse,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    kzlabel,
    levelpop,
    merge_inp,
    operator,
    parfor,
    react_gen,
    relaxation,
    report,
    scale_figure,
    spinach_capture,
    state,
    step,
)
from spintropy.examples.kinetics.nonlinear.diels_alder_fid import diels_alder_fid
from spintropy.kernel.backend import to_cpu


def diels_alder_spec():
    """Repeated pulse-acquire during Diels-Alder cycloaddition."""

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

    # Greedy parallelisation and GPU arithmetic
    # DIV: 439970de5e162d1a45e3af
    sys['enable'] = ['greedy', 'gpu']

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield', 't1_t2']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [
        1e-12,  # Acetylene
        20e-12,  # Butadiene
        50e-12,  # Cyclohexadiene
        5e-12,  # Ethanol
    ]
    inter['r1_rates'] = [0] * 22
    inter['r2_rates'] = [0] * 22
    # Solvent relaxation rates
    inter['r1_rates'][16:22] = [0.5] * 6
    inter['r2_rates'][16:22] = [0.5] * 6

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

    # Reaction rate constant, mol/(L*s)
    rrc = 25.0

    # 2nd order reaction generator
    def K(t, x):
        return 1j * np.array([[-rrc * x[1], 0, 0, 0], [0, -rrc * x[0], 0, 0], [0, rrc * x[0], 0, 0], [0, 0, 0, 0]])

    # Kinetic time grid, 10 seconds
    chem_nsteps = 100
    chem_tmax = 10
    chem_dt = chem_tmax / chem_nsteps
    chem_time_grid = np.linspace(0, chem_tmax, chem_nsteps + 1)

    # Preallocate concentration trajectory
    conc_traj = np.zeros((4, chem_nsteps + 1))

    # Initial concentrations, mol/L
    conc_traj[:, 0] = [1e-2, 2e-2, 0.0, 17.1]

    # Stage 1: concentration dynamics
    # DIV: 46bb090e0f21d7f7a2ec58
    for n in range(chem_nsteps):
        conc_traj[:, n + 1] = to_cpu(step(spin_system, [K, n * chem_dt, 'LG4'], conc_traj[:, n], chem_dt))

    # Plot concentrations, excluding solvent
    kfigure()
    scale_figure(np.array([1.00, 0.75]))
    for idx in range(3):
        plt.plot(chem_time_grid, np.real(conc_traj[idx, :]))
    plt.xlim([chem_time_grid[0], chem_time_grid[-1]])
    plt.gca().set_ymargin(0.07)
    kgrid()
    kxlabel('time, seconds')
    kylabel('concentration, mol/L')
    klegend(['acetylene', 'butadiene', 'cyclohexadiene'], loc='best')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.draw()

    # Interpolate concentrations as functions of time
    A = Akima1DInterpolator(chem_time_grid, conc_traj[0, :], method='makima')
    B = Akima1DInterpolator(chem_time_grid, conc_traj[1, :], method='makima')
    C = Akima1DInterpolator(chem_time_grid, conc_traj[2, :], method='makima')

    # Build chemical reaction generators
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
    chem_traj = np.zeros((eta.shape[0], chem_nsteps + 1), dtype=complex)
    chem_traj[:, [0]] = eta.toarray()

    # Run chemistry
    for n in range(chem_nsteps):
        # Keep the user informed
        report(spin_system, f'chemistry time step {n + 1}/{chem_nsteps}')

        # Build the left interval edge composite evolution generator
        F_L = (
            # Reaction from substance A
            1j * rrc * B(chem_time_grid[n]) * G[0]
            # Reaction from substance B
            + 1j * rrc * A(chem_time_grid[n]) * G[1]
        )

        # Build the right interval edge composite evolution generator
        F_R = (
            # Reaction from substance A
            1j * rrc * B(chem_time_grid[n + 1]) * G[0]
            # Reaction from substance B
            + 1j * rrc * A(chem_time_grid[n + 1]) * G[1]
        )

        # Take the time step using the two-point Lie quadrature
        # DIV: 3854815ff25472e230d61f
        chem_traj[:, n + 1] = to_cpu(step(spin_system, [F_L, F_R], chem_traj[:, n], chem_dt))

    # Acquisition parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 2370
    parameters['sweep'] = 4000
    parameters['nsteps'] = 4096

    # Time step of NMR stage
    nmr_dt = 1.0 / parameters['sweep']

    # Get spin evolution generators
    spin_system = assume(spin_system, 'nmr')
    H, _ = hamiltonian(spin_system)
    H = frqoffset(spin_system, H, parameters)
    R = relaxation(spin_system)

    # Get the pulse operator
    Hy = operator(spin_system, 'Ly', '1H')

    # Detect transverse magnetisation
    Hp = state(spin_system, 'L+', '1H')

    # Preallocate FID list
    fids_list = []

    # Pair each acquisition time (n = 0 to 8) with its initial condition
    # DIV: 49ec2c859cf9825c2c0848
    acquisitions = [(n, chem_traj[:, [np.argmin(np.abs(chem_time_grid - n))]]) for n in range(9)]

    # Run NMR experiments
    # DIV: e6ea6d1a84f87134fa7455
    fids_list[:] = parfor(
        diels_alder_fid,
        acquisitions,
        (spin_system, Hy, parameters, nmr_dt, H, R, G, Hp, rrc, A, B),
    )

    # Merge into array and apply apodisation
    fids = np.array(fids_list)
    fids = apodisation(spin_system, fids, [[], ['exp', 6]])

    # Zerofilling and Fourier transform
    specs = fftshift(fft(fids, 16384, axis=1), axes=1)

    # Spectrum and time axis ticks
    parameters['axis_units'] = 'ppm'
    parameters['zerofill'] = 16384
    spec_ax, _ = axis_1d(spin_system, parameters)
    time_ax = np.arange(fids.shape[0])

    # Waterfall plot
    time_mesh, spec_mesh = np.meshgrid(time_ax, spec_ax)
    fig = kfigure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_wireframe(time_mesh.T, spec_mesh.T, np.real(specs), color='k')
    kylabel('chemical shift, ppm', ax=ax)
    kxlabel('time, seconds', ax=ax)
    kzlabel('intensity, a.u.', ax=ax)
    kgrid(ax)

    # The default three-dimensional view
    ax.view_init(elev=30, azim=-127.5)
    plt.show()

    spinach_capture(specs=specs, chem_time_grid=chem_time_grid, conc_traj=conc_traj)


if __name__ == '__main__':
    diels_alder_spec()
