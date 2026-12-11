"""
Non-linear reaction kinetics in combination with spin evolution
(repeated pulse-acquire NMR) and relaxation (Redfield theory).

Translated from reacting_nmr.m

Calculation time: hours, much faster on GPU.

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    madhukar.said@ugent.be
    bruno.linclau@ugent.be
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift
from scipy.interpolate import Akima1DInterpolator
import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    assume,
    axis_1d,
    basis,
    create,
    dac_reaction,
    frqoffset,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    kzlabel,
    levelpop,
    operator,
    parfor,
    react_gen,
    relaxation,
    report,
    spinach_capture,
    state,
    step,
)
from spintropy.examples.microfluidics.reacting_fid import reacting_fid
from spintropy.kernel.backend import to_cpu


def reacting_nmr():
    """Non-linear kinetics with spin evolution and relaxation."""

    # Import Diels-Alder cycloaddition
    sys, inter, bas, kin = dac_reaction()

    # Magnet field
    sys['magnet'] = 14.1

    # Greedy parallelisation
    sys['enable'] = ['greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Rate constants, mol/(L*s): k1 towards exo, k2 towards endo
    k1 = 0.5
    k2 = 0.1

    # Cycloaddition reaction generator, including solvent
    def K(t, x):
        return 1j * np.array(
            [
                [-k1 * x[1] - k2 * x[1], 0, 0, 0, 0],
                [0, -k1 * x[0] - k2 * x[0], 0, 0, 0],
                [0, k1 * x[0], 0, 0, 0],
                [0, k2 * x[0], 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        )

    # Kinetic time grid, 20 seconds
    chem_nsteps = 200
    chem_tmax = 20
    chem_dt = chem_tmax / chem_nsteps
    chem_time_grid = np.linspace(0, chem_tmax, chem_nsteps + 1)

    # Preallocate concentration trajectory
    chem_traj = np.zeros((5, chem_nsteps + 1))

    # Initial concentrations, mol/L
    chem_traj[:, 0] = [0.6, 0.5, 0.0, 0.0, 18.1]

    # Stage 1: concentration dynamics
    # DIV: 3091187b72d9a9e3ecfe66
    for n in range(chem_nsteps):
        chem_traj[:, n + 1] = to_cpu(step(spin_system, [K, n * chem_dt, 'LG4'], chem_traj[:, n], chem_dt))

    # Plot concentrations, excluding solvent
    kfigure()
    for k_idx in range(4):
        plt.plot(chem_time_grid, np.real(chem_traj[k_idx, :]))
    plt.xlim([chem_time_grid[0], chem_time_grid[-1]])
    plt.gca().set_ymargin(0.07)
    kgrid()
    kxlabel('time, seconds')
    kylabel('concentration, mol/L')
    klegend(
        ['cyclopentadiene', 'acrylonitrile', 'endo-norbornene carbonitrile', 'exo-norbornene carbonitrile'],
        loc='best',
    )
    plt.draw()

    # Interpolate concentrations as functions of time
    A = Akima1DInterpolator(chem_time_grid, chem_traj[0, :], method='makima')
    B = Akima1DInterpolator(chem_time_grid, chem_traj[1, :], method='makima')
    C = Akima1DInterpolator(chem_time_grid, chem_traj[2, :], method='makima')
    D = Akima1DInterpolator(chem_time_grid, chem_traj[3, :], method='makima')

    # Build chemical reaction generators
    G1 = react_gen(spin_system, kin[0])
    G2 = react_gen(spin_system, kin[1])

    # Get concentration-weighted initial condition, no solvent
    eta = (
        A(0) * state(spin_system, 'Lz', spin_system['chem']['parts'][0])
        + B(0) * state(spin_system, 'Lz', spin_system['chem']['parts'][1])
        + C(0) * state(spin_system, 'Lz', spin_system['chem']['parts'][2])
        + D(0) * state(spin_system, 'Lz', spin_system['chem']['parts'][3])
    )

    # Scale by equilibrium populations
    _, P, _ = levelpop('1H', sys['magnet'], 300)
    eta = (0.5 * P[0] - 0.5 * P[1]) * eta

    # Preallocate the trajectory and get it started
    spin_traj = np.zeros((eta.shape[0], chem_nsteps + 1), dtype=complex)
    spin_traj[:, [0]] = eta.toarray()

    # Run chemistry
    for n in range(chem_nsteps):
        # Keep the user informed
        report(spin_system, f'chemistry time step {n + 1}/{chem_nsteps}')

        # Build the left interval edge composite evolution generator
        F_L = (
            # Reaction 1 from substance A
            1j * k1 * G1[0] * B(chem_time_grid[n])
            # Reaction 1 from substance B
            + 1j * k1 * A(chem_time_grid[n]) * G1[1]
            # Reaction 2 from substance A
            + 1j * k2 * G2[0] * B(chem_time_grid[n])
            # Reaction 2 from substance B
            + 1j * k2 * A(chem_time_grid[n]) * G2[1]
        )

        # Build the right interval edge composite evolution generator
        F_R = (
            # Reaction 1 from substance A
            1j * k1 * G1[0] * B(chem_time_grid[n + 1])
            # Reaction 1 from substance B
            + 1j * k1 * A(chem_time_grid[n + 1]) * G1[1]
            # Reaction 2 from substance A
            + 1j * k2 * G2[0] * B(chem_time_grid[n + 1])
            # Reaction 2 from substance B
            + 1j * k2 * A(chem_time_grid[n + 1]) * G2[1]
        )

        # Take the time step using the two-point Lie quadrature
        # DIV: 042dbf4a9bc02bb648097b
        spin_traj[:, n + 1] = to_cpu(step(spin_system, [F_L, F_R], spin_traj[:, n], chem_dt))

    # Acquisition parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 2328
    parameters['sweep'] = 3500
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

    # Preallocate FID array
    fids_list = []

    # Pair each acquisition time (n = 0 to 18) with its initial condition
    # DIV: 38dc2eb5a9a2ef52f8d428
    acquisitions = [(n, spin_traj[:, [np.argmin(np.abs(chem_time_grid - n))]]) for n in range(19)]

    # Acquisitions every second
    # DIV: 62a524958b10eb82dd7436
    fids_list[:] = parfor(
        reacting_fid,
        acquisitions,
        (spin_system, Hy, parameters, nmr_dt, H, R, G1, G2, Hp, k1, k2, A, B),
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

    spinach_capture(specs=specs, chem_time_grid=chem_time_grid, chem_traj=spin_traj)


if __name__ == '__main__':
    reacting_nmr()
