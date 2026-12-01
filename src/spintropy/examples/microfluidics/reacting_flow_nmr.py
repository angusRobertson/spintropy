"""
Complete microfluidic simulation: diffusion, flow, two second-
order chemical reactions, and NMR detection in a narrow strip
of the chip where the coil is assumed to be located.

Translated from reacting_flow_nmr.m

Calculation time: days, much faster on GPU.

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    sylwia.ostrowska@kit.edu
    madhukar.said@ugent.be
    marcel.utz@kit.edu
    bruno.linclau@ugent.be
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from numpy.fft import fft, fftshift
from scipy.interpolate import Akima1DInterpolator
import matplotlib.pyplot as plt

from spintropy import (
    Polyadic,
    apodisation,
    assume,
    axis_1d,
    basis,
    create,
    flow_gen,
    frqoffset,
    hamiltonian,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    kzlabel,
    operator,
    parfor,
    react_gen,
    relaxation,
    report,
    spinach_capture,
    state,
    step,
)
from spintropy.demodata import demodata_path
from spintropy import Opium, comsol_import, dac_reaction
from spintropy.examples.microfluidics.flow_cell_fid import flow_cell_fid
from spintropy.kernel.backend import to_cpu


def reacting_flow_nmr():
    """Complete microfluidic simulation with flow, reactions, and NMR."""

    # Import Diels-Alder cycloaddition
    sys, inter, bas, kin = dac_reaction()

    # Import hydrodynamics information
    comsol = {}
    comsol['mesh_file'] = demodata_path('txt', 'chip_mesh.txt')
    comsol['velo_file'] = demodata_path('txt', 'chip_velo.txt')
    comsol['crop'] = [[286.8, 287.5], [576.0, 579.0]]
    # fmt: off
    comsol['inactivate'] = np.array([
        9, 10, 19, 30, 20, 25, 14, 13,
        3372, 3373, 3380, 3381, 3382,
        3386, 3169, 3185, 3201, 3054,
        3077, 3055, 3053, 3078, 3186,
        3168, 875, 899, 897, 877, 876,
        860, 858, 885, 859, 883]) - 1
    # fmt: on
    mesh = comsol_import(comsol)

    # Magnet field
    sys['magnet'] = 14.1

    # This needs a GPU
    sys['enable'] = ['greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system['mesh'] = mesh

    # -------------------------------------------------------
    # Concentration dynamics stage
    # -------------------------------------------------------

    # Rate constants, mol/(L*s): k1 towards exo, k2 towards endo
    k1 = 2.0
    k2 = 1.0

    # Cycloaddition reaction generator, including solvent
    def K(x):
        return np.array(
            [
                [-k1 * x[1] - k2 * x[1], 0, 0, 0, 0],
                [0, -k1 * x[0] - k2 * x[0], 0, 0, 0],
                [0, k1 * x[0], 0, 0, 0],
                [0, k2 * x[0], 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        )

    # Strong diffusion
    parameters = {}
    parameters['diff'] = 1e-7

    # Timing parameters
    chem_dt = 20
    chem_nsteps = 501

    # Get diffusion and flow generator
    ncells = spin_system['mesh']['vor']['ncells']
    GF = flow_gen(spin_system, parameters)

    # Concentration trajectory preallocation and the initial state
    chem_traj = np.zeros((5, ncells, chem_nsteps + 1))
    chem_traj[0, 1239, 0] = 0.50
    chem_traj[1, 1245, 0] = 0.25

    # Time evolution loop
    for n in range(chem_nsteps):
        # Keep the user informed
        report(spin_system, f'chemistry + hydrodynamics time step {n + 1}/{chem_nsteps}')

        # Build a kinetics generator in each cell
        GK_blocks = []
        for k_cell in range(ncells):
            GK_blocks.append(K(chem_traj[:, k_cell, n]))

        # Assemble the evolution generator
        GK = 1j * sps.block_diag(GK_blocks, format='csr')
        G = GK + 1j * sps.kron(GF, sps.eye(5), format='csr')

        # Take the time step
        c_curr = chem_traj[:, :, n].ravel(order='F')
        c_next = step(spin_system, G, c_curr, chem_dt)
        # DIV: 5bd2d46d69752553af92ff
        chem_traj[:, :, n + 1] = to_cpu(np.reshape(c_next, (5, ncells), order='F'))

    # Get chemistry time grid
    chem_time_grid = np.linspace(0, chem_dt * chem_nsteps, chem_nsteps + 1)

    # Concentration functions for each cell (modified Akima interpolation)
    A_interp = []
    B_interp = []
    C_interp = []
    D_interp = []
    for n_cell in range(ncells):
        A_interp.append(Akima1DInterpolator(chem_time_grid, chem_traj[0, n_cell, :], method='makima'))
        B_interp.append(Akima1DInterpolator(chem_time_grid, chem_traj[1, n_cell, :], method='makima'))
        C_interp.append(Akima1DInterpolator(chem_time_grid, chem_traj[2, n_cell, :], method='makima'))
        D_interp.append(Akima1DInterpolator(chem_time_grid, chem_traj[3, n_cell, :], method='makima'))

    # -------------------------------------------------------
    # Full chemistry + hydrodynamics + spin dynamics stage
    # -------------------------------------------------------

    # Build chemical reaction generators
    G1 = react_gen(spin_system, kin[0])
    G2 = react_gen(spin_system, kin[1])

    # Build RF coil phantom: cells within the coil region
    active_idx = spin_system['mesh']['idx']['active']
    coil_ph = (
        (spin_system['mesh']['x'][active_idx] > 287.0)
        & (spin_system['mesh']['x'][active_idx] < 287.3)
        & (spin_system['mesh']['y'][active_idx] > 577.0)
        & (spin_system['mesh']['y'][active_idx] < 577.5)
    )
    coil_ph = coil_ph.astype(float)

    # Build control operators
    Ly = operator(spin_system, 'Ly', '1H')
    dim = len(coil_ph)
    Ly = Polyadic([[sps.diags(coil_ph, 0, shape=(dim, dim)), Ly]])

    # Build detection states
    coil = state(spin_system, 'L+', '1H')
    coil = sps.kron(coil_ph.reshape(-1, 1), coil)

    # NMR simulation parameters
    parameters['spins'] = ['1H']
    parameters['offset'] = 2328
    parameters['sweep'] = 3500
    parameters['nsteps'] = 1024

    # Time step of NMR stage
    nmr_dt = 1.0 / parameters['sweep']

    # Get background evolution generators
    spin_system = assume(spin_system, 'nmr')
    H, _ = hamiltonian(spin_system)
    H = frqoffset(spin_system, H, parameters)
    R = relaxation(spin_system)

    # Get sizes for Polyadic construction
    GF_size = GF.shape[0] if hasattr(GF, 'shape') else GF.size(0)
    H_size = H.shape[0] if hasattr(H, 'shape') else H.size(0)

    # Build Polyadic Kronecker products
    F = Polyadic([[GF, Opium(H_size, 1)]])
    H = Polyadic([[Opium(GF_size, 1), H]])
    R = Polyadic([[Opium(GF_size, 1), R]])

    # Build state operators for each chemical part
    LzA = state(spin_system, 'Lz', spin_system['chem']['parts'][0])
    LzB = state(spin_system, 'Lz', spin_system['chem']['parts'][1])
    LzC = state(spin_system, 'Lz', spin_system['chem']['parts'][2])
    LzD = state(spin_system, 'Lz', spin_system['chem']['parts'][3])

    # Preallocate FIDs array
    fids_list = []

    # Parfor prep: every 25th chemistry step
    n_vals = list(range(0, chem_nsteps, 25))

    # Loop over starting points
    fids_list[:] = parfor(
        flow_cell_fid,
        range(len(n_vals)),
        (
            n_vals,
            spin_system,
            ncells,
            chem_time_grid,
            A_interp,
            LzA,
            B_interp,
            LzB,
            C_interp,
            LzC,
            D_interp,
            LzD,
            Ly,
            parameters,
            nmr_dt,
            coil,
            k1,
            G1,
            k2,
            G2,
            H,
            F,
            R,
        ),
    )

    # Merge and apply apodisation
    fids = np.array(fids_list)
    fids = apodisation(spin_system, fids, [[], ['exp', 6]])

    # Zerofilling and Fourier transform
    specs = fftshift(fft(fids, 16384, axis=1), axes=1)

    # Spectrum and time axis ticks
    parameters['axis_units'] = 'ppm'
    parameters['zerofill'] = 16384
    spec_ax, _ = axis_1d(spin_system, parameters)
    time_ax = chem_time_grid[::25][: len(fids_list)]

    # Waterfall plot
    time_mesh, spec_mesh = np.meshgrid(time_ax, spec_ax)
    fig = kfigure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_wireframe(time_mesh.T, spec_mesh.T, np.real(specs), color='k')
    kylabel('chemical shift, ppm', ax=ax)
    kxlabel('time, seconds', ax=ax)
    kgrid(ax=ax)
    kzlabel('intensity, a.u.', ax=ax)
    plt.show()

    spinach_capture(specs=specs)


if __name__ == '__main__':
    reacting_flow_nmr()
