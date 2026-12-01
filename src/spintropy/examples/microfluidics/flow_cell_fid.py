"""
One acquisition of the microfluidic flow-cell experiment: the parfor loop
body of the starting-point loop in reacting_flow_nmr.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The loop item is j, the position in n_vals, and not the chemistry step
itself: the loop in reacting_flow_nmr runs over the positions and the body
dereferences n_vals[j], so n_vals is a broadcast variable and the
dereference belongs here.

This body does NOT merge with reacting_fid, which sits beside it in this
directory. That one has no cells, no block-diagonal kinetics assembly and
no flow term; this one builds the state cell by cell over the Voronoi mesh
and adds a polyadic flow generator.

Syntax:

    current_fid = flow_cell_fid(j, n_vals, spin_system, ncells,
                                chem_time_grid, A_interp, LzA, B_interp,
                                LzB, C_interp, LzC, D_interp, LzD, Ly,
                                parameters, nmr_dt, coil, k1, G1, k2, G2,
                                H, F, R)

Parameters:

    j              - index into n_vals of the
                     chemistry step this acqui-
                     sition starts from

    n_vals         - the chemistry steps that
                     get an acquisition

    spin_system    - spin system object, carry-
                     ing the Voronoi mesh

    ncells         - number of active Voronoi
                     cells, hoisted at the call
                     site out of spin_system

    chem_time_grid - chemistry time grid, seconds

    A_interp,      - per-cell concentration in-
    B_interp,        terpolants for the four
    C_interp,        substances
    D_interp

    LzA, LzB,      - Lz states of the four
    LzC, LzD         chemical parts

    Ly             - coil-weighted 1H Ly opera-
                     tor, polyadic

    parameters     - acquisition parameters

    nmr_dt         - NMR stage time step, sec-
                     onds

    coil           - coil-weighted L+ detection
                     state

    k1, k2         - reaction rate constants,
                     mol/(L*s)

    G1, G2         - two-element reaction gene-
                     rator pairs from react_gen

    H, F, R        - Hamiltonian, flow and re-
                     laxation superoperators,
                     all polyadic

Outputs:

    current_fid    - the free induction decay
                     acquired from this start-
                     ing point

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import hdot, report, step
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def flow_cell_fid(
    j,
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
):
    """
    One starting point's free induction decay in the flow cell.

    Parameters
    ----------
    j : int
        Index into ``n_vals`` of the chemistry step this
        acquisition starts from.

    n_vals : list
        The chemistry steps that get an acquisition.

    spin_system : dict
        Spin system object, carrying the Voronoi mesh.

    ncells : int
        Number of active Voronoi cells. Hoisted out of
        ``spin_system['mesh']['vor']['ncells']`` at the call site.

    chem_time_grid : ndarray
        Chemistry time grid, in seconds.

    A_interp, B_interp, C_interp, D_interp : list
        Per-cell concentration interpolants for the four
        substances, one callable per Voronoi cell.

    LzA, LzB, LzC, LzD : sparse
        Lz states of the four chemical parts, N x 1 columns.

    Ly : Polyadic
        Coil-weighted 1H Ly operator.

    parameters : dict
        Acquisition parameters; ``parameters['nsteps']`` is the
        number of NMR time steps.

    nmr_dt : float
        NMR stage time step, in seconds.

    coil : sparse
        Coil-weighted L+ detection state.

    k1, k2 : float
        Reaction rate constants, in mol/(L*s).

    G1, G2 : list
        Two-element reaction generator pairs from ``react_gen``.

    H, F, R : Polyadic
        Hamiltonian, flow and relaxation superoperators.

    Returns
    -------
    current_fid : ndarray
        The free induction decay acquired from this starting
        point, of ``parameters['nsteps'] + 1`` complex points.
    """

    # dereference
    n_start = n_vals[j]

    # Build the initial condition
    eta_parts = []
    start_time = chem_time_grid[n_start]
    for k_cell in range(ncells):
        eta_parts.append(
            A_interp[k_cell](start_time) * LzA
            + B_interp[k_cell](start_time) * LzB
            + C_interp[k_cell](start_time) * LzC
            + D_interp[k_cell](start_time) * LzD
        )
    eta = sps.vstack(eta_parts, format='csc')

    # Apply the excitation pulse
    eta = step(spin_system, Ly, eta, np.pi / 2)

    # Get the timing grid
    timing_grid = np.linspace(start_time, start_time + parameters['nsteps'] * nmr_dt, parameters['nsteps'] + 1)

    # Get the FID started
    current_fid = np.zeros(parameters['nsteps'] + 1, dtype=complex)

    # The detection state goes to the device once when the state is there, and each readout is gathered
    # DIV: a9da41c336903a5e7fca01
    if is_gpu(eta):
        coil = to_gpu(sps.csc_matrix(coil).toarray())
    current_fid[0] = to_cpu(hdot(coil, eta))

    # Stage 2: nuclear spin dynamics
    for k_step in range(parameters['nsteps']):
        # Keep the user informed
        report(spin_system, f'NMR time step {k_step + 1}/{parameters["nsteps"]}')

        # Build the kinetics generators at left and right interval edges
        K_L_blocks = []
        K_R_blocks = []
        for m in range(ncells):
            # Left interval edge kinetics generator
            K_L_blocks.append(
                k1 * G1[0] * B_interp[m](timing_grid[k_step])
                + k1 * A_interp[m](timing_grid[k_step]) * G1[1]
                + k2 * G2[0] * B_interp[m](timing_grid[k_step])
                + k2 * A_interp[m](timing_grid[k_step]) * G2[1]
            )

            # Right interval edge kinetics generator
            K_R_blocks.append(
                k1 * G1[0] * B_interp[m](timing_grid[k_step + 1])
                + k1 * A_interp[m](timing_grid[k_step + 1]) * G1[1]
                + k2 * G2[0] * B_interp[m](timing_grid[k_step + 1])
                + k2 * A_interp[m](timing_grid[k_step + 1]) * G2[1]
            )

        K_L = sps.block_diag(K_L_blocks, format='csr')
        K_R = sps.block_diag(K_R_blocks, format='csr')

        # Assemble left and right evolution generators
        F_L = H + 1j * F + 1j * R + 1j * K_L
        F_R = H + 1j * F + 1j * R + 1j * K_R

        # Take the time step using the two-point Lie quadrature
        eta = step(spin_system, [F_L, F_R], eta, nmr_dt)

        # Read out the observable
        current_fid[k_step + 1] = to_cpu(hdot(coil, eta))

    # Store the FID
    return current_fid
