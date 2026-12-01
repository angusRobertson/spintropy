"""
One acquisition of the reacting-mixture pulse-acquire experiment: the parfor
loop body of the acquisition loop in reacting_nmr.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The loop item n is the acquisition time in seconds: the loop in
reacting_nmr runs over the acquisition seconds themselves, and the item
both selects the initial condition and opens the timing grid.

This body does NOT merge with flow_cell_fid, which sits beside it in this
directory, and it does NOT merge with diels_alder_fid, whose text is nearly
identical: this one has two reaction channels and four reaction generators,
that one has one channel and two.

Syntax:

    current_fid = reacting_fid(n, spin_traj, chem_time_grid, spin_system,
                               Hy, parameters, nmr_dt, H, R, G1, G2, Hp,
                               k1, k2, A, B)

Parameters:

    n              - acquisition time, seconds

    spin_traj      - spin state trajectory over
                     the chemistry time grid

    chem_time_grid - chemistry time grid, seconds

    spin_system    - spin system object

    Hy             - 1H Ly pulse operator

    parameters     - acquisition parameters

    nmr_dt         - NMR stage time step, sec-
                     onds

    H, R           - Hamiltonian and relaxation
                     superoperators

    G1, G2         - two-element reaction gene-
                     rator pairs from react_gen,
                     one pair per reaction chan-
                     nel

    Hp             - 1H L+ detection state

    k1, k2         - reaction rate constants,
                     mol/(L*s)

    A, B           - concentration interpolants
                     for the two reactants

Outputs:

    current_fid    - the free induction decay
                     acquired at time n

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import hdot, report, step
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def reacting_fid(n, spin_traj, chem_time_grid, spin_system, Hy, parameters, nmr_dt, H, R, G1, G2, Hp, k1, k2, A, B):
    """
    One acquisition time's free induction decay in the reacting mixture.

    Parameters
    ----------
    n : int
        Acquisition time, in seconds.

    spin_traj : ndarray
        Spin state trajectory, one column per point of
        ``chem_time_grid``.

    chem_time_grid : ndarray
        Chemistry time grid, in seconds.

    spin_system : dict
        Spin system object.

    Hy : sparse
        1H Ly pulse operator.

    parameters : dict
        Acquisition parameters; ``parameters['nsteps']`` is the
        number of NMR time steps.

    nmr_dt : float
        NMR stage time step, in seconds.

    H, R : sparse
        Hamiltonian and relaxation superoperators.

    G1, G2 : list
        Two-element reaction generator pairs from ``react_gen``,
        one pair per reaction channel.

    Hp : sparse
        1H L+ detection state, an N x 1 column.

    k1, k2 : float
        Reaction rate constants, in mol/(L*s).

    A, B : callable
        Concentration interpolants for the two reactants.

    Returns
    -------
    current_fid : ndarray
        The free induction decay acquired at time ``n``, of
        ``parameters['nsteps'] + 1`` complex points.
    """

    # Pull the initial condition at time n
    # DIV: 38dc2eb5a9a2ef52f8d428
    idx = np.argmin(np.abs(chem_time_grid - n))
    eta = spin_traj[:, [idx]]

    # Apply the excitation pulse
    eta = step(spin_system, Hy, eta, np.pi / 2)

    # Get the timing grid
    timing_grid = np.linspace(n, n + parameters['nsteps'] * nmr_dt, parameters['nsteps'] + 1)

    # Background evolution generator and the two reaction generator pairs
    L = H + 1j * R
    G11 = G1[0]
    G12 = G1[1]
    G21 = G2[0]
    G22 = G2[1]

    # Get the FID started
    current_fid = np.zeros(parameters['nsteps'] + 1, dtype=complex)

    # Generators, detection state and FID on the device when the state is there
    # DIV: c1d5e8a2be5b511213a9f6
    coil = Hp
    if is_gpu(eta):
        L = to_gpu(L)
        G11 = to_gpu(G11)
        G12 = to_gpu(G12)
        G21 = to_gpu(G21)
        G22 = to_gpu(G22)
        coil = to_gpu(sps.csc_matrix(Hp).toarray())
        current_fid = to_gpu(current_fid)
    current_fid[0] = hdot(coil, eta)

    # Stage 2: nuclear spin dynamics
    for k_step in range(parameters['nsteps']):
        # Keep the user informed
        report(spin_system, f'NMR time step {k_step + 1}/{parameters["nsteps"]}')

        # Build the left interval edge composite evolution generator
        # DIV: 6d83ed2d01a9ad5f96517f
        F_L = (
            L
            + 1j * k1 * G11 * float(B(timing_grid[k_step]))
            + 1j * k1 * float(A(timing_grid[k_step])) * G12
            + 1j * k2 * G21 * float(B(timing_grid[k_step]))
            + 1j * k2 * float(A(timing_grid[k_step])) * G22
        )

        # Build the right interval edge composite evolution generator
        F_R = (
            L
            + 1j * k1 * G11 * float(B(timing_grid[k_step + 1]))
            + 1j * k1 * float(A(timing_grid[k_step + 1])) * G12
            + 1j * k2 * G21 * float(B(timing_grid[k_step + 1]))
            + 1j * k2 * float(A(timing_grid[k_step + 1])) * G22
        )

        # Take the time step using the two-point Lie quadrature
        eta = step(spin_system, [F_L, F_R], eta, nmr_dt)

        # Read out the observable
        current_fid[k_step + 1] = hdot(coil, eta)

    # Store the FID, gathered from the device
    return to_cpu(current_fid)
