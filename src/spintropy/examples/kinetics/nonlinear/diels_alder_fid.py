"""
One acquisition of the Diels-Alder pulse-acquire experiment: the parfor loop
body of the acquisition loop in diels_alder_spec.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The loop item n is the acquisition time in seconds: the loop in
diels_alder_spec runs over the acquisition seconds themselves, and the item
both selects the initial condition and opens the timing grid.

This body does NOT merge with reacting_fid in examples/microfluidics/, whose
text is nearly identical: that one has two reaction channels and four
reaction generators, this one has one channel and two.

Syntax:

    current_fid = diels_alder_fid(n, chem_traj, chem_time_grid,
                                  spin_system, Hy, parameters, nmr_dt, H,
                                  R, G, Hp, rrc, A, B)

Parameters:

    n              - acquisition time, seconds

    chem_traj      - spin state trajectory over
                     the chemistry time grid

    chem_time_grid - chemistry time grid, seconds

    spin_system    - spin system object

    Hy             - 1H Ly pulse operator

    parameters     - acquisition parameters

    nmr_dt         - NMR stage time step, sec-
                     onds

    H, R           - Hamiltonian and relaxation
                     superoperators

    G              - two-element reaction gene-
                     rator pair from react_gen

    Hp             - 1H L+ detection state

    rrc            - reaction rate constant,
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


def diels_alder_fid(n, chem_traj, chem_time_grid, spin_system, Hy, parameters, nmr_dt, H, R, G, Hp, rrc, A, B):
    """
    One acquisition time's free induction decay during the cycloaddition.

    Parameters
    ----------
    n : int
        Acquisition time, in seconds.

    chem_traj : ndarray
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

    G : list
        Two-element reaction generator pair from ``react_gen``.

    Hp : sparse
        1H L+ detection state, an N x 1 column.

    rrc : float
        Reaction rate constant, in mol/(L*s).

    A, B : callable
        Concentration interpolants for the two reactants.

    Returns
    -------
    current_fid : ndarray
        The free induction decay acquired at time ``n``, of
        ``parameters['nsteps'] + 1`` complex points.
    """

    # Pull the initial condition
    # DIV: 49ec2c859cf9825c2c0848
    idx = np.argmin(np.abs(chem_time_grid - n))
    eta = chem_traj[:, [idx]]

    # Apply the excitation pulse
    eta = step(spin_system, Hy, eta, np.pi / 2)

    # Get the timing grid
    timing_grid = np.linspace(n, n + parameters['nsteps'] * nmr_dt, parameters['nsteps'] + 1)

    # Background evolution generator and the reaction generator pair
    L = H + 1j * R
    G1 = G[0]
    G2 = G[1]

    # Get the FID started
    current_fid = np.zeros(parameters['nsteps'] + 1, dtype=complex)

    # Generators, detection state and FID on the device when the state is there
    # DIV: baef7de09920d93d448f9c
    coil = Hp
    if is_gpu(eta):
        L = to_gpu(L)
        G1 = to_gpu(G1)
        G2 = to_gpu(G2)
        coil = to_gpu(sps.csc_matrix(Hp).toarray())
        current_fid = to_gpu(current_fid)
    current_fid[0] = hdot(coil, eta)

    # Stage 2: nuclear spin dynamics
    for k_step in range(parameters['nsteps']):
        # Keep the user informed
        report(spin_system, f'NMR time step {k_step + 1}/{parameters["nsteps"]}')

        # Build the left interval edge composite evolution generator
        # KEEP: d6d216a1008b154c7f8a29
        # DIV: a70f7881a5f2096449b590
        F_L = L + 1j * rrc * G1 * float(B(timing_grid[k_step])) + 1j * rrc * float(A(timing_grid[k_step])) * G2

        # Build the right interval edge composite evolution generator
        F_R = L + 1j * rrc * G1 * float(B(timing_grid[k_step + 1])) + 1j * rrc * float(A(timing_grid[k_step + 1])) * G2

        # Take the time step using the two-point Lie quadrature
        eta = step(spin_system, [F_L, F_R], eta, nmr_dt)

        # Read out the observable
        current_fid[k_step + 1] = hdot(coil, eta)

    # Store the FID, gathered from the device
    return to_cpu(current_fid)
