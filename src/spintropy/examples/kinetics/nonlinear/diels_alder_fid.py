"""
One acquisition of the Diels-Alder pulse-acquire experiment: the parfor loop
body of the acquisition loop in diels_alder_spec.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The loop item is one acquisition: its time n in seconds, which opens the
timing grid, and the column of the spin state trajectory at that time, which
is the initial condition. diels_alder_spec picks the column, so the item
holds the one state the acquisition starts from.

This body does NOT merge with reacting_fid in examples/microfluidics/, whose
text is nearly identical: that one has two reaction channels and four
reaction generators, this one has one channel and two.

Syntax:

    current_fid = diels_alder_fid(acquisition, spin_system, Hy,
                                  parameters, nmr_dt, H, R, G, Hp,
                                  rrc, A, B)

Parameters:

    acquisition    - two-element tuple: the acqui-
                     sition time n, seconds, and
                     the spin state at that time,
                     an N x 1 column of the tra-
                     jectory over the chemistry
                     time grid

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


def diels_alder_fid(acquisition, spin_system, Hy, parameters, nmr_dt, H, R, G, Hp, rrc, A, B):
    """
    One acquisition time's free induction decay during the cycloaddition.

    Parameters
    ----------
    acquisition : tuple
        The acquisition time ``n``, in seconds, and the spin state at
        that time: an N x 1 column of the spin state trajectory over
        the chemistry time grid.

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

    # Pull the acquisition time and the initial condition
    n, eta = acquisition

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
