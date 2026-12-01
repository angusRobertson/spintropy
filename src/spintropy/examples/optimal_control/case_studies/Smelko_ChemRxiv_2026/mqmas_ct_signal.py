"""
Central transition signal of one ensemble member of the z-filtered
27Al MQMAS sequence: the parfor loop body of mqmas_efficiency.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The whole drift ensemble arrives as a broadcast variable and the loop item is
the member index. Passing drifts[n] as the item instead would pickle each
member's 1060 tick references separately and lose the sharing between the
members of one orientation.

The two coherence filters are inside the body rather than around it: they
act between the pulses of a single trajectory, so they are part of what one
ensemble member computes and not a fold over the ensemble.

Syntax:

    signal = mqmas_ct_signal(n, drifts, pulses, rho_init, Lx, Ly,
                             spin_system, tick_dt, mq_order)

Parameters:

    n           - index of the ensemble member in
                  the drift list

    drifts      - the drift ensemble returned by
                  mas_drifts, one list of tick
                  Hamiltonians per member

    pulses      - the three pulses of the sequence,
                  each a (amplitudes, durations)
                  pair with amplitudes in rad/s on
                  two rows and durations in seconds

    rho_init    - initial density matrix, normalised

    Lx, Ly      - control operators on the nucleus

    spin_system - Spinach data object with labframe
                  assumptions

    tick_dt     - rotor phase tick duration, seconds

    mq_order    - multiple quantum coherence order
                  kept by the first filter, 3 or 5

Outputs:

    signal      - the central transition single-quantum
                  coherence of this ensemble member

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import coherence, step
from spintropy.kernel.backend import is_gpu, issparse_any, to_cpu


def mqmas_ct_signal(n, drifts, pulses, rho_init, Lx, Ly, spin_system, tick_dt, mq_order):
    """Central transition signal of one member of the MQMAS drift ensemble."""

    # Start with the initial state at time zero
    rho = rho_init
    current_time = 0.0

    # Loop over the three pulses
    for k in range(3):
        # Loop over the slices of the pulse
        for m in range(len(pulses[k][1])):
            # Drift Hamiltonian at the slice midpoint
            tick_idx = int(np.floor((current_time + pulses[k][1][m] / 2) / tick_dt))

            # Take a time step
            rho = step(
                spin_system,
                drifts[n][tick_idx] + pulses[k][0][0, m] * Lx + pulses[k][0][1, m] * Ly,
                rho,
                pulses[k][1][m],
            )
            current_time = current_time + pulses[k][1][m]

        # Coherence filters after excitation and conversion
        if k == 0:
            rho = coherence(spin_system, rho, [['27Al', [+mq_order, -mq_order]]])
        elif k == 1:
            rho = coherence(spin_system, rho, [['27Al', 0]])

    # Central transition single-quantum coherence, the one element gathered from the device
    # DIV: 234f14b904553f7e0927c5
    if is_gpu(rho):
        rho = rho.toarray() if issparse_any(rho) else rho
        return to_cpu(rho[2, 3])[()]

    # Central transition single-quantum coherence
    # DIV: 9e8a262cbf2081bc7a8012
    return (rho.toarray() if sps.issparse(rho) else np.asarray(rho))[2, 3]
