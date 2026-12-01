"""
One correlation time of a cross-correlated DNP state-amplitude scan: the
parfor loop body shared by the correlation-time loops in
states_vs_tauc_main_text, states_vs_tauc_si_sys_a and
states_vs_tauc_si_sys_b.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

One body serves all three examples, all twelve state() expressions and their
2x and 4x prefactors included. Everything that differs between them -- the
g-tensor eigenvalues, the Euler angles, the exchange coupling, the
coordinates and the single microwave frequency offset -- is set ABOVE the
parfor and reaches the body only through the broadcast.

This is the near neighbour of tauc_dnp_trace: the same correlation time scan
over the same system, driven through the same liquid(..., dnp_freq_scan, ...)
call. It is nonetheless a separate body, on two counts. The coil
here is a twelve-column matrix of electron and nuclear product states, where
tauc_dnp_trace detects the single state Lz on 1H, so the returned column has
twelve elements rather than one per microwave frequency. And there is no
thermal equilibrium reference division here at all, so no labframe
Hamiltonian is ever built.

Syntax:

    column_n = tauc_state_amplitudes(n, inter, parameters, tau_c, sys, bas)

Parameters:

    n           - index of the correlation time
                  in the correlation time grid

    inter       - interaction specification,
                  localised inside the body

    parameters  - pulse sequence parameters,
                  localised inside the body

    tau_c       - rotational correlation time
                  grid, seconds

    sys         - spin system specification,
                  passed to create() unchanged.
                  The name shadows the standard
                  library sys, which this module
                  never imports

    bas         - basis specification

Outputs:

    column_n    - the twelve steady state ampli-
                  tudes at this correlation time

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np

from spintropy import basis, create, dnp_freq_scan, liquid, operator, state


def tauc_state_amplitudes(n, inter, parameters, tau_c, sys, bas):
    """One correlation time's twelve steady state amplitudes.

    Parameters
    ----------
    n : int
        Index of the correlation time in ``tau_c``.

    inter : dict
        Interaction specification. Deep-copied before anything
        is written into it, so the broadcast is never mutated.

    parameters : dict
        Pulse sequence parameters, likewise deep-copied.

    tau_c : ndarray
        Rotational correlation time grid, seconds.

    sys : dict
        Spin system specification, passed to ``create()``
        unchanged.

    bas : dict
        Basis specification.

    Returns
    -------
    column_n : ndarray
        The twelve steady state amplitudes at ``tau_c[n]``, flat.
    """

    # Localise parameter arrays
    # KEEP: 625a234338d936d4ac679e
    locint = copy.deepcopy(inter)
    locpar = copy.deepcopy(parameters)

    # Set correlation time
    locint['tau_c'] = [tau_c[n]]

    # Spinach housekeeping
    spin_system = create(sys, locint)
    spin_system = basis(spin_system, bas)

    # Relevant states (12-column coil matrix)
    # DIV: 085dafc10dba3cb05f9b45
    locpar['coil'] = np.column_stack(
        [
            (state(spin_system, ['L+'], [1]) + 2 * state(spin_system, ['L+', 'Lz'], [1, 2])).toarray(),
            (state(spin_system, ['L+'], [1]) - 2 * state(spin_system, ['L+', 'Lz'], [1, 2])).toarray(),
            (state(spin_system, ['L+'], [2]) + 2 * state(spin_system, ['Lz', 'L+'], [1, 2])).toarray(),
            (state(spin_system, ['L+'], [2]) - 2 * state(spin_system, ['Lz', 'L+'], [1, 2])).toarray(),
            (2 * state(spin_system, ['Lz', 'L+'], [0, 1])).toarray(),
            (2 * state(spin_system, ['Lz', 'L+'], [0, 2])).toarray(),
            (4 * state(spin_system, ['Lz', 'L+', 'Lz'], [0, 1, 2])).toarray(),
            (4 * state(spin_system, ['Lz', 'Lz', 'L+'], [0, 1, 2])).toarray(),
            (2 * state(spin_system, ['Lz', 'Lz'], [0, 1])).toarray(),
            (2 * state(spin_system, ['Lz', 'Lz'], [0, 2])).toarray(),
            (4 * state(spin_system, ['Lz', 'Lz', 'Lz'], [0, 1, 2])).toarray(),
            state(spin_system, ['Lz'], [0]).toarray(),
        ]
    )
    locpar['mw_oper'] = operator(spin_system, 'Lx', 'E') / 2
    locpar['ez_oper'] = operator(spin_system, 'Lz', 'E')

    # Steady state simulation
    # KEEP: 08333212f2e3a8bb17d7bf
    return liquid(spin_system, dnp_freq_scan, locpar, 'esr').ravel()
