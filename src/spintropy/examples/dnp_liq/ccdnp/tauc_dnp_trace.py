"""
One correlation time of a cross-correlated DNP frequency scan: the parfor
loop body shared by the correlation-time loops in tau_scan_main_text,
tau_scan_si_sys_a and tau_scan_si_sys_b.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

One body serves all three examples. Everything that differs between them --
the g-tensor eigenvalues, the Euler angles, the exchange coupling, the
coordinates and the microwave frequency offset window -- is set ABOVE the
parfor and reaches the body only through the broadcast.

This is the correlation-time sibling of field_dnp_trace and it is a separate
body, not a mode of that one. Here inter is the localised dict and
inter['tau_c'] is the scanned quantity, so create() is called with the
caller's own sys; there sys is localised and sys['magnet'] is scanned. The thermal
equilibrium reference is also computed AFTER liquid() here and BEFORE it
there.

Syntax:

    column_n = tauc_dnp_trace(n, parameters, inter, tau_c, sys, bas)

Parameters:

    n           - index of the correlation time
                  in the correlation time grid

    parameters  - pulse sequence parameters,
                  localised inside the body

    inter       - interaction specification,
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

    column_n    - the steady state DNP trace at
                  this correlation time, refer-
                  enced to thermal equilibrium

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np

from spintropy import basis, create, dnp_freq_scan, equilibrium, liquid, operator, state


def tauc_dnp_trace(n, parameters, inter, tau_c, sys, bas):
    """One correlation time's steady state DNP trace.

    Parameters
    ----------
    n : int
        Index of the correlation time in ``tau_c``.

    parameters : dict
        Pulse sequence parameters. Deep-copied before anything
        is written into it, so the broadcast is never mutated.

    inter : dict
        Interaction specification, likewise deep-copied.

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
        Steady state DNP trace at ``tau_c[n]``, divided by the
        thermal equilibrium reference.
    """

    # Localise parameter arrays
    # KEEP: 16a0aa64a8343aad01629c
    localpar = copy.deepcopy(parameters)
    localint = copy.deepcopy(inter)

    # Set correlation time
    localint['tau_c'] = [tau_c[n]]

    # Spinach housekeeping
    spin_system = create(sys, localint)
    spin_system = basis(spin_system, bas)

    # Relevant operators and states
    localpar['coil'] = state(spin_system, 'Lz', '1H')
    localpar['mw_oper'] = operator(spin_system, 'Lx', 'E') / 2
    localpar['ez_oper'] = operator(spin_system, 'Lz', 'E')

    # Steady state simulation
    # DIV: 7cffbb914aaf49034276be
    column = liquid(spin_system, dnp_freq_scan, localpar, 'esr')

    # Isotropic thermal equilibrium
    rho_eq = equilibrium(spin_system)

    # Apply thermal equilibrium reference
    # DIV: d5a563687cf9a5fe48c3a5
    result = localpar['coil'].conj().T @ rho_eq
    coil_rho_eq = float(np.asarray(result).ravel()[0])
    return column / coil_rho_eq
