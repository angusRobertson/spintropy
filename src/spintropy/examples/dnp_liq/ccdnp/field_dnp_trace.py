"""
One magnet field of a cross-correlated DNP frequency scan: the parfor loop
body shared by the field-scan loops in freq_scan_main_text,
freq_scan_si_sys_a and freq_scan_si_sys_b.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

One body serves all three examples. Everything that differs between them --
the g-tensor eigenvalues, the Euler angles, the exchange coupling, the
coordinates, the microwave power, the frequency offset grid and the top of
the field grid -- is set ABOVE the parfor and reaches the body only through
the broadcast.

This is the field-scan sibling of tauc_dnp_trace and it is a separate body,
not a mode of that one. Here the localised dict is sys and the scanned
quantity is sys['magnet']; there the localised dict is inter and the scanned
quantity is inter['tau_c']. The thermal equilibrium reference is also
computed on the other side of liquid().

Syntax:

    column_n = field_dnp_trace(n, parameters, sys, field_grid, inter, bas)

Parameters:

    n           - index of the magnet field in
                  the field grid

    parameters  - pulse sequence parameters,
                  localised inside the body

    sys         - spin system specification,
                  localised inside the body.
                  The name shadows the standard
                  library sys, which this module
                  never imports

    field_grid  - magnet field grid, Tesla

    inter       - interaction specification

    bas         - basis specification

Outputs:

    column_n    - the steady state DNP trace at
                  this magnet field, referenced
                  to thermal equilibrium

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np

from spintropy import basis, create, dnp_freq_scan, equilibrium, liquid, operator, state


def field_dnp_trace(n, parameters, sys, field_grid, inter, bas):
    """One magnet field's steady state DNP trace.

    Parameters
    ----------
    n : int
        Index of the magnet field in ``field_grid``.

    parameters : dict
        Pulse sequence parameters. Deep-copied before anything
        is written into it, so the broadcast is never mutated.

    sys : dict
        Spin system specification, likewise deep-copied.

    field_grid : ndarray
        Magnet field grid, Tesla.

    inter : dict
        Interaction specification, passed to ``create()``
        unchanged.

    bas : dict
        Basis specification.

    Returns
    -------
    column_n : ndarray
        Steady state DNP trace at ``field_grid[n]``, divided by
        the thermal equilibrium reference.
    """

    # Localise parameter arrays
    # KEEP: 78af43e6aa537ebb38853d
    localpar = copy.deepcopy(parameters)
    localsys = copy.deepcopy(sys)

    # Set the magnet field
    localsys['magnet'] = field_grid[n]

    # Spinach housekeeping
    spin_system = create(localsys, inter)
    spin_system = basis(spin_system, bas)

    # Relevant operators and states
    localpar['coil'] = state(spin_system, 'Lz', '1H')
    localpar['mw_oper'] = operator(spin_system, 'Lx', 'E') / 2
    localpar['ez_oper'] = operator(spin_system, 'Lz', 'E')

    # Isotropic thermal equilibrium
    rho_eq = equilibrium(spin_system)

    # Steady state simulation
    # DIV: 49bf31ae7365843496ccef
    column = liquid(spin_system, dnp_freq_scan, localpar, 'esr')

    # Apply thermal equilibrium reference
    # DIV: 2fbc33bf2df2d671fb7aa1
    result = localpar['coil'].conj().T @ rho_eq
    coil_rho_eq = float(np.asarray(result).ravel()[0])
    return column / coil_rho_eq
