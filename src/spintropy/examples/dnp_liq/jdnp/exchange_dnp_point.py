"""
One exchange-coupling point of the JDNP matching-condition scan: the parfor
loop body of the inner loop in fig_1_exch_and_field_scan.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The body serves one call site, and it is not shared with the two spatial-scan
bodies of fig_5_spatial_distribution. The microwave operator carries a factor
of one half here and does not there, the evolution time is read from
parameters['mw_dur'] rather than from t_evol, the microwave power and the
offset are added to the Hamiltonian in two separate statements rather than
in one, and the scanned quantity is an exchange coupling rather than a proton
coordinate.

The enclosing loop over the magnet field stays serial: it redraws the figure
once per row.

Syntax:

    dnp_nk = exchange_dnp_point(k, inter, exch_grid, sys, bas, parameters)

Parameters:

    k          - index of the exchange coupling
                 in exch_grid

    inter      - interaction specification of the
                 parent system; deep-copied before
                 the coupling table is replaced

    exch_grid  - exchange coupling grid, Hz

    sys        - spin system specification, carry-
                 ing the magnet field the enclos-
                 ing serial loop has set

    bas        - basis specification

    parameters - experiment parameters; mw_pwr,
                 mw_off and mw_dur are read

Outputs:

    dnp_nk     - proton DNP enhancement relative
                 to thermal equilibrium at this
                 exchange coupling

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np

from spintropy import assume, basis, create, equilibrium, evolution, hamiltonian, operator, relaxation, state


def exchange_dnp_point(k, inter, exch_grid, sys, bas, parameters):
    """
    Proton DNP enhancement at one inter-electron exchange coupling.

    Parameters
    ----------
    k : int
        Index of the exchange coupling in ``exch_grid``.

    inter : dict
        Interaction specification of the parent system. It is
        deep-copied here and never modified in place.

    exch_grid : ndarray
        Exchange coupling grid in Hz.

    sys : dict
        Spin system specification. ``sys['magnet']`` is set by the
        enclosing serial loop over the field grid and is read, not
        written, here.

    bas : dict
        Basis specification.

    parameters : dict
        Experiment parameters. ``mw_pwr``, ``mw_off`` and ``mw_dur``
        are read.

    Returns
    -------
    dnp_nk : float
        Proton DNP enhancement relative to thermal equilibrium at
        this exchange coupling.
    """

    # Localisation
    locinter = copy.deepcopy(inter)

    # Set the exchange coupling
    # KEEP: 74bc1e39e3a7dfe5da507e
    locinter['coupling']['scalar'] = [[None, None, None], [None, None, None], [None, None, None]]
    locinter['coupling']['scalar'][1][2] = exch_grid[k]

    # Spinach housekeeping
    spin_system = create(sys, locinter)
    spin_system = basis(spin_system, bas)

    # Relevant operators and states
    # KEEP: 417062cbaad2ba040c6aea
    E_mw = operator(spin_system, 'Lx', 'E') / 2
    Ez = operator(spin_system, 'Lz', 'E')

    # Isotropic thermal equilibrium
    rho_eq = equilibrium(spin_system)

    # Detection state
    Nz = state(spin_system, 'Lz', '1H')

    # Hamiltonian and relaxation superoperator
    H, _ = hamiltonian(assume(spin_system, 'esr'))
    R = relaxation(spin_system)

    # Add microwave operator
    # KEEP: 001548244948f645248935
    H = H + parameters['mw_pwr'] * E_mw

    # Add microwave offset
    H = H + parameters['mw_off'] * Ez

    # Run the time evolution
    rho = evolution(spin_system, H + 1j * R, [], rho_eq, parameters['mw_dur'], 1, 'final')

    # Compute the enhancement vs equilibrium
    numer = Nz.conj().T @ rho
    numer = numer.toarray() if hasattr(numer, 'toarray') else np.asarray(numer)
    denom = Nz.conj().T @ rho_eq
    denom = denom.toarray() if hasattr(denom, 'toarray') else np.asarray(denom)
    return np.real(numer.item()) / np.real(denom.item())
