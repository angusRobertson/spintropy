"""
One proton position in the Z=0 plane of the JDNP spatial scan: the parfor
loop body of the FIRST of the two inner loops in fig_5_spatial_distribution.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

This is the XY-plane sibling of xz_plane_dnp_point, and it is a separate body
rather than a mode of that one. The two parfor bodies of
fig_5_spatial_distribution differ only in the proton's position,
[X[n], Y[k], 0.0] here and [X[n], 0.0, Z[k]] there, and in the array each
fills, and a merged body would need a plane argument that the example does
not have.

The outer index n arrives as a broadcast argument rather than as the
precomputed scalar X[n]. The enclosing loop over X stays serial: it redraws
the left-hand panel once per row.

Syntax:

    xy_dnp_nk = xy_plane_dnp_point(k, parameters, inter, X, n, Y, sys, bas)

Parameters:

    k          - index of the proton Y coordinate
                 in Y

    parameters - experiment parameters; mw_pwr and
                 mw_off are read from this parent
                 dict, t_evol from the local copy

    inter      - interaction specification of the
                 parent system; deep-copied before
                 the proton coordinate is set

    X          - proton X coordinate grid, Angstrom

    n          - index of the proton X coordinate,
                 held by the enclosing serial loop

    Y          - proton Y coordinate grid, Angstrom

    sys        - spin system specification

    bas        - basis specification

Outputs:

    xy_dnp_nk  - proton DNP enhancement relative to
                 thermal equilibrium at this posi-
                 tion in the Z=0 plane

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np

from spintropy import assume, basis, create, equilibrium, evolution, hamiltonian, operator, relaxation, state


def xy_plane_dnp_point(k, parameters, inter, X, n, Y, sys, bas):
    """
    Proton DNP enhancement at one position in the Z=0 plane.

    Parameters
    ----------
    k : int
        Index of the proton Y coordinate in ``Y``.

    parameters : dict
        Experiment parameters. ``mw_pwr`` and ``mw_off`` are read from
        this parent dictionary and ``t_evol`` from the local copy.

    inter : dict
        Interaction specification of the parent system. It is
        deep-copied here and never modified in place.

    X : ndarray
        Proton X coordinate grid in Angstrom.

    n : int
        Index of the proton X coordinate, held by the enclosing
        serial loop.

    Y : ndarray
        Proton Y coordinate grid in Angstrom.

    sys : dict
        Spin system specification.

    bas : dict
        Basis specification.

    Returns
    -------
    xy_dnp_nk : float
        Proton DNP enhancement relative to thermal equilibrium at
        this position in the Z=0 plane.
    """

    # Localise arrays
    localpar = copy.deepcopy(parameters)
    localint = copy.deepcopy(inter)

    # Set proton position
    # KEEP: aa6178e94a516b9c159189
    localint['coordinates'][0] = np.array([X[n], Y[k], 0.0])

    # Spinach housekeeping
    spin_system = create(sys, localint)
    spin_system = basis(spin_system, bas)

    # Electron operators
    # KEEP: 0962ba80aa26e14e77cef7
    Ex = operator(spin_system, 'Lx', 'E')
    Ez = operator(spin_system, 'Lz', 'E')

    # Detection state
    Nz = state(spin_system, 'Lz', '1H')

    # Isotropic thermal equilibrium
    rho_eq = equilibrium(spin_system)

    # Hamiltonian and relaxation superoperator
    H, _ = hamiltonian(assume(spin_system, 'esr'))
    R = relaxation(spin_system)

    # Add microwave terms to the Hamiltonian
    # KEEP: 8a8c32adbf67b8add5e036
    H = H + parameters['mw_pwr'] * Ex + parameters['mw_off'] * Ez

    # Run the time evolution
    rho = evolution(spin_system, H + 1j * R, [], rho_eq, localpar['t_evol'], 1, 'final')

    # Get the DNP amplitude
    # KEEP: 69578c33d221dd2025b787
    numer = float(np.asarray(Nz.conj().T @ rho).ravel()[0])
    denom = float(np.asarray(Nz.conj().T @ rho_eq).ravel()[0])
    return np.real(numer / denom)
