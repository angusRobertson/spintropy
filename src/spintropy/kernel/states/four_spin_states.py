"""
Returns user-specified states for a system of four
spin-1/2 particles.

Syntax:

    rho = four_spin_states(spin_system, spins, spin_state)

Arguments:

    spins      - a list of four spin numbers (0-based)

    spin_state - one of the possible singlet-triplet product
                 states, see below

Outputs:

    rho     - a density matrix (Hilbert space) or
              a state vector (Liouville space)

Translated from four_spin_states.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ttheis@ncsu.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=four_spin_states.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state


def four_spin_states(
    spin_system: dict,
    spins: list[int],
    spin_state: str,
) -> np.ndarray | sps.spmatrix:
    """Returns user-specified states for a system of four spin-1/2
    particles."""

    # Check consistency
    _grumble(spin_system, spins, spin_state)

    # Convert spins to list for indexing
    sp = list(spins)

    # Component operators: four-spin
    XXXX = state(spin_system, ['Lx', 'Lx', 'Lx', 'Lx'], sp)
    XXYY = state(spin_system, ['Lx', 'Lx', 'Ly', 'Ly'], sp)
    XXZZ = state(spin_system, ['Lx', 'Lx', 'Lz', 'Lz'], sp)
    YYXX = state(spin_system, ['Ly', 'Ly', 'Lx', 'Lx'], sp)
    YYYY = state(spin_system, ['Ly', 'Ly', 'Ly', 'Ly'], sp)
    YYZZ = state(spin_system, ['Ly', 'Ly', 'Lz', 'Lz'], sp)
    ZZXX = state(spin_system, ['Lz', 'Lz', 'Lx', 'Lx'], sp)
    ZZYY = state(spin_system, ['Lz', 'Lz', 'Ly', 'Ly'], sp)
    ZZZZ = state(spin_system, ['Lz', 'Lz', 'Lz', 'Lz'], sp)

    # Component operators: three-spin
    XXEZ = state(spin_system, ['Lx', 'Lx', 'E', 'Lz'], sp)
    XXZE = state(spin_system, ['Lx', 'Lx', 'Lz', 'E'], sp)
    YYEZ = state(spin_system, ['Ly', 'Ly', 'E', 'Lz'], sp)
    YYZE = state(spin_system, ['Ly', 'Ly', 'Lz', 'E'], sp)
    ZZEZ = state(spin_system, ['Lz', 'Lz', 'E', 'Lz'], sp)
    ZZZE = state(spin_system, ['Lz', 'Lz', 'Lz', 'E'], sp)
    EZXX = state(spin_system, ['E', 'Lz', 'Lx', 'Lx'], sp)
    EZYY = state(spin_system, ['E', 'Lz', 'Ly', 'Ly'], sp)
    EZZZ = state(spin_system, ['E', 'Lz', 'Lz', 'Lz'], sp)
    ZEXX = state(spin_system, ['Lz', 'E', 'Lx', 'Lx'], sp)
    ZEYY = state(spin_system, ['Lz', 'E', 'Ly', 'Ly'], sp)
    ZEZZ = state(spin_system, ['Lz', 'E', 'Lz', 'Lz'], sp)

    # Component operators: two-spin
    EEXX = state(spin_system, ['E', 'E', 'Lx', 'Lx'], sp)
    EEYY = state(spin_system, ['E', 'E', 'Ly', 'Ly'], sp)
    EEZZ = state(spin_system, ['E', 'E', 'Lz', 'Lz'], sp)
    XXEE = state(spin_system, ['Lx', 'Lx', 'E', 'E'], sp)
    YYEE = state(spin_system, ['Ly', 'Ly', 'E', 'E'], sp)
    ZZEE = state(spin_system, ['Lz', 'Lz', 'E', 'E'], sp)
    EZEZ = state(spin_system, ['E', 'Lz', 'E', 'Lz'], sp)
    EZZE = state(spin_system, ['E', 'Lz', 'Lz', 'E'], sp)
    ZEEZ = state(spin_system, ['Lz', 'E', 'E', 'Lz'], sp)
    ZEZE = state(spin_system, ['Lz', 'E', 'Lz', 'E'], sp)

    # Component operators: one-spin
    EEEZ = state(spin_system, ['E', 'E', 'E', 'Lz'], sp)
    EEZE = state(spin_system, ['E', 'E', 'Lz', 'E'], sp)
    EZEE = state(spin_system, ['E', 'Lz', 'E', 'E'], sp)
    ZEEE = state(spin_system, ['Lz', 'E', 'E', 'E'], sp)

    # Component operators: unit state
    EEEE = state(spin_system, ['E', 'E', 'E', 'E'], sp)

    # Build the state
    if spin_state == 'S(x)S':
        # Singlet (x) singlet
        rho = (
            EEEE / 16
            - (EEXX + EEYY + EEZZ + XXEE + YYEE + ZZEE) / 4
            + XXXX
            + XXYY
            + XXZZ
            + YYXX
            + YYYY
            + YYZZ
            + ZZXX
            + ZZYY
            + ZZZZ
        )

    elif spin_state == 'S(x)TU':
        # Singlet (x) triplet-up
        rho = (
            EEEE / 16
            + (EEEZ + EEZE) / 8
            + (EEZZ - XXEE - YYEE - ZZEE) / 4
            - (XXEZ + XXZE + YYEZ + YYZE + ZZEZ + ZZZE) / 2
            - XXZZ
            - YYZZ
            - ZZZZ
        )

    elif spin_state == 'S(x)T0':
        # Singlet (x) triplet-middle
        rho = (
            EEEE / 16
            + (EEXX + EEYY - EEZZ - XXEE - YYEE - ZZEE) / 4
            - XXXX
            - XXYY
            + XXZZ
            - YYXX
            - YYYY
            + YYZZ
            - ZZXX
            - ZZYY
            + ZZZZ
        )

    elif spin_state == 'S(x)TD':
        # Singlet (x) triplet-down
        rho = (
            EEEE / 16
            - (EEEZ + EEZE) / 8
            + (EEZZ - XXEE - YYEE - ZZEE) / 4
            + (XXEZ + XXZE + YYEZ + YYZE + ZZEZ + ZZZE) / 2
            - XXZZ
            - YYZZ
            - ZZZZ
        )

    elif spin_state == 'TU(x)S':
        # Triplet-up (x) singlet
        rho = (
            EEEE / 16
            + (EZEE + ZEEE) / 8
            - (EEXX + EEYY + EEZZ - ZZEE) / 4
            - (EZXX + EZYY + EZZZ + ZEXX + ZEYY + ZEZZ) / 2
            - ZZXX
            - ZZYY
            - ZZZZ
        )

    elif spin_state == 'T0(x)S':
        # Triplet-middle (x) singlet
        rho = (
            EEEE / 16
            - (EEXX + EEYY + EEZZ - XXEE - YYEE + ZZEE) / 4
            - XXXX
            - XXYY
            - XXZZ
            - YYXX
            - YYYY
            - YYZZ
            + ZZXX
            + ZZYY
            + ZZZZ
        )

    elif spin_state == 'TD(x)S':
        # Triplet-down (x) singlet
        rho = (
            EEEE / 16
            - (EZEE + ZEEE) / 8
            - (EEXX + EEYY + EEZZ - ZZEE) / 4
            + (EZXX + EZYY + EZZZ + ZEXX + ZEYY + ZEZZ) / 2
            - ZZXX
            - ZZYY
            - ZZZZ
        )

    elif spin_state == 'TU(x)TU':
        # Triplet-up (x) triplet-up
        rho = (
            EEEE / 16
            + (EEEZ + EEZE + EZEE + ZEEE) / 8
            + (EEZZ + EZEZ + EZZE + ZEEZ + ZEZE + ZZEE) / 4
            + (EZZZ + ZEZZ + ZZEZ + ZZZE) / 2
            + ZZZZ
        )

    elif spin_state == 'T0(x)TU':
        # Triplet-middle (x) triplet-up
        rho = (
            EEEE / 16
            + (EEEZ + EEZE) / 8
            + (EEZZ + XXEE + YYEE - ZZEE) / 4
            + (XXEZ + XXZE + YYEZ + YYZE - ZZEZ - ZZZE) / 2
            + XXZZ
            + YYZZ
            - ZZZZ
        )

    elif spin_state == 'TD(x)TU':
        # Triplet-down (x) triplet-up
        rho = (
            EEEE / 16
            + (EEEZ + EEZE - EZEE - ZEEE) / 8
            + (EEZZ - EZEZ - EZZE - ZEEZ - ZEZE + ZZEE) / 4
            - (EZZZ + ZEZZ - ZZEZ - ZZZE) / 2
            + ZZZZ
        )

    elif spin_state == 'TU(x)T0':
        # Triplet-up (x) triplet-middle
        rho = (
            EEEE / 16
            + (EZEE + ZEEE) / 8
            + (EEXX + EEYY - EEZZ + ZZEE) / 4
            + (EZXX + EZYY - EZZZ + ZEXX + ZEYY - ZEZZ) / 2
            + ZZXX
            + ZZYY
            - ZZZZ
        )

    elif spin_state == 'T0(x)T0':
        # Triplet-middle (x) triplet-middle
        rho = (
            EEEE / 16
            + (EEXX + EEYY - EEZZ + XXEE + YYEE - ZZEE) / 4
            + XXXX
            + XXYY
            - XXZZ
            + YYXX
            + YYYY
            - YYZZ
            - ZZXX
            - ZZYY
            + ZZZZ
        )

    elif spin_state == 'TD(x)T0':
        # Triplet-down (x) triplet-middle
        rho = (
            EEEE / 16
            - (EZEE + ZEEE) / 8
            + (EEXX + EEYY - EEZZ + ZZEE) / 4
            - (EZXX + EZYY - EZZZ + ZEXX + ZEYY - ZEZZ) / 2
            + ZZXX
            + ZZYY
            - ZZZZ
        )

    elif spin_state == 'TU(x)TD':
        # Triplet-up (x) triplet-down
        rho = (
            EEEE / 16
            - (EEEZ + EEZE - EZEE - ZEEE) / 8
            + (EEZZ - EZEZ - EZZE - ZEEZ - ZEZE + ZZEE) / 4
            + (EZZZ + ZEZZ - ZZEZ - ZZZE) / 2
            + ZZZZ
        )

    elif spin_state == 'T0(x)TD':
        # Triplet-middle (x) triplet-down
        rho = (
            EEEE / 16
            - (EEEZ + EEZE) / 8
            + (EEZZ + XXEE + YYEE - ZZEE) / 4
            - (XXEZ + XXZE + YYEZ + YYZE - ZZEZ - ZZZE) / 2
            + XXZZ
            + YYZZ
            - ZZZZ
        )

    elif spin_state == 'TD(x)TD':
        # Triplet-down (x) triplet-down
        rho = (
            EEEE / 16
            - (EEEZ + EEZE + EZEE + ZEEE) / 8
            + (EEZZ + EZEZ + EZZE + ZEEZ + ZEZE + ZZEE) / 4
            - (EZZZ + ZEZZ + ZZEZ + ZZZE) / 2
            + ZZZZ
        )

    else:
        # Complain and bomb out
        raise ValueError('unknown spin state.')

    return rho


def _grumble(spin_system: dict, spins: list[int], spin_state: str) -> None:
    """Input validation for four_spin_states."""
    if not isinstance(spins, (list, np.ndarray)) or len(spins) != 4:
        raise ValueError('spins must be a list of four different integers.')
    spins_arr = np.asarray(spins)
    if (
        not np.all(np.isreal(spins_arr))
        or np.any(spins_arr < 0)
        or np.any(spins_arr != np.floor(spins_arr))
        or len(set(spins)) != len(spins)
    ):
        raise ValueError('spins must be a list of four different non-negative integers.')
    if np.any(spins_arr >= spin_system['comp']['nspins']):
        raise ValueError('index exceeds the number of spins in the system.')
    for s in spins:
        if spin_system['comp']['mults'][s] != 2:
            raise ValueError('all specified particles must have spin 1/2.')
    if not isinstance(spin_state, str):
        raise ValueError('spin_state must be a character string.')


# The canonical form of nostalgia, captured in the Portuguese
# loan-word "saudade", is longing for a past happiness that
# may have been entirely invented.
#
# Sam Leith, writing in
# The Spectator, 30 July 2022
