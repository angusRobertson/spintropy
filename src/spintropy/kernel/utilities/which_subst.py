"""
Finds out which substance hosts the specified spins;
throws an error if there is more than one. Syntax:

    subst = which_subst(spin_system, spins)

Parameters:

    spins - a list of non-negative integers, 0-based
            indices of the spins in question

Outputs:

    subst - a non-negative integer, a 0-based index
            into spin_system['chem']['parts']

Translated from which_subst.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=which_subst.m

"""

from __future__ import annotations

import numpy as np


def which_subst(
    spin_system: dict,
    spins: int | float | np.integer | np.floating | list | np.ndarray,
) -> int:
    """Finds the chemical substance that hosts the specified spins.

    Parameters
    ----------
    spin_system : dict
        Primary Spinach data structure. The chemical subsystem
        partition is read from spin_system['chem']['parts'], a
        list holding one list of 0-based spin indices per substance.
    spins : int or list or np.ndarray
        Spin indices, 0-based. A bare integer is accepted, as a
        list of one spin.

    Returns
    -------
    int
        Index, 0-based, of the substance hosting every listed spin.
    """

    # Check consistency
    _grumble(spin_system, spins)

    # A bare integer is a list of one spin
    spins_arr = np.atleast_1d(np.asarray(spins))

    # Find the substances hosting specified spins
    parts = spin_system['chem']['parts']
    subst_mask = np.array([bool(np.any(np.isin(spins_arr, part))) for part in parts], dtype=bool)

    # Only one substance is permitted
    n_hosts = np.count_nonzero(subst_mask)
    if n_hosts > 1:
        raise ValueError('spin list crosses chemical boundaries.')
    elif n_hosts == 0:
        raise ValueError('spins do not belong to any substance.')

    # Get substance number
    # DIV: 6f903a91e4a746809e5f27
    subst = int(np.nonzero(subst_mask)[0][0])

    # Confirm that all spins are in the same substance
    if not np.all(np.isin(spins_arr, parts[subst])):
        raise ValueError('spin list crosses chemical boundaries.')

    return subst


def _grumble(
    spin_system: dict,
    spins: int | float | np.integer | np.floating | list | np.ndarray,
) -> None:
    """Consistency enforcement for which_subst inputs.

    Parameters
    ----------
    spin_system : dict
        Primary Spinach data structure; only the spin count is read.
    spins : int or list or np.ndarray
        Must be a vector of non-negative whole numbers without
        repetitions, none of them beyond the last spin of the system.
    """

    # The dtype must be real and numeric, so a logical, a character and a
    # complex-typed argument are all rejected by type alone
    spins_arr = np.atleast_1d(np.asarray(spins))
    is_numeric = np.issubdtype(spins_arr.dtype, np.number) and not np.issubdtype(spins_arr.dtype, np.complexfloating)

    # A vector is one-dimensional, or two-dimensional with one size equal to one
    is_vector = (spins_arr.ndim == 1) or (spins_arr.ndim == 2 and 1 in spins_arr.shape)
    if (not is_numeric) or (not is_vector):
        raise ValueError('spins must be an array of non-negative integers.')

    # An infinite or NaN entry is not a whole number, so it is refused
    # DIV: cb909b6ad352467c0bb79a
    if not np.all(np.isfinite(spins_arr)):
        raise ValueError('spins must be an array of non-negative integers.')

    # Spin indices must be non-negative whole numbers
    # DIV: 87ae118204781730915140
    if np.any(np.mod(spins_arr, 1) != 0) or np.any(spins_arr < 0):
        raise ValueError('spins must be an array of non-negative integers.')

    # No spin may lie beyond the last spin of the system
    if np.any(spins_arr >= spin_system['comp']['nspins']):
        raise ValueError('spin number exceeds the total spin count.')

    # Spins may not be listed more than once
    if np.unique(spins_arr).size != spins_arr.size:
        raise ValueError('some spins are specified repeatedly.')
