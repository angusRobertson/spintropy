"""
Replaces the isotropic parts of interaction tensors with user-
supplied values. This is useful for correcting DFT calculations,
where the anisotropy of the various spin interactions is usual-
ly satisfactory, but the isotropic part is not. Syntax:

    tensors = shift_iso(tensors, spin_numbers, new_iso)

Parameters:

    tensors      - a list of interaction tensors as 3x3 arrays

    spin_numbers - a list or array of integers containing the
                   indices of spins in the tensors list that
                   should have the isotropic parts replaced
                   (0-based indexing)

    new_iso      - a list or array containing the new isotro-
                   pic parts in the same order as the spin
                   indices listed in spin_numbers

Outputs:

    tensors      - a list of interaction tensors as 3x3 arrays

Translated from shift_iso.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=shift_iso.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mat2sphten, sphten2mat


def shift_iso(
    tensors: list[np.ndarray | None],
    spin_numbers: int | list[int] | np.ndarray,
    new_iso: int | float | np.integer | np.floating | list[int] | list[float] | np.ndarray,
) -> list[np.ndarray | None]:
    """Replaces isotropic parts of interaction tensors with new values.

    Parameters
    ----------
    tensors : list of ndarray
        List of 3x3 real interaction tensors.
    spin_numbers : array_like of int
        Indices (0-based) of spins whose isotropic parts are replaced.
    new_iso : array_like of float
        New isotropic values, same length as spin_numbers.

    Returns
    -------
    list of ndarray
        Updated list of interaction tensors.
    """

    # Wrap scalar arguments in lists
    if np.isscalar(spin_numbers):
        spin_numbers = [spin_numbers]  # type: ignore[list-item]
    if np.isscalar(new_iso):
        new_iso = [new_iso]

    # Check consistency
    _grumble(tensors, spin_numbers, new_iso)

    # Convert to arrays
    spin_numbers = np.asarray(spin_numbers, dtype=int)
    new_iso = np.asarray(new_iso, dtype=float)

    # Replace elements of a copy of the list, leaving the caller's list alone
    tensors = list(tensors)

    # Loop over the tensors
    for n in range(len(spin_numbers)):
        # Isolate the anisotropy
        _, rank1, rank2 = mat2sphten(tensors[spin_numbers[n]])

        # Rebuild with the new isotropic part (take real part
        # because sphten2mat uses complex intermediates)
        result = sphten2mat(None, rank1, rank2) + new_iso[n] * np.eye(3)
        tensors[spin_numbers[n]] = np.real(result)

    return tensors


def _grumble(
    tensors: list[np.ndarray | None],
    spin_numbers: int | list[int] | np.ndarray,
    new_iso: int | float | np.integer | np.floating | list[int] | list[float] | np.ndarray,
) -> None:
    """Input validation for shift_iso."""

    # Wrap scalar arguments in lists
    if np.isscalar(spin_numbers):
        spin_numbers = [spin_numbers]  # type: ignore[list-item]
    if np.isscalar(new_iso):
        new_iso = [new_iso]

    if not isinstance(tensors, list):
        raise ValueError('tensors parameter must be a list of real 3x3 arrays.')
    for t in tensors:
        if t is not None:
            if not isinstance(t, np.ndarray) or not np.isrealobj(t) or t.shape != (3, 3):
                raise ValueError('tensors parameter must be a list of real 3x3 arrays.')

    spin_numbers = np.asarray(spin_numbers)
    if not np.issubdtype(spin_numbers.dtype, np.integer) or np.any(spin_numbers < 0):
        raise ValueError('spin_numbers must be a sequence of non-negative integers.')
    if np.any(spin_numbers >= len(tensors)):
        raise ValueError('an index in spin_numbers is greater than the number of tensors supplied.')

    new_iso = np.asarray(new_iso)
    if not np.isrealobj(new_iso):
        raise ValueError('new_iso must be a sequence of real numbers.')
    if len(spin_numbers) != len(new_iso):
        raise ValueError('the number of elements in spin_numbers and new_iso must be the same.')
