"""
Makes isotope replacements in the input structures. All interactions
are automatically scaled as necessary. Syntax:

    sys, inter = isoswap(sys, inter, spins, new_iso)

Parameters:

    sys, inter  - Spinach input data structures (dicts)

    spins       - a list of integers specifying spin numbers

    new_iso     - character string specifying the new isotope

Output:

    sys, inter  - Spinach input data structures (dicts)

Note: quadratic and higher order couplings are wiped and a warning
      is printed - those are not transferable.

Translated from isoswap.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=isoswap.m

"""

from __future__ import annotations

import copy

import numpy as np
from spintropy import spin


def isoswap(sys: dict, inter: dict, spins: list | np.ndarray, new_iso: str) -> tuple[dict, dict]:
    """Makes isotope replacements and scales interactions.

    Parameters
    ----------
    sys : dict
        System specification dict, must contain 'isotopes' key.
    inter : dict
        Interactions data structure dict.
    spins : list or np.ndarray
        Spin indices (0-based) to replace.
    new_iso : str
        Character string specifying the new isotope.

    Returns
    -------
    sys : dict
        Updated system specification.
    inter : dict
        Updated interactions data structure.
    """

    # Check consistency
    _grumble(sys, inter, spins, new_iso)

    # Localise the input structures before writing into them
    sys = copy.deepcopy(sys)
    inter = copy.deepcopy(inter)

    # Ensure spins is a flat array
    spins = np.atleast_1d(np.asarray(spins, dtype=int)).ravel()

    # Wipe quadratic couplings - eigensystem representation
    if 'coupling' in inter and 'eigs' in inter['coupling']:
        for n in spins:
            if inter['coupling']['eigs'][n][n] is not None and len(np.atleast_1d(inter['coupling']['eigs'][n][n])) > 0:
                inter['coupling']['eigs'][n][n] = None
                inter['coupling']['euler'][n][n] = None
                print(f'WARNING: quadratic coupling for spin {n + 1} wiped (not transferable).')

    # Wipe quadratic couplings - matrix representation
    if 'coupling' in inter and 'matrix' in inter['coupling']:
        for n in spins:
            if inter['coupling']['matrix'][n][n] is not None:
                inter['coupling']['matrix'][n][n] = None
                print(f'WARNING: quadratic coupling for spin {n + 1} wiped (not transferable).')

    # Wipe high-rank couplings
    if 'giant' in inter:
        for n in spins:
            if inter['giant']['coeff'][n] is not None and len(inter['giant']['coeff'][n]) > 0:
                inter['giant']['coeff'][n] = []
                inter['giant']['euler'][n] = []
                print(f'WARNING: high-rank coupling for spin {n + 1} wiped (not transferable).')

    # Loop over spins
    n_isotopes = len(sys['isotopes'])
    for n in spins:
        # Get the gamma ratio
        _, gamma_new, _ = spin(new_iso)
        _, gamma_old, _ = spin(sys['isotopes'][n])
        gamma_ratio = gamma_new / gamma_old

        # Loop over coupling partners
        for k in range(n_isotopes):
            if k == n:
                continue

            # Scale eigensystem representation
            if 'coupling' in inter and 'eigs' in inter['coupling']:
                if inter['coupling']['eigs'][n][k] is not None:
                    inter['coupling']['eigs'][n][k] = gamma_ratio * np.asarray(inter['coupling']['eigs'][n][k])
                if inter['coupling']['eigs'][k][n] is not None:
                    inter['coupling']['eigs'][k][n] = gamma_ratio * np.asarray(inter['coupling']['eigs'][k][n])

            # Scale matrix representation
            if 'coupling' in inter and 'matrix' in inter['coupling']:
                if inter['coupling']['matrix'][n][k] is not None:
                    inter['coupling']['matrix'][n][k] = gamma_ratio * np.asarray(inter['coupling']['matrix'][n][k])
                if inter['coupling']['matrix'][k][n] is not None:
                    inter['coupling']['matrix'][k][n] = gamma_ratio * np.asarray(inter['coupling']['matrix'][k][n])

        # Replace the isotope string
        sys['isotopes'][n] = new_iso

    return sys, inter


def _grumble(sys: dict, inter: dict, spins: list | np.ndarray, new_iso: str) -> None:
    """Consistency enforcement for isoswap inputs."""
    if 'isotopes' not in sys:
        raise ValueError('isotope information missing from sys structure.')
    if not isinstance(inter, dict):
        raise ValueError('inter must be a Spinach interactions data structure.')
    spins_arr = np.atleast_1d(np.asarray(spins))
    if (
        not np.issubdtype(spins_arr.dtype, np.number)
        or not np.all(np.isreal(spins_arr))
        or spins_arr.ndim != 1
        or np.any(spins_arr != np.floor(spins_arr))
        or np.any(spins_arr >= len(sys['isotopes']))
    ):
        raise ValueError('spins must be a list of integer spin indices.')
    if not isinstance(new_iso, str):
        raise ValueError('new_iso must be a character string.')
