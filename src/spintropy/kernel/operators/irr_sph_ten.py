"""
Single-spin irreducible spherical tensor operators T(k,m). The
resulting spherical tensors are normalised in such a way as to
obey the following commutation relation:

                        [Lz,T_km] = m*T_km

Syntax:

                       T = irr_sph_ten(mult, k)

Parameters:

    mult - multiplicity of the spin in question

    k    - irreducible spherical tensor rank (optional)

Outputs:

    T    - a two-argument call returns a list of tensors of
           rank k in the order of decreasing projection. A
           single argument call produces tensors of all ranks
           and puts them into a list in the order of increas-
           ing rank, and decreasing projection within each
           rank.

Note: operator normalisation in spin dynamics is not a good
idea. The only way to make the formalism independent of the
spin quantum number is to impose identical commutation rela-
tions rather than equal matrix norms.

Translated from irr_sph_ten.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    hannah.hogben@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=irr_sph_ten.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import pauli


def irr_sph_ten(mult: int, k: int | None = None) -> list:
    """
    Single-spin irreducible spherical tensor operators T(k,m).

    Parameters
    ----------
    mult : int
        Multiplicity of the spin in question (positive integer).

    k : int, optional
        Irreducible spherical tensor rank. If not provided,
        tensors of all ranks from 0 to mult-1 are returned.

    Returns
    -------
    t : list of sparse matrices
        If k is provided: a list of (2*k+1) tensors of rank k
        in the order of decreasing projection.
        If k is not provided: a list of mult**2 tensors of all
        ranks in the order of increasing rank, and decreasing
        projection within each rank.
    """

    if k is None:
        # Validate: mult must be a positive integer
        _grumble_mult(mult)
        mult = int(mult)

        # Preallocate the answer
        t = [None] * (mult**2)

        # Fill in recursively for each rank
        for n in range(mult):
            sub = irr_sph_ten(mult, n)
            t[n**2 : (n + 1) ** 2] = sub

    else:
        # Validate inputs
        _grumble_mult_k(mult, k)
        mult = int(mult)
        k = int(k)

        if k > 0:
            # Get Pauli matrices
            big_l = pauli(mult)

            # Preallocate the list
            t = [None] * (2 * k + 1)

            # Raise L+ to the power k by binary powering, each new square multiplying from the left
            # KEEP: 5f489690e212272c3cd936
            lp_k = None
            lp_square = big_l['p']
            power_remaining = k
            while power_remaining > 0:
                if power_remaining % 2 == 1:
                    lp_k = lp_square if lp_k is None else lp_square @ lp_k
                power_remaining = power_remaining // 2
                if power_remaining > 0:
                    lp_square = lp_square @ lp_square

            # Get the top state: (-1)^k * 2^(-k/2) * (L+)^k
            # KEEP: 26a3ceb9b882654fa60a33
            t[0] = ((-1) ** k) * (1.0 / np.sqrt(2.0**k)) * lp_k

            # Apply sequential lowering using Racah's commutation rule, q running from k down to 1-k
            for n in range(1, 2 * k + 1):
                q = k - n + 1
                prefactor = 1.0 / np.sqrt((k + q) * (k - q + 1))
                t[n] = prefactor * (big_l['m'] @ t[n - 1] - t[n - 1] @ big_l['m'])

        else:
            # For zero rank, return a unit matrix
            t = [sps.eye(mult, dtype=complex, format='csc')]

    return t


def _grumble_mult(mult: int) -> None:
    """Input validation for single-argument irr_sph_ten call."""
    if not isinstance(mult, (int, float, np.integer, np.floating)):
        raise ValueError('mult must be a positive integer.')
    if not np.isscalar(mult):
        raise ValueError('mult must be a positive integer.')
    if not np.isfinite(mult):
        raise ValueError('mult must be a positive integer.')
    if mult < 1 or mult != int(mult):
        raise ValueError('mult must be a positive integer.')


def _grumble_mult_k(mult: int, k: int) -> None:
    """Input validation for two-argument irr_sph_ten call."""
    if not isinstance(mult, (int, float, np.integer, np.floating)):
        raise ValueError('mult must be a positive integer.')
    if not np.isscalar(mult) or not np.isfinite(mult):
        raise ValueError('mult must be a positive integer.')
    if mult < 1 or mult != int(mult):
        raise ValueError('mult must be a positive integer.')
    if not isinstance(k, (int, float, np.integer, np.floating)):
        raise ValueError('k must be an integer between 0 and mult-1.')
    if not np.isscalar(k) or not np.isfinite(k):
        raise ValueError('k must be an integer between 0 and mult-1.')
    if k < 0 or k >= mult or k != int(k):
        raise ValueError('k must be an integer between 0 and mult-1.')
