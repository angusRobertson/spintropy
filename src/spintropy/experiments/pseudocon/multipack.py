"""
Packs multipole moments from a linear stream into a list of arrays
arranged by ranks. Syntax:

    Ilm = multipack(ranks, moments)

Parameters:

    ranks   - array of spherical ranks present, e.g. [0, 1, 2]

    moments - vector of multipole moments arranged in a linear stream

Outputs:

    Ilm     - list of arrays corresponding to the multipole moments
              defined in http://dx.doi.org/10.1039/c6cp05437d

                for L=0, one element

                for L=1, three elements

                for L=2, five elements

              et cetera.

Translated from multipack.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=multipack.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Suturina2016', 'Distributed model of mobile spin label PCS')
def multipack(ranks: np.ndarray | list, moments: np.ndarray | list) -> list[np.ndarray]:
    """Packs multipole moments from a linear stream into rank-sorted list.

    Parameters
    ----------
    ranks : array_like
        Array of spherical ranks present.
    moments : array_like
        Linear stream of multipole moments.

    Returns
    -------
    Ilm : list of np.ndarray
        List of arrays corresponding to multipole moments for each rank.
    """

    # Check consistency
    _grumble(ranks, moments)

    # A single rank is a one-element row, however numpy spells it
    ranks = np.asarray(ranks, dtype=int)
    if ranks.size == 1:
        ranks = ranks.reshape(1)
    moments = np.atleast_1d(moments)

    # Unpack the ranks
    Ilm = []
    current_position = 0
    for k in range(len(ranks)):
        n_elements = 2 * ranks[k] + 1
        Ilm.append(moments[current_position : current_position + n_elements].copy())
        current_position += n_elements

    return Ilm


def _grumble(ranks: np.ndarray | list, moments: np.ndarray | list) -> None:
    """Consistency enforcement for multipack."""
    ranks_arr = np.atleast_1d(ranks)
    if (not np.isrealobj(ranks_arr)) or np.any(ranks_arr % 1 != 0) or np.any(ranks_arr < 0):
        raise ValueError('the elements of ranks must be unique non-negative integers.')
    if len(np.unique(ranks_arr)) != len(ranks_arr):
        raise ValueError('the elements of ranks must be unique non-negative integers.')
    moments_arr = np.asarray(moments)
    if not np.issubdtype(moments_arr.dtype, np.number):
        raise ValueError('moments must be numeric.')
    if moments_arr.size != int(np.sum(2 * ranks_arr + 1)):
        raise ValueError('the number of entries in moments does not match the declared ranks.')
