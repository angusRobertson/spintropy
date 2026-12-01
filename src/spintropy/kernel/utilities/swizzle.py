"""
Flattens out nested index lists and outputs them as an array
of tuples in random order. This is useful for flattening nes-
ted loops for parallel processing. Syntax:

    tuples = swizzle(index_arrays)

Parameters:

    index_arrays  - a list of 1D arrays or lists of positive
                    integers

Outputs:

    tuples        - a 2D array of tuples in random order, with
                    tuples listed as rows

Translated from swizzle.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=swizzle.m

"""

from __future__ import annotations

import numpy as np


def swizzle(index_arrays: list) -> np.ndarray:
    """Generates all combinations of indices from nested lists, in random order.

    Parameters
    ----------
    index_arrays : list of array_like
        List of 1D arrays of positive integers.

    Returns
    -------
    ndarray
        2D array where each row is a tuple of indices, randomly shuffled.
    """

    # Check consistency
    _grumble(index_arrays)

    # Kronecker up the arrays
    tuples = np.asarray(index_arrays[0], dtype=int).reshape(-1, 1)
    for n in range(1, len(index_arrays)):
        arr = np.asarray(index_arrays[n], dtype=int).ravel()
        n_existing = tuples.shape[0]
        n_new = len(arr)

        # Replicate existing tuples for each new index value
        left = np.repeat(tuples, n_new, axis=0)

        # Tile new indices for each existing tuple
        right = np.tile(arr, n_existing).reshape(-1, 1)

        tuples = np.hstack([left, right])

    # Randomise the tuple list
    rng = np.random.default_rng()
    rng.shuffle(tuples, axis=0)

    return tuples


def _grumble(index_arrays: list) -> None:
    """Input validation for swizzle."""

    if not isinstance(index_arrays, list):
        raise ValueError('index_arrays must be a list of arrays.')
    for n in range(len(index_arrays)):
        arr = np.asarray(index_arrays[n])
        if not np.isrealobj(arr) or arr.ndim != 1 or np.any(arr != arr.astype(int)) or np.any(arr < 1):
            raise ValueError('elements of index_arrays must be 1D arrays of positive integers.')
