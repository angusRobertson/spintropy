"""
A simple 1D bin packing algorithm. Collects the list of numbers
supplied into sublists that sum to the number that is smaller or
equal to the number specified. The algorithm is not optimal, but
it does the job. Syntax:

    bins = binpack(box_sizes, bin_size)

Parameters:

    box_sizes - a 1D array of box sizes (positive integers)

    bin_size  - an integer specifying the bin size

Outputs:

    bins      - a list of index arrays specifying boxes
                allocated into each bin (0-based indices)

Translated from binpack.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=binpack.m

"""

from __future__ import annotations

import numpy as np


def binpack(box_sizes: np.ndarray | list, bin_size: int) -> list[np.ndarray]:
    """Simple 1D bin packing algorithm.

    Parameters
    ----------
    box_sizes : np.ndarray or list
        A 1D array of positive integer box sizes.

    bin_size : int
        The maximum total size of a bin.

    Returns
    -------
    bins : list of np.ndarray
        A list of 0-based index arrays specifying which
        boxes are allocated into each bin.
    """

    # Check consistency
    _grumble(box_sizes, bin_size)

    # Work with numpy arrays
    box_sizes = np.asarray(box_sizes, dtype=int).copy()

    # Number the boxes
    box_index = np.arange(len(box_sizes))

    # Find boxes that are bigger than bins
    big_boxes = box_sizes > bin_size
    bins = [np.array([idx]) for idx in box_index[big_boxes]]
    box_sizes = box_sizes[~big_boxes]
    box_index = box_index[~big_boxes]

    # Pack the rest of the boxes
    while len(box_index) > 0:
        # Get enough boxes to fill the bin
        current_boxes = np.cumsum(box_sizes) <= bin_size

        # Stuff them into the bin
        bins.append(box_index[current_boxes])
        box_sizes = box_sizes[~current_boxes]
        box_index = box_index[~current_boxes]

    return bins


def _grumble(box_sizes: np.ndarray | list, bin_size: int) -> None:
    """Consistency enforcement for binpack inputs."""

    box_sizes = np.asarray(box_sizes)
    if (
        not np.isrealobj(box_sizes)
        or box_sizes.ndim != 1
        or np.any(box_sizes < 1)
        or not np.all(np.isfinite(box_sizes))
        or np.any(box_sizes % 1 != 0)
    ):
        raise ValueError('box_sizes must be a row vector of positive real integers.')

    if (
        not isinstance(bin_size, (int, np.integer, float))
        or not np.isreal(bin_size)
        or not np.isfinite(bin_size)
        or bin_size < 1
        or bin_size % 1 != 0
    ):
        raise ValueError('bin_size must be a positive real integer.')


# "Ford!" he said, "there's an infinite number of monkeys
# outside who want to talk to us about this script for
# Hamlet they've worked out."
#
# Douglas Adams, "The Hitchhiker's Guide to the Galaxy"
