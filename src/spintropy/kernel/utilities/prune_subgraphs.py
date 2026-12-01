"""
Removes subgraphs that are contained entirely within
other subgraphs.

Syntax:

    subgraphs = prune_subgraphs(subgraphs)

Parameters:

    subgraphs - [ngraphs x nspins] logical array
                with 1 when a spin belongs to a
                subgraph and 0 otherwise

Outputs:

    subgraphs - [ngraphs x nspins] logical array
                with 1 when a spin belongs to a
                subgraph and 0 otherwise

Note: a subgraph is only removed when a STRICTLY larger subgraph
      contains it; two subgraphs holding exactly the same spins
      both survive, because neither is larger than the other.

Note: an empty subgraph is contained in every non-empty one, so it
      is removed as soon as any other subgraph has a spin in it; a
      table whose rows are all empty is returned unchanged.

Note: dfpt returns a sparse boolean matrix here, so sparse and
      dense boolean arrays are both accepted, and the container type
      of the input is preserved in the output.

Translated from prune_subgraphs.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=prune_subgraphs.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

# Rows of the overlap matrix per pass of the superset test
# DIV: f1ad72357ae86c47e72a67
_ROW_BLOCK = 1024


def prune_subgraphs(subgraphs: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Removes subgraphs that are contained entirely within other subgraphs.

    Parameters
    ----------
    subgraphs : numpy.ndarray or scipy sparse matrix
        Logical (boolean dtype) array of shape (ngraphs, nspins), True
        when a spin belongs to a subgraph and False otherwise.

    Returns
    -------
    numpy.ndarray or scipy sparse matrix
        The same array with every subgraph that is a strict subset of a
        larger subgraph removed. Surviving rows keep their order, and the
        container type of the input is preserved.
    """

    # Check consistency
    _grumble(subgraphs)

    # Ignore trivial cases, handing the caller's own object straight back
    # DIV: 0fcf90114027cb2b356c92
    if subgraphs.ndim < 2 or subgraphs.shape[0] < 2 or subgraphs.shape[1] < 2:
        return subgraphs

    # Promote to integers before multiplying, because numpy's boolean matmul is
    # a logical OR of logical ANDs rather than a count of common spins
    # DIV: bb7f1cfe0be1c52b3607ee
    membership = sps.csr_matrix(subgraphs).astype(np.int32)
    transpose = membership.T.tocsr()

    # Count spins in each subgraph
    spin_counts = np.asarray(membership.sum(axis=1)).ravel()
    pruned = np.zeros(membership.shape[0], dtype=bool)

    # Get subgraph overlap matrix, and check for supersets, one block of its rows at
    # a time and only at its stored entries, since a superset of a non-empty subgraph
    # shares every one of its spins and so can never sit at a structural zero
    # DIV: 76af326f4f4cd35164e276
    for first in range(0, membership.shape[0], _ROW_BLOCK):
        last = min(first + _ROW_BLOCK, membership.shape[0])
        overlaps = (membership[first:last] @ transpose).tocsr()
        rows = first + np.repeat(np.arange(last - first), np.diff(overlaps.indptr))
        cols = overlaps.indices
        supersets = (overlaps.data == spin_counts[rows]) & (spin_counts[cols] > spin_counts[rows])
        pruned[rows[supersets]] = True

    # An empty subgraph is inside every non-empty one, and the overlap matrix
    # holds no entry to say so
    # DIV: 756c60b7eb4cadaaaba38b
    if spin_counts.max() > 0:
        pruned[spin_counts == 0] = True

    # Do the pruning, saying which container refused rather than letting scipy
    # raise from inside a format it never claimed to support
    # DIV: fe54928f46fefb1b98f30f
    try:
        subgraphs = subgraphs[~pruned, :]
    except (TypeError, NotImplementedError) as problem:
        raise ValueError(
            "subgraphs of sparse format '"
            + getattr(subgraphs, 'format', type(subgraphs).__name__)
            + "' does not support boolean row indexing; convert it to csr or csc first."
        ) from problem

    return subgraphs


def _grumble(subgraphs: np.ndarray | sps.spmatrix) -> None:
    """Input validation for prune_subgraphs.

    Parameters
    ----------
    subgraphs : numpy.ndarray or scipy sparse matrix
        Must be a logical (boolean dtype) array of at most two dimensions.
    """

    # A boolean array, dense or sparse, is a logical array, and a bare
    # Python bool is not an array here
    # DIV: 258c24c9755b4081b570a8
    if not (isinstance(subgraphs, np.ndarray) or sps.issparse(subgraphs)):
        raise ValueError('subgraphs must be a logical array.')
    if subgraphs.dtype != bool:
        raise ValueError('subgraphs must be a logical array.')

    # The overlap product is defined for two dimensions only, and numpy would
    # silently batch it over more
    # DIV: bfca008e755c0ce3d42e0a
    if subgraphs.ndim > 2:
        raise ValueError('subgraphs must be a logical array of at most two dimensions.')
