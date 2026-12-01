"""
Graph partitioning module. Analyzes the system connectivity graph and
creates a list of all connected subgraphs of up to the user-specified
size by crawling the graph in all available directions. Syntax:

    subgraphs = dfpt(conmatrix, max_sg_size)

Parameters:

    conmatrix   - boolean array or sparse matrix of shape
                  (nspins, nspins) with True for connected
                  spins and False elsewhere

    max_sg_size - maximum connected subgraph size

Outputs:

    subgraphs   - sparse boolean matrix (csc_matrix) of shape
                  (n_subgraphs, nspins); each row contains True
                  for spins that belong to the subgraph and
                  False for spins that do not

Translated from dfpt.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    stst@uw.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dfpt.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def dfpt(conmatrix: np.ndarray | sps.spmatrix, max_sg_size: int) -> sps.csc_matrix:
    """Depth-first graph partitioning into connected subgraphs.

    Crawls the connectivity graph starting from each spin, growing
    subgraphs by one spin at each step, up to the specified maximum
    subgraph size. Returns all unique subgraphs found.

    Parameters
    ----------
    conmatrix : numpy.ndarray or scipy.sparse.spmatrix
        Boolean connectivity matrix of shape (nspins, nspins).
        Must be square. Entry [i, j] is True when spins i and j
        are connected.

    max_sg_size : int
        Maximum number of spins in a subgraph. Must be a
        positive integer.

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse boolean matrix of shape (n_subgraphs, nspins).
        Each row is a subgraph indicator: True at positions
        of spins belonging to that subgraph.
    """

    # Check consistency
    _grumble(conmatrix, max_sg_size)

    # Convert sparse input to dense boolean for efficient indexing
    if sps.issparse(conmatrix):
        conmatrix = np.asarray(conmatrix.toarray(), dtype=bool)
    else:
        conmatrix = np.asarray(conmatrix, dtype=bool)

    # Get the number of spins
    nspins = conmatrix.shape[1]

    # Start at each spin (each spin is a 1-element subgraph)
    # subgraphs is a 2D array where each row lists spin indices
    # in the subgraph; shape is (nspins, 1) initially
    subgraphs = np.arange(nspins, dtype=np.int32).reshape(-1, 1)

    # Crawl the graph, growing subgraphs one spin at a time
    for sg_size in range(2, max_sg_size + 1):
        # Preallocate grown set as a list of arrays
        grown_set = []

        # Loop over current subgraphs
        for n in range(subgraphs.shape[0]):
            # Get current subgraph (array of spin indices)
            subgraph = subgraphs[n, :]

            # Find spins reachable from current subgraph:
            # a spin is a neighbour if it is connected to any
            # spin in the current subgraph
            neighbours = np.any(conmatrix[:, subgraph], axis=1)

            # Exclude spins already in the subgraph
            neighbours[subgraph] = False

            # Get indices of neighbour spins
            neighbour_idx = np.where(neighbours)[0].astype(np.int32)

            # Grow in every direction
            if neighbour_idx.size == 0:
                # Isolated subgraphs: pad with last index (dummy)
                grown_set.append(np.hstack([subgraph, [subgraph[-1]]]).reshape(1, -1))

            else:
                # Subgraphs with neighbours: create one new subgraph
                # per neighbour by appending each neighbour
                tiled = np.tile(subgraph, (neighbour_idx.size, 1))
                grown_set.append(np.hstack([tiled, neighbour_idx.reshape(-1, 1)]))

        # Merge grown set into a single array
        subgraphs = np.vstack(grown_set)

        # Sort each row so that subgraph membership is order-independent
        subgraphs = np.sort(subgraphs, axis=1)

        # Remove duplicate subgraphs
        subgraphs = np.unique(subgraphs, axis=0)

    # Build sparse boolean output matrix from spin index lists
    n_subgraphs = subgraphs.shape[0]

    # Build row index: each subgraph index repeated max_sg_size times
    row_index = np.repeat(np.arange(n_subgraphs, dtype=np.int32), max_sg_size)

    # Build column index: flatten the subgraphs array
    col_index = subgraphs.ravel().astype(np.int32)

    # Construct sparse boolean matrix
    data = np.ones(row_index.size, dtype=bool)
    subgraphs_sparse = sps.csc_matrix((data, (row_index, col_index)), shape=(n_subgraphs, nspins), dtype=bool)

    return subgraphs_sparse


def _grumble(conmatrix: np.ndarray | sps.spmatrix, max_sg_size: int) -> None:
    """Consistency enforcement for dfpt inputs.

    Parameters
    ----------
    conmatrix : numpy.ndarray or scipy.sparse.spmatrix
        Must be a boolean square matrix.

    max_sg_size : int
        Must be a positive integer.
    """

    # Check conmatrix type and boolean nature
    if sps.issparse(conmatrix):
        if conmatrix.dtype != bool:
            raise ValueError('conmatrix must be a logical matrix.')
        if conmatrix.shape[0] != conmatrix.shape[1]:
            raise ValueError('conmatrix must be square.')
    elif isinstance(conmatrix, np.ndarray):
        if conmatrix.dtype != bool:
            raise ValueError('conmatrix must be a logical matrix.')
        if conmatrix.ndim != 2 or conmatrix.shape[0] != conmatrix.shape[1]:
            raise ValueError('conmatrix must be square.')
    else:
        raise ValueError('conmatrix must be a logical matrix.')

    # Check max_sg_size
    if not isinstance(max_sg_size, (int, np.integer)):
        raise ValueError('max_sg_size must be a real positive integer.')
    if max_sg_size < 1:
        raise ValueError('max_sg_size must be a real positive integer.')


# Psychologists call this "cognitive dissonance" - the ability to make a
# compelling, heartfelt case for one thing while doing another. Being able
# to pull off this sort of trick is an essential skill in many professions:
# "even if his message bore no relation to his actions, it expressed pre-
# cisely and succinctly what he should have been doing".
#
# The Economist
