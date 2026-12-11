"""
Converts a polyadic representation of a matrix into a full mat-
rix. Syntax:

    answer = full(p)

The function opens up all the Kronecker products and uses full
arithmetic throughout even if some cores are sparse.

Parameters:

    p - a Polyadic object

Outputs:

    answer - a full matrix (numpy ndarray)

Translated from @polyadic/full.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/full.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import copy

import numpy as np
import scipy.sparse as sps

if TYPE_CHECKING:
    from spintropy import Polyadic


def full(p: Polyadic) -> np.ndarray:
    """Convert a polyadic to a full (dense) matrix.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    np.ndarray
        The full matrix represented by the polyadic.
    """
    from spintropy import Polyadic

    # Deep copy to avoid mutating input (Python reference semantics)
    p = copy.deepcopy(p)

    # Process nested polyadics in cores
    for n in range(len(p.cores)):
        for k in range(len(p.cores[n])):
            if callable(p.cores[n][k]):
                raise ValueError('function handle cores cannot be materialised.')
            if isinstance(p.cores[n][k], Polyadic):
                p.cores[n][k] = full(p.cores[n][k])
    for n in range(len(p.prefix)):
        if isinstance(p.prefix[n], Polyadic):
            p.prefix[n] = full(p.prefix[n])
    for n in range(len(p.suffix)):
        if isinstance(p.suffix[n], Polyadic):
            p.suffix[n] = full(p.suffix[n])

    # Find the core dimensions
    nrows = int(np.prod([_get_shape(x)[0] for x in p.cores[0]]))
    ncols = int(np.prod([_get_shape(x)[1] for x in p.cores[0]]))

    # Preallocate the answer
    answer = np.zeros((nrows, ncols), dtype=complex)

    # Loop over the sum
    for n in range(len(p.cores)):
        # Compute the polyadic: Kronecker product of all cores in this term
        term = _first_core_dense(p.cores[n][0])
        for k in range(1, len(p.cores[n])):
            term = np.kron(term, _to_dense(p.cores[n][k]))
        answer = answer + term

    # Multiply by prefixes (from innermost to outermost)
    for n in range(len(p.prefix) - 1, -1, -1):
        answer = _to_dense(p.prefix[n]) @ answer

    # Multiply by suffixes
    for n in range(len(p.suffix)):
        answer = answer @ _to_dense(p.suffix[n])

    # Make sure the result is full and cast to real if appropriate
    if np.all(answer.imag == 0):
        answer = answer.real

    return answer


def _first_core_dense(obj: object) -> np.ndarray:
    """Densify the leading core of a term, an Opium through its own full overload."""
    from spintropy import Opium
    from spintropy.kernel.overloads.opium.full import full as opium_full

    # KEEP: 27d0b0f1a5c8e4b96d3a71
    if isinstance(obj, Opium):
        return opium_full(obj)

    return _to_dense(obj)


def _get_shape(obj: np.ndarray | sps.spmatrix | complex) -> tuple[int, int]:
    """Row and column count of a core, a scalar counting as 1x1."""
    if hasattr(obj, 'shape'):
        return obj.shape
    # Scalar
    return (1, 1)


def _to_dense(obj: np.ndarray | sps.spmatrix | complex) -> np.ndarray:
    """Convert any matrix-like object to a dense numpy array."""
    from spintropy import Opium

    if isinstance(obj, Opium):
        return obj.to_dense()
    if sps.issparse(obj):
        return obj.toarray()
    if isinstance(obj, np.ndarray):
        return np.array(obj, dtype=complex) if not np.iscomplexobj(obj) else obj
    # Scalar
    return np.array([[obj]], dtype=complex)
