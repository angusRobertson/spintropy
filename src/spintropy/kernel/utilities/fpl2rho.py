"""
Returns the average of the spin state vector across the
spatial dimensions of the sample.

Syntax:

    rho = fpl2rho(rho, dims)

Parameters:

    rho   - Fokker-Planck state vector

    dims  - spatial dimensions of the
            Fokker-Planck problem, a
            vector of positive integers

Outputs:

    rho   - Liouville space state vector

Translated from fpl2rho.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fpl2rho.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def fpl2rho(
    rho: np.ndarray | sps.spmatrix,
    dims: np.ndarray | list[int],
) -> np.ndarray:
    """Returns the spatially averaged spin state vector."""

    # Check consistency
    _grumble(rho, dims)

    # Ensure numpy arrays
    dims = np.asarray(dims, dtype=int).ravel()

    # Handle sparse input by converting to dense
    if sps.issparse(rho):
        rho = rho.toarray()

    rho = np.asarray(rho)

    # Find out the stack size
    if rho.ndim == 1:
        stack_size = 1
        rho = rho.reshape(-1, 1)
    else:
        stack_size = rho.shape[1]

    # Expose the spin dimension
    spin_dim = rho.shape[0] // np.prod(dims)
    rho = rho.reshape((spin_dim, np.prod(dims), stack_size), order='F')

    # Average over the spatial coordinates
    rho = np.sum(rho, axis=1) / np.prod(dims)

    # Squeeze out singleton dimensions
    rho = np.squeeze(rho)

    return rho


def _grumble(
    rho: np.ndarray | sps.spmatrix,
    dims: np.ndarray | list[int],
) -> None:
    """Input validation for fpl2rho."""

    if sps.issparse(rho):
        # Sparse matrices are numeric by construction
        pass
    else:
        rho = np.asarray(rho)
        if not np.issubdtype(rho.dtype, np.number):
            raise ValueError('rho must be a numeric array.')

    dims = np.asarray(dims)
    dims_flat = dims.ravel()
    if (
        not np.issubdtype(dims.dtype, np.number)
        or not np.all(np.isreal(dims_flat))
        or np.any(dims_flat < 1)
        or np.any(dims_flat != np.round(dims_flat))
    ):
        raise ValueError('dims must be a row vector of real positive integers.')

    if sps.issparse(rho):
        n_elem = rho.shape[0] * rho.shape[1] if rho.ndim == 2 else rho.shape[0]
        # A sparse column vector holds shape[0] elements
        n_elem = rho.shape[0]
    else:
        rho_arr = np.asarray(rho)
        n_elem = rho_arr.size

    if n_elem % np.prod(dims_flat) != 0:
        raise ValueError('numel(rho) does not match space(x)spin Kronecker product.')


# I would like to die on Mars, just not on impact.
#
# Elon Musk
