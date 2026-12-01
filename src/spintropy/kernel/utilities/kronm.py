"""
Calculates (Q[0] (x) Q[1] (x) ... (x) Q[n-1]) @ x without
opening Kronecker products. Syntax:

    x = kronm(q, x)

Parameters:

    q - list of Kronecker term matrices

    x - a vector or a matrix of appropriate dimension

Output:

    x - a vector or a matrix of appropriate dimension

Translated from kronm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kronm.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.opium.opium import Opium


def kronm(q: list, x: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Efficient Kronecker product-vector multiply without forming
    the full Kronecker product.

    Computes (Q[0] (x) Q[1] (x) ... (x) Q[n-1]) @ x using
    tensor reshaping and sequential matrix multiplications.

    Parameters
    ----------
    q : list of np.ndarray or sps.spmatrix
        List of matrices whose Kronecker product is implied.

    x : np.ndarray or sps.spmatrix
        A vector or matrix of appropriate dimension.

    Returns
    -------
    x : np.ndarray
        The result of the Kronecker product applied to x.
    """

    # Check consistency
    _grumble(q, x)

    # Number of matrices in q
    nmats = len(q)

    # Convert x to dense if sparse
    if sps.issparse(x):
        x = x.toarray()

    # Track whether input was 1D (for return shape)
    was_1d = x.ndim == 1

    # Ensure x is 2D
    if was_1d:
        x = x.reshape(-1, 1)

    # The caller's array, which is never written and never returned
    caller_x = x

    # Number of columns in x
    ncols = x.shape[1]

    # Row and column counts in q, in reverse order
    row_dims = np.zeros(nmats, dtype=int)
    col_dims = np.zeros(nmats, dtype=int)
    for n in range(nmats):
        row_dims[n], col_dims[n] = q[nmats - 1 - n].shape

    # An empty list, a dimension of one, a list of opia alone, or one column through one factor and opia alone,
    # takes the algorithm as it stood
    # KEEP: a473766d0158b1050e9fea
    if (
        nmats == 0
        or min(row_dims) == 1
        or min(col_dims) == 1
        or all(isinstance(mat, Opium) for mat in q)
        or (ncols == 1 and nmats >= 3 and not sps.issparse(q[0]) and all(_is_plain_opium(mat) for mat in q[1:]))
    ):
        return _kronm_by_permutation(q, caller_x.ravel() if was_1d else caller_x)

    # Dimension map for x
    x_dims = np.concatenate([col_dims, [ncols]])

    # Reshape into the map, in column-major order: a view of x whose axes are the map's
    x = np.reshape(x, x_dims, order='F')

    # Whether x is taken to be a new array, which a later opium may then overwrite
    owned = False

    # Run the products
    for n in range(nmats):
        # Index into q (reversed traversal)
        mat = q[nmats - 1 - n]

        # An opium scales every element where it lies; a subclass with a product of its own takes that
        # DIV: 0c3b78410487eb9d5380d8
        if _is_plain_opium(mat):
            if owned and np.result_type(mat.coeff, x) == x.dtype:
                np.multiply(mat.coeff, x, out=x)
            else:
                x = mat.coeff * x
                owned = True
            continue

        # The other dimensions, in column-major order of the map
        others = [d for d in range(len(x_dims)) if d != n]
        total = int(np.prod(x_dims))

        # A sparse factor reads its operand in row-major order, so gather it that way
        # DIV: 10799047284f9344084266
        if sps.issparse(mat):
            gathered = np.ascontiguousarray(np.transpose(x, [n] + others[::-1]))
            operand = gathered.reshape(col_dims[n], total // col_dims[n])

        # Any other factor gets the column-major operand it always had
        else:
            operand = np.reshape(np.transpose(x, [n] + others), (col_dims[n], total // col_dims[n]), order='F')

        # Run multiplication and update dimension map
        product = _mat_mul(mat, operand)
        x_dims[n] = row_dims[n]

        # Split the product's columns into the other dimensions, a view whatever its layout
        split = product.reshape([row_dims[n]] + [x_dims[d] for d in others[::-1]])

        # Put the current dimension back, as a view in the map's axis order
        order = [n] + others[::-1]
        inv_order = [0] * len(order)
        for k, d in enumerate(order):
            inv_order[d] = k
        x = np.transpose(split, inv_order)

        # A product that owns its data, and is not the caller's array, is taken to be a new one
        owned = bool(product.flags.owndata) and not np.may_share_memory(product, caller_x)

    # Return to output dimensions, never as a view of the caller's array
    x = np.reshape(x, (int(np.prod(row_dims)), ncols), order='F')
    if np.may_share_memory(x, caller_x):
        x = x.copy(order='F')

    # Preserve input dimensionality
    if was_1d:
        x = x.ravel()

    return x


def _is_plain_opium(mat) -> bool:
    """Whether a factor is an opium whose product is Opium's own."""

    # A subclass with a product of its own is not plain
    return isinstance(mat, Opium) and type(mat).__matmul__ is Opium.__matmul__


def _kronm_by_permutation(q: list, x: np.ndarray | sps.spmatrix) -> np.ndarray:
    """kronm as it stood: every product handed a column-major operand, and rolled back up after it."""

    # Number of matrices in q
    nmats = len(q)

    # Convert x to dense if sparse
    if sps.issparse(x):
        x = x.toarray()

    # Track whether input was 1D (for return shape)
    was_1d = x.ndim == 1

    # Ensure x is 2D
    if was_1d:
        x = x.reshape(-1, 1)

    # Number of columns in x
    ncols = x.shape[1]

    # Row and column counts in q, in reverse order
    row_dims = np.zeros(nmats, dtype=int)
    col_dims = np.zeros(nmats, dtype=int)
    for n in range(nmats):
        row_dims[n], col_dims[n] = q[nmats - 1 - n].shape

    # Dimension map for x
    x_dims = np.concatenate([col_dims, [ncols]])

    # Reshape into the map, in column-major order
    x = np.reshape(x, x_dims, order='F')

    # Run the products
    for n in range(nmats):
        # Index into q (reversed traversal)
        q_idx = nmats - 1 - n

        # If our dimension is first, do not permute
        if n == 0:
            # Unroll other dimensions
            first_dim = x_dims[0]
            other_prod = int(np.prod(x_dims) // first_dim)
            x = np.reshape(x, (first_dim, other_prod), order='F')

            # Run multiplication and update dimension map
            x = _mat_mul(q[nmats - 1], x)
            x_dims[0] = row_dims[0]

            # Roll other dimensions back up
            x = np.reshape(x, x_dims, order='F')

        # Otherwise, permute is unavoidable
        else:
            # Bring forward n-th dimension
            dims = list(range(len(x_dims)))
            dims.pop(n)
            dims = [n] + dims
            x = np.transpose(x, dims)

            # Unroll other dimensions
            total = x.size
            x = np.reshape(x, (col_dims[n], total // col_dims[n]), order='F')

            # Run multiplication and update dimension map
            x = _mat_mul(q[q_idx], x)
            x_dims[n] = row_dims[n]

            # Roll other dimensions back up
            new_shape = [row_dims[n]] + [x_dims[d] for d in dims[1:]]
            x = np.reshape(x, new_shape, order='F')

            # Put the current dimension back (inverse permutation)
            inv_dims = [0] * len(dims)
            for k, d in enumerate(dims):
                inv_dims[d] = k
            x = np.transpose(x, inv_dims)

    # Return to output dimensions
    x = np.reshape(x, (int(np.prod(row_dims)), ncols), order='F')

    # Preserve input dimensionality
    if was_1d:
        x = x.ravel()

    return x


def _mat_mul(mat: np.ndarray | sps.spmatrix, vec: np.ndarray) -> np.ndarray:
    """Multiply a matrix (sparse, dense, Polyadic, or Opium) by a dense matrix.

    Parameters
    ----------
    mat : np.ndarray, sps.spmatrix, or matmul-supporting object
        The left-hand matrix factor.

    vec : np.ndarray
        The right-hand dense matrix factor.

    Returns
    -------
    np.ndarray
        The dense result of mat @ vec.
    """
    if sps.issparse(mat):
        return mat.dot(vec)
    result = mat @ vec
    if not isinstance(result, np.ndarray):
        result = np.asarray(result)
    return result


def _grumble(q: list, x: np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for kronm function inputs."""

    # q must be a list
    if not isinstance(q, (list, tuple)):
        raise ValueError('Q must be a cell array.')

    # Each element of q must be a matrix (ndarray, sparse, Polyadic, Opium, etc.)
    # DIV: 6f2ba1fd7a94ad60e04c11
    for mat in q:
        if not hasattr(mat, 'shape') or not hasattr(mat, '__matmul__'):
            raise ValueError('Q must be a cell array of matrices.')
        if len(mat.shape) != 2:
            raise ValueError('Q must be a cell array of matrices.')

    # x must be numeric
    if not isinstance(x, (np.ndarray, sps.spmatrix)):
        raise ValueError('x must be numeric.')
