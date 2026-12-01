"""
Sparse block diagonal matrix from a stack of matrix blocks.
Syntax:

    S = sp_block_diag(A)
    S = sp_block_diag(A, B, C, ...)

Parameters:

    A       - a floating point array; in the first syntax, the
              first two dimensions are matrix dimensions and the
              remaining dimensions enumerate the blocks

    A,B,C   - floating point matrices to be placed on the block
              diagonal in the second syntax

Outputs:

    S       - sparse block diagonal matrix

Translated from sp_block_diag.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sp_block_diag.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def _as_matlab_matrix(block: np.ndarray, position: int) -> np.ndarray:
    """Give an array at least two dimensions, refusing to guess an orientation.

    # DIV: 5a1f83c0e2b7d94168ac35
    """
    # A scalar or a size-one array is a 1x1 either way, so there is nothing to guess
    if block.ndim == 0 or (block.ndim == 1 and block.size == 1):
        return block.reshape(1, 1)

    # A 1-D vector reads equally as a 1xN row and an Nx1 column, which lay out as
    # different block-diagonal matrices, so refuse rather than pick one silently
    if block.ndim == 1:
        raise ValueError(
            f'argument {position} is a one-dimensional array of {block.size} elements, which MATLAB '
            f'cannot express: it is equally a 1x{block.size} row and a {block.size}x1 column, and '
            f'sp_block_diag lays those out as different block-diagonal matrices. Pass the shape you '
            f'mean, either reshape(1, -1) for a row or reshape(-1, 1) for a column.'
        )

    return block


def sp_block_diag(*args: int | float | complex | np.number | np.ndarray | sps.spmatrix) -> sps.csc_matrix:
    """Sparse block diagonal matrix from a stack of matrix blocks.

    Parameters
    ----------
    *args : numpy.ndarray or scipy.sparse matrix or numeric scalar
        With a single argument, an array whose first two dimensions are the
        matrix dimensions and whose remaining dimensions enumerate the blocks.
        With several arguments, the matrices to be placed on the block
        diagonal, in the order supplied.

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse block diagonal matrix.
    """

    # Check consistency
    if len(args) == 0:
        raise ValueError('at least one input array must be supplied.')
    _grumble(*args)

    # Single input: block stack
    if len(args) == 1:
        # Get the array, with at least two dimensions
        # DIV: 33b6f2af005a0288ae0f11
        block_stack = args[0]
        if not sps.issparse(block_stack):
            block_stack = _as_matlab_matrix(np.asarray(block_stack), 1)

        # Get block dimensions
        nrows = block_stack.shape[0]
        ncols = block_stack.shape[1]
        block_dims = block_stack.shape

        # Trailing dimensions enumerate the blocks
        if len(block_dims) < 3:
            nblocks = 1
        else:
            nblocks = int(np.prod(block_dims[2:]))

        # A sparse array is two-dimensional, so it carries exactly one block
        # DIV: 88500a5c05791905683ff7
        if sps.issparse(block_stack):
            rows, cols, vals = _find(block_stack)
            blocks = np.zeros_like(rows)
        else:
            # Reshape higher dimensions into a block index
            block_stack = np.reshape(block_stack, (nrows, ncols, nblocks), order='F')

            # Get non-zero elements, walking the stack in column-major order
            elements = np.reshape(block_stack, (-1,), order='F')
            lin_idx = np.flatnonzero(elements)
            vals = elements[lin_idx]

            # Split the linear index into row, column and block subscripts
            rows, cols, blocks = np.unravel_index(lin_idx, (nrows, ncols, nblocks), order='F')

        # Assemble the matrix
        S = sps.csc_matrix(
            (vals, (rows + blocks * nrows, cols + blocks * ncols)),
            shape=(nrows * nblocks, ncols * nblocks),
        )

    else:
        # Count block dimensions, each block having at least two dimensions
        # DIV: 33b6f2af005a0288ae0f11
        nrows = np.zeros(len(args), dtype=int)
        ncols = np.zeros(len(args), dtype=int)
        block_list = []
        for n in range(len(args)):
            block = args[n]
            if not sps.issparse(block):
                block = _as_matlab_matrix(np.asarray(block), n + 1)
            block_list.append(block)
            nrows[n] = block.shape[0]
            ncols[n] = block.shape[1]

        # Compute offsets
        row_offsets = np.concatenate(([0], np.cumsum(nrows[:-1])))
        col_offsets = np.concatenate(([0], np.cumsum(ncols[:-1])))

        # Preallocate index lists
        rows = [None] * len(args)
        cols = [None] * len(args)
        vals = [None] * len(args)

        # Loop over blocks
        for n in range(len(args)):
            rows[n], cols[n], vals[n] = _find(block_list[n])
            rows[n] = rows[n] + row_offsets[n]
            cols[n] = cols[n] + col_offsets[n]

        # Assemble the matrix
        S = sps.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(int(np.sum(nrows)), int(np.sum(ncols))),
        )

    return S


def _find(block: np.ndarray | sps.spmatrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indices, column indices and values of the non-zero elements.

    For a dense argument the triples come out in column-major order. For a
    sparse argument they come out in whatever order the storage holds them,
    which is immaterial here because the only consumer is a sparse constructor.

    Parameters
    ----------
    block : numpy.ndarray or scipy.sparse matrix
        A two-dimensional array.

    Returns
    -------
    rows : numpy.ndarray
        Zero-based row index of each non-zero element.
    cols : numpy.ndarray
        Zero-based column index of each non-zero element.
    vals : numpy.ndarray
        Value of each non-zero element.
    """

    # Sparse input: drop any stored zero, which a scipy sparse array may hold
    # DIV: b42157ebf7068d65362bf6
    if sps.issparse(block):
        triples = block.tocoo()
        nonzero = triples.data != 0
        return triples.row[nonzero], triples.col[nonzero], triples.data[nonzero]

    # Dense input: walk the block in column-major order
    elements = np.reshape(block, (-1,), order='F')
    lin_idx = np.flatnonzero(elements)
    rows, cols = np.unravel_index(lin_idx, block.shape, order='F')

    return rows, cols, elements[lin_idx]


def _is_float(block: object) -> bool:
    """Whether a candidate block has a numeric type.

    The test reads the type of the block rather than its value.

    Parameters
    ----------
    block : object
        Candidate block, of any type.

    Returns
    -------
    bool
        True when the argument carries a non-boolean numeric dtype.
    """

    # Only arrays, sparse arrays and numeric scalars carry a numeric type, and a list does not
    # DIV: 7f3061fe8022823be1ec70
    if sps.issparse(block) or isinstance(block, np.ndarray):
        dtype = block.dtype
    elif isinstance(block, (int, float, complex, np.number)):
        dtype = np.asarray(block).dtype
    else:
        return False

    # A bool gets through the scalar test above as an int, but its dtype is not numeric
    return bool(np.issubdtype(dtype, np.number))


def _is_matrix(block: object) -> bool:
    """Whether a candidate block is a matrix.

    A numpy scalar and a numpy vector both count as matrices; only three
    dimensions and above do not.

    Parameters
    ----------
    block : object
        Candidate block that has already passed the numeric type test.

    Returns
    -------
    bool
        True when the argument has at most two dimensions.
    """

    # Sparse arrays are two-dimensional by construction
    if sps.issparse(block):
        return True

    return bool(np.asarray(block).ndim <= 2)


def _grumble(*args: object) -> None:
    """Consistency enforcement for sp_block_diag inputs.

    Parameters
    ----------
    *args : object
        The blocks supplied by the caller.
    """

    # Every input must be a floating point array, and with more than one
    # input every input must also be a matrix
    for n in range(len(args)):
        if not _is_float(args[n]):
            raise ValueError('all inputs must be double or single arrays.')
        if (len(args) > 1) and (not _is_matrix(args[n])):
            raise ValueError('with multiple inputs, all inputs must be matrices.')
