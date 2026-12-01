"""
Creates an RCV (row-column-value storage) sparse matrix. Syntax:

    obj = Rcv(m)
    obj = Rcv(dim1, dim2)
    obj = Rcv(r, c, v, dim1, dim2)

Parameters:

    m      - a dense or a scipy.sparse matrix

    dim1   - number of rows

    dim2   - number of columns

    r      - row indices of non-zero entries

    c      - column indices of non-zero entries

    v      - values corresponding to entries in r and c

Outputs:

    obj    - an RCV sparse matrix object

Note: the properties are named row, col, val, num_rows, num_cols
      and is_gpu.

Translated from @rcv/rcv.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/rcv.m

"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import scipy.sparse as sps


class Rcv:
    """Row-column-value (RCV) sparse matrix storage.

    The three parallel arrays hold one entry per stored element;
    duplicate (row, col) pairs are permitted and are summed when
    the object is converted into a scipy.sparse matrix.

    Attributes
    ----------
    row : np.ndarray
        0-based row indices of the stored entries, 1-D, int64.
    col : np.ndarray
        0-based column indices of the stored entries, 1-D, int64.
    val : np.ndarray
        Stored values, 1-D, float64 or complex128.
    num_rows : int
        Number of rows in the matrix being represented.
    num_cols : int
        Number of columns in the matrix being represented.
    is_gpu : bool
        Flag marking the object as GPU-resident.
    """

    # Make numpy hand binary operations over to the methods below
    # DIV: 73649fc40b33fd1522738c
    __array_ufunc__ = None

    # The six properties of the class
    # DIV: 7cacda50cfd89aad1a2d43
    row: np.ndarray
    col: np.ndarray
    val: np.ndarray
    num_rows: int
    num_cols: int
    is_gpu: bool

    def __init__(self, *args: Any) -> None:

        # Check consistency
        _grumble(*args)

        if len(args) == 1:
            # Take the contents over if the input is already RCV
            # DIV: aadc6aaeaf5e8c897903a8
            if isinstance(args[0], Rcv):
                self.row = args[0].row.copy()
                self.col = args[0].col.copy()
                self.val = args[0].val.copy()
                self.num_rows = args[0].num_rows
                self.num_cols = args[0].num_cols
                self.is_gpu = args[0].is_gpu

            # Convert dense and scipy.sparse matrices to RCV
            elif _is_matrix(args[0]):
                # Preserve location
                self.is_gpu = _is_gpu_array(args[0])

                # Get non-zeroes
                self.row, self.col, self.val, shape = _find(args[0])

                # Get dimensions
                self.num_rows = shape[0]
                self.num_cols = shape[1]

            else:
                # Complain and bomb out
                # KEEP: a1891851a31a2b7529532b
                raise ValueError('input cannot be converted into RCV sparse format.')

        elif len(args) == 2:
            # Empty object with specified dimensions
            self.num_rows = _to_int_scalar(args[0])
            self.num_cols = _to_int_scalar(args[1])
            self.row = np.zeros(0, dtype=np.int64)
            self.col = np.zeros(0, dtype=np.int64)
            self.val = np.zeros(0, dtype=np.float64)
            self.is_gpu = False

        elif len(args) == 5:
            # Build an object from scratch
            self.row = _to_index_vector(args[0])
            self.col = _to_index_vector(args[1])
            self.val = _to_value_vector(args[2])
            self.num_rows = _to_int_scalar(args[3])
            self.num_cols = _to_int_scalar(args[4])

            # Decide the location
            # GAP: e90cb7b8bd8516b1fd5de7
            self.is_gpu = _is_gpu_array(args[0]) or _is_gpu_array(args[1]) or _is_gpu_array(args[2])

        else:
            # Complain and bomb out
            # KEEP: a1891851a31a2b7529532b
            raise ValueError('incorrect number of input arguments.')

    # --- Type queries ---

    def isnumeric(self) -> bool:
        """RCV sparse matrices are numeric - always returns True."""
        return True

    def ismatrix(self) -> bool:
        """RCV sparse matrices are matrices - always returns True."""
        return True

    def isfloat(self) -> bool:
        """RCV sparse matrices are floats - always returns True."""
        return True

    # --- Value semantics ---

    def copy(self) -> Rcv:
        """Return an independent copy of this object.

        Every method that assigns to a property of its argument
        calls this first, so that the caller's object is left
        unchanged.

        KEEP: 63c0608c6ffe6fb0370f1c

        Returns
        -------
        Rcv
            A new object sharing no arrays with this one.
        """
        return copy.deepcopy(self)

    # --- Shape ---

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix represented by the RCV object."""
        return (self.num_rows, self.num_cols)

    # --- Conversions ---

    def full(self) -> np.ndarray:
        """Convert the RCV object into a dense matrix.

        Returns
        -------
        np.ndarray
            The full matrix represented by the RCV object.
        """
        from spintropy.kernel.overloads.rcv.full import full as _full

        return _full(self)

    def sparse(self) -> sps.spmatrix:
        """Convert the RCV object into a scipy.sparse matrix.

        Returns
        -------
        sps.spmatrix
            The sparse matrix represented by the RCV object.
        """
        from spintropy.kernel.overloads.rcv.sparse import sparse as _sparse

        return _sparse(self)

    # --- Python operator overloads ---

    def __add__(self, other: Rcv | sps.spmatrix | complex) -> Rcv:
        """Addition: self + other."""
        from spintropy.kernel.overloads.rcv.plus import plus

        return plus(self, other)

    def __radd__(self, other: Rcv | sps.spmatrix | complex) -> Rcv:
        """Reverse addition: other + self."""
        from spintropy.kernel.overloads.rcv.plus import plus

        return plus(other, self)

    def __sub__(self, other: Rcv | sps.spmatrix | complex) -> Rcv:
        """Subtraction: self - other."""
        from spintropy.kernel.overloads.rcv.minus import minus

        return minus(self, other)

    def __rsub__(self, other: Rcv | sps.spmatrix | complex) -> Rcv:
        """Reverse subtraction: other - self."""
        from spintropy.kernel.overloads.rcv.minus import minus

        return minus(other, self)

    def __matmul__(self, other: Rcv | sps.spmatrix | complex) -> Rcv | sps.spmatrix:
        """Matrix multiplication: self @ other."""
        from spintropy.kernel.overloads.rcv.mtimes import mtimes

        return mtimes(self, other)

    def __rmatmul__(self, other: Rcv | sps.spmatrix | complex) -> Rcv | sps.spmatrix:
        """Reverse matrix multiplication: other @ self."""
        from spintropy.kernel.overloads.rcv.mtimes import mtimes

        return mtimes(other, self)

    def __mul__(self, other: complex) -> Any:
        """Scalar multiplication: self * other."""
        if np.isscalar(other):
            from spintropy.kernel.overloads.rcv.mtimes import mtimes

            return mtimes(self, other)
        return NotImplemented

    def __rmul__(self, other: complex) -> Any:
        """Reverse scalar multiplication: other * self."""
        if np.isscalar(other):
            from spintropy.kernel.overloads.rcv.mtimes import mtimes

            return mtimes(other, self)
        return NotImplemented

    def __truediv__(self, other: complex) -> Rcv:
        """Scalar division: self / other."""
        from spintropy.kernel.overloads.rcv.rdivide import rdivide

        return rdivide(self, other)

    def __neg__(self) -> Rcv:
        """Negation: -self."""
        from spintropy.kernel.overloads.rcv.mtimes import mtimes

        return mtimes(-1, self)

    @property
    def T(self) -> Rcv:
        """Transpose."""
        from spintropy.kernel.overloads.rcv.transpose import transpose

        return transpose(self)

    @property
    def H(self) -> Rcv:
        """Conjugate transpose."""
        from spintropy.kernel.overloads.rcv.ctranspose import ctranspose

        return ctranspose(self)


def _is_gpu_array(obj: Any) -> bool:
    """True for a CuPy array, the GPU array type of this library."""
    return type(obj).__module__.split('.')[0] in ('cupy', 'cupyx')


def _is_numeric(obj: Any) -> bool:
    """True for a number or a numeric array that is not boolean."""
    if isinstance(obj, bool):
        return False
    if isinstance(obj, (int, float, complex)):
        return True
    if sps.issparse(obj):
        return bool(np.issubdtype(obj.dtype, np.number))
    if isinstance(obj, (np.ndarray, np.generic)):
        return bool(np.issubdtype(obj.dtype, np.number))
    return False


def _is_real(obj: Any) -> bool:
    """True unless the dtype is complex, whatever the values of the imaginary parts."""
    dtype = obj.dtype if sps.issparse(obj) else np.asarray(obj).dtype
    return not bool(np.issubdtype(dtype, np.complexfloating))


def _is_matrix(obj: Any) -> bool:
    """True for an array of at most two dimensions, so scalars and vectors count too."""
    if sps.issparse(obj):
        return int(obj.ndim) == 2
    return int(np.asarray(obj).ndim) <= 2


def _numel(obj: Any) -> int:
    """Number of elements, counting the structural zeroes of a sparse matrix."""
    if sps.issparse(obj):
        return int(np.prod(obj.shape))
    return int(np.asarray(obj).size)


def _is_scalar(obj: Any) -> bool:
    """True for an object with exactly one element, which includes a 1x1 array."""
    return _numel(obj) == 1


def _as_vector(obj: Any) -> np.ndarray:
    """The elements as a 1-D array in column-major order, with sparse input densified."""
    if sps.issparse(obj):
        obj = obj.toarray()
    return np.asarray(obj).ravel(order='F')


def _all_finite(obj: Any) -> bool:
    """True when every element is finite, and so for empty input."""
    return bool(np.all(np.isfinite(_as_vector(obj))))


def _to_int_scalar(obj: Any) -> int:
    """A scalar dimension as a Python integer."""
    return int(_as_vector(obj)[0])


def _to_index_vector(obj: Any) -> np.ndarray:
    """An index array as a flat int64 copy.

    DIV: f2a2ae5d1197bb10f89d21
    """
    return np.array(_as_vector(obj), dtype=np.int64, copy=True)


def _to_value_vector(obj: Any) -> np.ndarray:
    """A value array as a flat copy, at least float64, so a complex array stays complex."""
    flat = _as_vector(obj)
    return np.array(flat, dtype=np.promote_types(flat.dtype, np.float64), copy=True)


def _find(obj: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Row and column indices and values of the non-zero entries, and the shape.

    DIV: f2a2ae5d1197bb10f89d21
    """

    # Sort the entries of a sparse matrix into column-major order
    if sps.issparse(obj):
        entries = obj.tocoo()
        stored = entries.data != 0
        rows = entries.row[stored]
        cols = entries.col[stored]
        vals = entries.data[stored]
        order = np.lexsort((rows, cols))
        rows, cols, vals = rows[order], cols[order], vals[order]
        shape = (int(entries.shape[0]), int(entries.shape[1]))

    # Scan a dense matrix transposed, which is the same column-major order
    else:
        dense = np.atleast_2d(np.asarray(obj))
        cols, rows = np.nonzero(dense.T)
        vals = dense[rows, cols]
        shape = (int(dense.shape[0]), int(dense.shape[1]))

    return (
        np.array(rows, dtype=np.int64, copy=True),
        np.array(cols, dtype=np.int64, copy=True),
        _to_value_vector(vals),
        shape,
    )


def _is_dimension(obj: Any) -> bool:
    """Check that obj is a non-negative integer scalar matrix dimension."""
    if (not _is_numeric(obj)) or (not _is_real(obj)) or (not _is_scalar(obj)):
        return False
    value = _as_vector(obj)[0]
    if (not np.isfinite(value)) or (value < 0) or (np.mod(value, 1) != 0):
        return False
    return True


def _grumble(*args: Any) -> None:
    """Consistency enforcement for the Rcv constructor."""

    # GPU residency is refused rather than silently dropped
    # GAP: e90cb7b8bd8516b1fd5de7
    for arg in args:
        if _is_gpu_array(arg):
            raise NotImplementedError('GPU-resident (CuPy) arrays are not supported by the RCV port.')

    if len(args) == 1:
        if (not isinstance(args[0], Rcv)) and ((not _is_numeric(args[0])) or (not _is_matrix(args[0]))):
            raise ValueError('single input must be a numeric matrix or an RCV sparse matrix.')

    elif len(args) == 2:
        if (not _is_dimension(args[0])) or (not _is_dimension(args[1])):
            raise ValueError('matrix dimensions must be non-negative integer scalars.')

    elif len(args) == 5:
        # Row indices, column indices and values must be numeric arrays
        if (
            (not _is_numeric(args[0]))
            or (not _is_real(args[0]))
            or (not _all_finite(args[0]))
            or (not _is_numeric(args[1]))
            or (not _is_real(args[1]))
            or (not _all_finite(args[1]))
            or (not _is_numeric(args[2]))
        ):
            raise ValueError('row indices, column indices, and values must be numeric arrays.')

        # The three arrays must describe the same number of entries
        if (_numel(args[0]) != _numel(args[1])) or (_numel(args[1]) != _numel(args[2])):
            raise ValueError('row indices, column indices, and values must have the same number of elements.')

        # Matrix dimensions must be non-negative integer scalars
        if (not _is_dimension(args[3])) or (not _is_dimension(args[4])):
            raise ValueError('matrix dimensions must be non-negative integer scalars.')

        # Indices must be integers that fall inside the matrix
        # DIV: f2a2ae5d1197bb10f89d21
        rows = _as_vector(args[0])
        cols = _as_vector(args[1])
        if (
            np.any(rows < 0)
            or np.any(rows > _to_int_scalar(args[3]) - 1)
            or np.any(cols < 0)
            or np.any(cols > _to_int_scalar(args[4]) - 1)
            or np.any(np.mod(rows, 1) != 0)
            or np.any(np.mod(cols, 1) != 0)
        ):
            raise ValueError('row and column indices must be non-negative integers within matrix dimensions.')

    else:
        raise ValueError('incorrect number of input arguments.')
