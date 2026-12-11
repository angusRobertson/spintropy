"""
Creates an object of a polyadic class. Syntax:

    p = Polyadic(cores)

A polyadic is a matrix formed by a Kronecker product, with those
products stored unopened. For example,

    cores = [[A, B, C], [D, E]]

corresponds to A(x)B(x)C + D(x)E matrix. Any multiplicative acti-
on by this matrix may be computed without opening the Kronecker
products. This can save orders of magnitude in CPU time.

Parameters:

    cores -    a list of lists of matrices
               whose Kronecker products make up the mat-
               rix of interest.

Outputs:

    p     -    a Polyadic representation of a matrix
               that behaves in many respects like the
               matrix it represents.

Note: nested polyadics are permitted. An implicit core is supplied
      as {'action': fwd, 'adjoint': adj, 'dims': [nrows, ncols]}.
      Both callables accept a numeric matrix and act on its columns.
      The constructor stores the callables and dimensions internally;
      no special callable protocol is required. Implicit cores cannot
      be materialised by full() or inflate().

Translated from @polyadic/polyadic.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import functools

import numpy as np
import scipy.sparse as sps

if TYPE_CHECKING:
    from spintropy import Opium


class Polyadic:
    """Sum-of-Kronecker-products representation of a matrix.

    Attributes
    ----------
    cores : list of list
        Each element is a list of matrices whose Kronecker product
        forms one term in the sum. An implicit core is stored here
        as its forward action, a callable.
    core_dims : list of list
        For each core, None for a matrix and [nrows, ncols] for an
        implicit core.
    core_adj : list of list
        For each core, None for a matrix and the adjoint action,
        a callable, for an implicit core.
    prefix : list
        Prefix matrices that multiply the polyadic from the left.
    suffix : list
        Suffix matrices that multiply the polyadic from the right.
    """

    # DIV: eeed71bdf5563d4a102747
    __array_ufunc__ = None

    def __init__(self, cores: list[list] | None = None) -> None:
        # Default properties
        # DIV: b007ba9493bd0ccc75010c
        if cores is None:
            self.cores: list[list[Any]] = [[np.zeros((1, 1))]]
            self.core_dims: list[list[Any]] = [[None]]
            self.core_adj: list[list[Any]] = [[None]]
            self.prefix: list[Any] = []
            self.suffix: list[Any] = []
            return

        # Check consistency
        _grumble_constructor(cores)

        # Store the cores, in lists of the object's own, a number as the 1x1 matrix it is in MATLAB
        # DIV: e350500aecb880d649c8ba
        # DIV: 83e75289375436b2eef62a
        self.cores = [[_number_as_matrix(core) for core in term] for term in cores]

        # Unpack implicit core descriptions into actions and metadata
        self.core_dims = [[None] * len(term) for term in cores]
        self.core_adj = [[None] * len(term) for term in cores]
        for n in range(len(cores)):
            for k in range(len(cores[n])):
                if isinstance(cores[n][k], dict):
                    self.cores[n][k] = cores[n][k]['action']
                    self.core_dims[n][k] = _dims_as_integers(cores[n][k]['dims'])
                    self.core_adj[n][k] = cores[n][k]['adjoint']

        # Default prefix and suffix
        self.prefix = []
        self.suffix = []

        # Validate the result
        from spintropy.kernel.overloads.polyadic.validate import validate

        validate(self)

    def iseye(self) -> bool:
        """Usually not unit matrix - always returns False."""
        return False

    def numel(self) -> int:
        """Number of elements in the matrix represented by the polyadic."""
        from spintropy.kernel.overloads.polyadic.size import size as psize

        s = psize(self)
        return s[0] * s[1]

    def isnumeric(self) -> bool:
        """Polyadics are numeric - always returns True."""
        return True

    def ismatrix(self) -> bool:
        """Polyadics are matrices - always returns True."""
        return True

    def isfloat(self) -> bool:
        """Polyadics are floats - always returns True."""
        return True

    # --- Python operator overloads ---

    def __matmul__(self, other: Polyadic | np.ndarray | sps.spmatrix | complex) -> Polyadic | np.ndarray:
        """Matrix multiplication: self @ other."""
        from spintropy.kernel.overloads.polyadic.mtimes import mtimes

        return mtimes(self, other)

    def __rmatmul__(self, other: Polyadic | np.ndarray | sps.spmatrix | complex) -> Polyadic | np.ndarray:
        """Reverse matrix multiplication: other @ self."""
        from spintropy.kernel.overloads.polyadic.mtimes import mtimes

        return mtimes(other, self)

    def __mul__(self, other: complex | np.ndarray) -> Any:
        """Scalar multiplication: self * other."""
        other = _numeric_0d_to_scalar(other)
        if np.isscalar(other):
            from spintropy.kernel.overloads.polyadic.mtimes import mtimes

            return mtimes(self, other)
        return NotImplemented

    def __rmul__(self, other: complex | np.ndarray) -> Any:
        """Reverse scalar multiplication: other * self."""
        other = _numeric_0d_to_scalar(other)
        if np.isscalar(other):
            from spintropy.kernel.overloads.polyadic.mtimes import mtimes

            return mtimes(other, self)
        return NotImplemented

    def __add__(self, other: Polyadic | Opium | np.ndarray | sps.spmatrix) -> Polyadic:
        """Addition: self + other."""
        from spintropy.kernel.overloads.polyadic.plus import plus

        return plus(self, other)

    def __radd__(self, other: Polyadic | Opium | np.ndarray | sps.spmatrix) -> Polyadic:
        """Reverse addition: other + self."""
        from spintropy.kernel.overloads.polyadic.plus import plus

        return plus(other, self)

    def __sub__(self, other: Polyadic | np.ndarray | sps.spmatrix) -> Polyadic:
        """Subtraction: self - other."""
        from spintropy.kernel.overloads.polyadic.minus import minus

        return minus(self, other)

    def __rsub__(self, other: Polyadic | np.ndarray | sps.spmatrix) -> Polyadic:
        """Reverse subtraction: other - self."""
        from spintropy.kernel.overloads.polyadic.minus import minus

        return minus(other, self)

    def __neg__(self) -> Polyadic:
        """Negation: -self."""
        from spintropy.kernel.overloads.polyadic.mtimes import mtimes

        return mtimes(-1, self)

    @property
    def T(self) -> Polyadic:
        """Transpose."""
        from spintropy.kernel.overloads.polyadic.transpose import transpose

        return transpose(self)

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix represented by the polyadic."""
        from spintropy.kernel.overloads.polyadic.size import size as psize

        return tuple(psize(self))

    def conj(self) -> Polyadic:
        """Element-wise complex conjugate (no transpose).

        Returns
        -------
        Polyadic
            A new Polyadic with every core, prefix, and suffix
            matrix conjugated element-wise.
        """
        import copy

        result = copy.deepcopy(self)
        for n in range(len(result.cores)):
            for k in range(len(result.cores[n])):
                if callable(result.cores[n][k]):
                    result.cores[n][k] = _conjugated_action(result.cores[n][k])
                    result.core_adj[n][k] = _conjugated_action(result.core_adj[n][k])
                else:
                    result.cores[n][k] = _conj_element(result.cores[n][k])
        result.prefix = [_conj_element(p) for p in result.prefix]
        result.suffix = [_conj_element(s) for s in result.suffix]
        return result

    def inflate(self) -> np.ndarray | sps.spmatrix:
        """Convert polyadic to a sparse matrix.

        Opens up all the Kronecker products while preserving
        the sparse type if some cores are sparse.

        Returns
        -------
        scipy.sparse.spmatrix or np.ndarray
            Sparse matrix representation (or dense if prefixes/suffixes
            force it).
        """
        from spintropy.kernel.overloads.polyadic.inflate import inflate as _inflate

        return _inflate(self)

    def full(self) -> np.ndarray:
        """Convert polyadic to a full (dense) matrix.

        Opens up all the Kronecker products and uses full
        arithmetic throughout.

        Returns
        -------
        np.ndarray
            The full matrix represented by the polyadic.
        """
        from spintropy.kernel.overloads.polyadic.full import full as _full

        return _full(self)


def _conj_element(
    obj: np.ndarray | sps.spmatrix | Polyadic | complex,
) -> np.ndarray | sps.spmatrix | Polyadic | complex:
    """Conjugate a single matrix or Polyadic (no transpose)."""
    if isinstance(obj, Polyadic):
        return obj.conj()
    if sps.issparse(obj):
        return obj.conj()
    if isinstance(obj, np.ndarray):
        return obj.conj()
    return np.conj(obj)


def _conjugated_action(action: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """The action of the element-wise conjugate of the matrix an action stands for."""

    # KEEP: 02e7c380dcdacd81a1f8c3
    return functools.partial(_apply_conjugated, action)


def _apply_conjugated(action: Callable[[Any], Any], x: Any) -> Any:
    """conj(A) x, as the conjugate of A conj(x)."""
    return action(x.conj()).conj()


def _number_as_matrix(core: Any) -> Any:
    """A Python or NumPy number, or a numeric 0-d array, as the 1x1 array of its data type that a MATLAB number is;
    any other core, a logical among them, as it is."""

    # A logical is not a number
    if isinstance(core, (bool, np.bool_)):
        return core

    # A number has no shape for a Kronecker product to read
    if isinstance(core, (int, float, complex, np.number)):
        return np.array([[core]])

    # A numeric 0-d array is a number too, and its copy keeps the caller's array out of the polyadic
    if isinstance(core, np.ndarray) and core.ndim == 0 and np.issubdtype(core.dtype, np.number):
        return core.reshape(1, 1).copy()
    return core


def _numeric_0d_to_scalar(obj: complex | np.ndarray) -> complex | np.ndarray:
    """The scalar that a numeric 0-d array holds; any other object unchanged."""
    if isinstance(obj, np.ndarray) and obj.ndim == 0 and np.issubdtype(obj.dtype, np.number):
        return obj[()]
    return obj


def _is_row_of_two_positive_integers(dims: object) -> bool:
    """Whether dims is a real numeric row of two finite positive whole numbers."""

    # A list, a tuple or an array of numbers, and not of logicals
    if not isinstance(dims, (list, tuple, np.ndarray)):
        return False
    try:
        dims_array = np.asarray(dims)
    except ValueError:
        return False
    if not (np.issubdtype(dims_array.dtype, np.integer) or np.issubdtype(dims_array.dtype, np.floating)):
        return False

    # A row of two: a flat pair, or one row of two columns
    if dims_array.shape not in ((2,), (1, 2)):
        return False

    # Finite, positive and whole
    if np.any(~np.isfinite(dims_array)) or np.any(dims_array < 1) or np.any(np.mod(dims_array, 1) != 0):
        return False
    return True


def _dims_as_integers(dims: list | tuple | np.ndarray) -> list[int]:
    """The row and column counts of an implicit core as a list of two integers."""
    dims_array = np.asarray(dims).reshape(-1)
    return [int(dims_array[0]), int(dims_array[1])]


def _grumble_constructor(cores: list[list]) -> None:
    """Consistency enforcement for Polyadic constructor."""
    if not isinstance(cores, list):
        raise ValueError('cores must be a list.')
    for n in range(len(cores)):
        if not isinstance(cores[n], list):
            raise ValueError('elements of cores must also be lists.')
        for k in range(len(cores[n])):
            core = cores[n][k]
            if isinstance(core, dict):
                if not all(field in core for field in ('action', 'adjoint', 'dims')):
                    raise ValueError('implicit cores need action, adjoint, and dims fields.')
                if not callable(core['action']) or not callable(core['adjoint']):
                    raise ValueError('implicit core actions must be function handles.')
                if not _is_row_of_two_positive_integers(core['dims']):
                    raise ValueError('implicit core dims must be a row of two positive integers.')
            elif callable(core):
                raise ValueError('function handle cores need action, adjoint, and dims fields.')
