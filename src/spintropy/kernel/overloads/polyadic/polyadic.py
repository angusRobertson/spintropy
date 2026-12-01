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

Note: nested polyadics are permitted - the input matrices may be
      Polyadic instances themselves.

Translated from @polyadic/polyadic.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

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
        forms one term in the sum.
    prefix : list
        Prefix matrices that multiply the polyadic from the left.
    suffix : list
        Suffix matrices that multiply the polyadic from the right.
    """

    # DIV: eeed71bdf5563d4a102747
    __array_ufunc__ = None

    def __init__(self, cores: list[list] | None = None) -> None:
        # Default properties
        if cores is None:
            self.cores: list[list[Any]] = [[np.zeros((1, 1))]]
            self.prefix: list[Any] = []
            self.suffix: list[Any] = []
            return

        # Check consistency
        _grumble_constructor(cores)

        # Store the cores
        self.cores = cores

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


def _numeric_0d_to_scalar(obj: complex | np.ndarray) -> complex | np.ndarray:
    """The scalar that a numeric 0-d array holds; any other object unchanged."""
    if isinstance(obj, np.ndarray) and obj.ndim == 0 and np.issubdtype(obj.dtype, np.number):
        return obj[()]
    return obj


def _grumble_constructor(cores: list[list]) -> None:
    """Consistency enforcement for Polyadic constructor."""
    if not isinstance(cores, list):
        raise ValueError('cores must be a list.')
    for n in range(len(cores)):
        if not isinstance(cores[n], list):
            raise ValueError('elements of cores must also be lists.')
