"""
Object Pretending It is a Unit Matrix (OPIUM). Syntax:

    M = Opium(dim, coeff)

Parameters:

    dim   - dimension of the unit matrix

    coeff - coefficient in front of the unit matrix

Outputs:

    M     - an Opium representing the specified matrix

Translated from @opium/opium.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=opium/opium.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


class Opium:
    """Object Pretending It is a Unit Matrix (OPIUM).

    Represents the matrix ``coeff * I(dim)`` without ever forming
    it explicitly. Supports arithmetic with scalars, dense/sparse
    matrices, and other Opium objects.

    Parameters
    ----------
    dim : int
        Dimension of the unit matrix (positive integer).

    coeff : scalar
        Coefficient in front of the unit matrix.

    Attributes
    ----------
    dim : int
        Dimension of the represented identity matrix.

    coeff : scalar
        Scalar coefficient multiplying the identity.
    """

    # DIV: 8f2c41a70d6b39ee5c1a04
    __array_priority__ = 100.0

    def __init__(self, dim: int | float, coeff: complex | float | int = 1) -> None:

        # Check consistency
        _grumble(dim, coeff)

        # Store the parameters
        # DIV: ae7191ba7e1389310fe04f
        self.dim = int(dim)
        self.coeff = _scalar_value(coeff)

    # ----- Properties / queries -----

    def nnz(self) -> int:
        """Number of non-zeroes: zero for a zero coefficient, one otherwise."""

        # Distinguish zero and scaled unit objects
        if self.coeff == 0:
            return 0
        else:
            return 1

    def numel(self) -> int:
        """Number of elements (always 1 conceptually)."""
        return 1

    def isnumeric(self) -> bool:
        """Numeric property (always True)."""
        return True

    def ismatrix(self) -> bool:
        """Matrix property (always True)."""
        return True

    def allfinite(self) -> bool:
        """Return True if the coefficient is finite."""
        return bool(np.isfinite(self.coeff))

    def iseye(self) -> bool:
        """Return True if this is exactly the identity (coeff == 1)."""
        return self.coeff == 1

    # ----- Shape -----

    # The tuple accessor, kept a genuine fixed-width tuple while size returns a list
    # KEEP: 13db399455a729a4391e6e
    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the represented matrix."""
        return (self.dim, self.dim)

    def size(self, dim: int | None = None) -> list[int] | int:
        """Return the size of the represented matrix.

        Parameters
        ----------
        dim : int or None
            If None, return ``[nrows, ncols]``. If 0 or 1,
            return the size along that axis.

        Returns
        -------
        list or int
            ``[nrows, ncols]`` if dim is None, otherwise the size along dim.
        """
        # Both dimensions, as a list
        # DIV: 102fb9d915d4ac53df630c
        if dim is None:
            return [self.dim, self.dim]
        if dim in (0, 1):
            return self.dim
        raise ValueError('for an opium object, dim must be 0 or 1.')

    # ----- Conversions -----

    def to_sparse(self) -> sps.spmatrix:
        """Convert to a sparse identity matrix scaled by coeff."""
        return self.coeff * sps.eye(self.dim, format='csr')

    def to_dense(self) -> np.ndarray:
        """Convert to a full (dense) matrix: coeff * I."""
        return self.coeff * np.eye(self.dim)

    def toarray(self) -> np.ndarray:
        """Convert to a dense NumPy array (compatibility alias)."""
        return self.to_dense()

    # ----- Conjugation -----

    def conj(self) -> Opium:
        """Return a new Opium with conjugated coefficient."""
        return Opium(self.dim, np.conj(self.coeff))

    def conjugate(self) -> Opium:
        """Alias for conj()."""
        return self.conj()

    # ----- Transpose / Hermitian -----

    @property
    def T(self) -> Opium:
        """Transpose (identity is symmetric, so returns self-like)."""
        return Opium(self.dim, self.coeff)

    @property
    def H(self) -> Opium:
        """Conjugate transpose: conj(coeff) * I."""
        return Opium(self.dim, np.conj(self.coeff))

    # ----- Arithmetic operators -----

    def __matmul__(
        self,
        other: Opium | np.ndarray | sps.spmatrix,
    ) -> Opium | np.ndarray | sps.spmatrix:
        """Matrix multiplication: self @ other."""
        return _opium_mtimes(self, other)

    def __rmatmul__(
        self,
        other: Opium | np.ndarray | sps.spmatrix,
    ) -> Opium | np.ndarray | sps.spmatrix:
        """Reverse matrix multiplication: other @ self."""
        return _opium_mtimes(other, self)

    def __mul__(
        self,
        other: Opium | np.ndarray | sps.spmatrix | float | complex,
    ) -> Opium | np.ndarray | sps.spmatrix:
        """Scalar multiplication: self * scalar."""
        if np.isscalar(other):
            return Opium(self.dim, self.coeff * other)
        # Treat non-scalar as matrix multiply
        return _opium_mtimes(self, other)

    def __rmul__(
        self,
        other: Opium | np.ndarray | sps.spmatrix | float | complex,
    ) -> Opium | np.ndarray | sps.spmatrix:
        """Reverse scalar multiplication: scalar * self."""
        if np.isscalar(other):
            return Opium(self.dim, other * self.coeff)
        # Treat non-scalar as matrix multiply
        return _opium_mtimes(other, self)

    # ----- Representation -----

    def __repr__(self) -> str:
        return f'Opium(dim={self.dim}, coeff={self.coeff})'

    def __str__(self) -> str:
        return f'Opium: {self.coeff} * I({self.dim})'


def _opium_mtimes(
    a: Opium | np.ndarray | sps.spmatrix | float | complex,
    b: Opium | np.ndarray | sps.spmatrix | float | complex,
) -> Opium | np.ndarray | sps.spmatrix:
    """Matrix product involving at least one Opium object.

    Parameters
    ----------
    a, b : Opium or numeric
        Operands for matrix multiplication.

    Returns
    -------
    Opium or np.ndarray or sps.spmatrix
        The multiplication result.
    """

    a_is_opium = isinstance(a, Opium)
    b_is_opium = isinstance(b, Opium)

    # When A is a scalar (not opium)
    # DIV: ef8ced876a8866ca096f8e
    if not a_is_opium and _takes_scalar_branch(a, 1, b):
        return Opium(b.dim, _scalar_value(a) * b.coeff)

    # When A is not a scalar, not opium (it is a matrix)
    if not a_is_opium and _is_numeric_array(a):
        # Check dimension
        if a.shape[1] != b.dim:
            raise ValueError('matrix dimensions are not consistent.')
        return b.coeff * a

    # When B is a scalar (not opium)
    if not b_is_opium and _takes_scalar_branch(b, 0, a):
        return Opium(a.dim, a.coeff * _scalar_value(b))

    # When B is not a scalar, not opium (it is a matrix)
    if not b_is_opium and _is_numeric_array(b):
        # Check dimension
        if a.dim != b.shape[0]:
            raise ValueError('matrix dimensions are not consistent.')
        return a.coeff * b

    # When both are opia
    if a_is_opium and b_is_opium:
        # Check dimension
        if a.dim != b.dim:
            raise ValueError('matrix dimensions are not consistent.')
        return Opium(a.dim, a.coeff * b.coeff)

    # Complain and bomb out
    raise ValueError('operands must be either numeric or opium objects.')


def _is_numeric_array(x: object) -> bool:
    """Return True if x is an ndarray or sparse matrix."""
    return isinstance(x, (np.ndarray, sps.spmatrix))


def _is_one_element(x: object) -> bool:
    """Return True for a one-element numeric array or sparse matrix."""
    return _is_numeric_array(x) and np.prod(x.shape) == 1 and np.issubdtype(x.dtype, np.number)


def _takes_scalar_branch(x: object, axis: int, opium: Opium) -> bool:
    """Return True for a number, or a one-element numeric array that the matrix branch cannot take."""

    if np.isscalar(x):
        return True
    return _is_one_element(x) and (x.ndim <= axis or opium.dim != 1)


def _scalar_value(x: object) -> object:
    """Return the number that a one-element numeric array holds."""

    if sps.issparse(x):
        return x.toarray().reshape(-1)[0]
    if isinstance(x, np.ndarray):
        return x.reshape(-1)[0]
    return x


def _grumble(dim: int | float, coeff: complex | float | int) -> None:
    """Consistency enforcement for Opium constructor."""

    if not isinstance(dim, (int, float, np.integer, np.floating)):
        raise ValueError('dim must be a positive integer scalar.')
    if not np.isreal(dim):
        raise ValueError('dim must be a positive integer scalar.')
    if int(dim) != dim or dim < 1:
        raise ValueError('dim must be a positive integer scalar.')

    if not (np.isscalar(coeff) or _is_one_element(coeff)):
        raise ValueError('coeff must be a scalar.')
    if isinstance(coeff, (str, bool)):
        raise ValueError('coeff must be a scalar.')
