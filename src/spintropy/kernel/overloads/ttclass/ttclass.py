"""
Creates an object of a tensor train class. A tensor train is a type
of un-opened Kronecker product that behaves as a matrix or a vector
of a very large dimension, but takes a reasonable amount of memory
to store. See https://doi.org/10.1137/090752286 for further informa-
tion. Syntax:

    tt = TtClass(coeff, kronterms, tolerance)

Parameters:

    coeff     - coefficient in front of the spin operator,
                usually the interaction magnitude (1-D array)

    kronterms - list of lists of matrices whose Kronecker
                product makes up the spin operator. Outer list
                indexes the core dimension, inner list indexes
                the train (column) in the buffer.

    tolerance - maximum deviation in the 2-norm between the
                TT representation and the flat matrix represen-
                tation that the TT format is allowed to intro-
                duce (1-D array)

Outputs:

    tt        - tensor train object

Notes:

1. If multiple columns are supplied in kronterms, multiple coeffi-
   cients are given in coeff, and multiple tolerances are given in
   tolerance, the resulting tensor train is assumed to be the sum
   of the individual tensor trains specified in different columns.

2. Tensor trains are exotic and capricious structures, do not use
   them unless you know what you are doing.

Translated from @ttclass/ttclass.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation


@add_citation('Oseledets2011', 'Tensor train decomposition')
class TtClass:
    """Tensor train representation of a matrix or vector.

    The cores are stored as a list of lists (2D layout):
    cores[k][n] is a 4-D numpy array of shape (r_k, m_k, n_k, r_{k+1})
    where k is the core index (0..d-1) and n is the train index (0..N-1).

    Attributes
    ----------
    coeff : np.ndarray
        Physical coefficients, shape (N,).
    cores : list of list of np.ndarray
        Cores of each tensor train. cores[k][n] has shape
        (r_k, m_k, n_k, r_{k+1}).
    tolerance : np.ndarray
        Accuracy tolerances, shape (N,).
    debuglevel : int
        Diagnostic output switch.
    """

    def __init__(
        self,
        coeff: np.ndarray | list | None = None,
        kronterms: list[list] | None = None,
        tolerance: np.ndarray | list | None = None,
    ) -> None:

        # Default empty constructor
        if coeff is None and kronterms is None and tolerance is None:
            self.coeff = np.array([0.0])
            self.cores: list[list[np.ndarray | None]] = [[np.zeros((1, 1, 1, 1))]]
            self.tolerance = np.array([0.0])
            self.debuglevel = 0
            return

        # Check the number of inputs
        if kronterms is None or tolerance is None:
            raise ValueError('incorrect number of input arguments.')

        # Check consistency
        _grumble(coeff, kronterms, tolerance)

        # Ensure coeff and tolerance are numpy arrays
        # DIV: 5aa0dd2ce6f18b4c73e920
        coeff = _as_matlab_double(np.atleast_1d(np.asarray(coeff)))
        tolerance = np.atleast_1d(np.asarray(tolerance, dtype=float))

        # Determine dimensions: d = number of cores, N = number of trains
        d = len(kronterms)
        N = len(kronterms[0]) if d > 0 else 0

        # Convert Kronecker products into tensor trains
        cores = [[None] * N for _ in range(d)]
        for n in range(N):
            for k in range(d):
                mat = kronterms[k][n]
                if sps.issparse(mat):
                    mat = mat.toarray()
                mat = _as_matlab_double(np.asarray(mat))
                m, nn = mat.shape
                cores[k][n] = mat.reshape(1, m, nn, 1)

        # Store the attributes
        self.cores = cores
        self.coeff = coeff.copy()
        self.tolerance = tolerance.copy()
        self.debuglevel = 0

    @property
    def ncores(self) -> int:
        """Number of cores (dimension d)."""
        return len(self.cores)

    @property
    def ntrains(self) -> int:
        """Number of trains in the buffer."""
        if len(self.cores) == 0:
            return 0
        return len(self.cores[0])

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the represented matrix."""
        from spintropy.kernel.overloads.ttclass.size import size as tsize

        return tuple(tsize(self))

    # --- Python operator overloads ---

    def __matmul__(self, other: TtClass | np.ndarray) -> TtClass | np.ndarray:
        """Matrix multiplication: self @ other."""
        from spintropy.kernel.overloads.ttclass.mtimes import mtimes

        return mtimes(self, other)

    def __rmatmul__(self, other: TtClass | np.ndarray) -> TtClass | np.ndarray:
        """Reverse matrix multiplication: other @ self."""
        from spintropy.kernel.overloads.ttclass.mtimes import mtimes

        return mtimes(other, self)

    def __mul__(self, other: float | complex) -> TtClass:
        """Scalar multiplication: self * other."""
        if np.isscalar(other):
            from spintropy.kernel.overloads.ttclass.mtimes import mtimes

            return mtimes(self, other)
        return NotImplemented

    def __rmul__(self, other: float | complex) -> TtClass:
        """Reverse scalar multiplication: other * self."""
        if np.isscalar(other):
            from spintropy.kernel.overloads.ttclass.mtimes import mtimes

            return mtimes(other, self)
        return NotImplemented

    def __add__(self, other: TtClass) -> TtClass:
        """Addition: self + other."""
        from spintropy.kernel.overloads.ttclass.plus import plus

        return plus(self, other)

    def __radd__(self, other: TtClass) -> TtClass:
        """Reverse addition: other + self."""
        from spintropy.kernel.overloads.ttclass.plus import plus

        return plus(other, self)

    def __sub__(self, other: TtClass) -> TtClass:
        """Subtraction: self - other."""
        from spintropy.kernel.overloads.ttclass.minus import minus

        return minus(self, other)

    def __rsub__(self, other: TtClass) -> TtClass:
        """Reverse subtraction: other - self."""
        from spintropy.kernel.overloads.ttclass.minus import minus

        return minus(other, self)

    def __neg__(self) -> TtClass:
        """Negation: -self."""
        from spintropy.kernel.overloads.ttclass.mtimes import mtimes

        return mtimes(-1, self)

    def __truediv__(self, other: float | complex) -> TtClass:
        """Division by scalar: self / other."""
        if np.isscalar(other):
            from spintropy.kernel.overloads.ttclass.mrdivide import mrdivide

            return mrdivide(self, other)
        return NotImplemented

    def __getitem__(self, key: tuple[int, int]) -> complex:
        """Element access: tt[i, j] or core access tt.cores[k][n]."""
        from spintropy.kernel.overloads.ttclass.subsref import subsref

        return subsref(self, key)

    def full(self) -> np.ndarray:
        """Convert tensor train to a dense matrix.

        Equivalent to full() applied to a tensor train object.
        """
        from spintropy.kernel.overloads.ttclass.full import full as tt_full

        return tt_full(self)


def _as_matlab_double(x: np.ndarray) -> np.ndarray:
    """Promote an integer or boolean array to float, leaving real and complex
    floating-point arrays with the dtype they arrived with."""

    if np.issubdtype(x.dtype, np.inexact):
        return x

    return x.astype(float)


def _grumble(
    coeff: np.ndarray | list,
    kronterms: list[list],
    tolerance: np.ndarray | list,
) -> None:
    """Consistency enforcement for TtClass constructor."""
    coeff = np.atleast_1d(np.asarray(coeff))
    tolerance = np.atleast_1d(np.asarray(tolerance))

    if not np.issubdtype(coeff.dtype, np.number) or coeff.ndim != 1:
        raise ValueError('coeff must be a complex row vector.')

    # Kronecker terms must be a non-empty list of lists
    if not isinstance(kronterms, list) or len(kronterms) == 0:
        raise ValueError('kronterms must be a list of lists with at least one element.')
    for k in range(len(kronterms)):
        if not isinstance(kronterms[k], list):
            raise ValueError('kronterms must be a list of lists with at least one element.')

    # Tolerances must be real and non-negative
    if (
        not np.issubdtype(tolerance.dtype, np.number)
        or np.any(np.imag(tolerance) != 0)
        or tolerance.ndim != 1
        or np.any(tolerance < 0)
    ):
        raise ValueError('tolerance must be a 1-D array with real non-negative elements.')

    # Every train needs a coefficient, a tolerance and one Kronecker term per core
    if len(coeff) != len(tolerance):
        raise ValueError('coefficient and tolerance vectors must have the same number of elements.')

    N = len(coeff)
    for k in range(len(kronterms)):
        if len(kronterms[k]) != N:
            raise ValueError('the number of columns in the operand array must match the number of coefficients.')
