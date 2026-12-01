"""
Applies a propagator repeatedly by binary adaptive squaring. Syntax:

    rho = multiprop(spin_system, P, rho, N)

Parameters:

    spin_system - Spinach spin system object

    P   - propagator matrix

    rho - state vector or state-vector stack in Liouville space or
          wavefunction formalism, or a density matrix in Hilbert space
          formalism

    N   - number of times to apply the propagator

Outputs:

    rho - state vector or density matrix after N applications of P

Note: the algorithm expands N into binary powers, squares P successively,
      and applies only the active powers to rho. This avoids constructing
      P^N explicitly. Propagator squares are cleaned up using
      spin_system['tols']['prop_chop'].

Translated from multiprop.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=multiprop.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import clean_up

# The largest consecutive integer a double holds
_FLINTMAX = 2.0**53

# Formalisms whose states are propagated by left multiplication alone
_SINGLE_SIDED_FORMALISMS = ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef')

# Every formalism that Spinach recognises
_KNOWN_FORMALISMS = ('zeeman-hilb', 'zeeman-liouv', 'sphten-liouv', 'zeeman-wavef')


def multiprop(
    spin_system: dict,
    P: np.ndarray | sps.spmatrix | int | float | complex | np.number,
    rho: np.ndarray | sps.spmatrix | int | float | complex | np.number,
    N: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray | sps.spmatrix | int | float | complex | np.number:
    """Applies a propagator N times by binary adaptive squaring.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object; bas['formalism'] chooses the propagation
        style and tols['prop_chop'] is handed on to clean_up().
    P : ndarray or scipy sparse matrix
        Square propagator matrix. A numeric scalar is accepted, as a 1x1
        matrix.
    rho : ndarray or scipy sparse matrix
        State vector or state-vector stack in Liouville space or wavefunction
        formalism, or a density matrix in Hilbert space formalism.
    N : int
        Number of times to apply the propagator. A size-one array is
        accepted.

    Returns
    -------
    ndarray or scipy sparse matrix
        State vector or density matrix after N applications of P.
    """

    # Check consistency
    _grumble(spin_system, P, rho, N)

    # Convert the step count into a bit-addressable integer
    n_steps = int(N.item()) if isinstance(N, np.ndarray) else int(N)

    # Zero-step shortcut
    # DIV: 085d0756df45d4a6279f23
    if n_steps == 0:
        return rho

    # Determine propagation style from Spinach formalism
    single_side = spin_system['bas']['formalism'] in _SINGLE_SIDED_FORMALISMS

    # A numeric scalar argument is taken as a 1x1 matrix
    # DIV: 9702d0753cc618a89cb592
    P = _as_matrix(P)
    rho = _as_matrix(rho)

    # Process the binary expansion of the step count
    while n_steps > 0:
        # Apply the current binary power if present
        if n_steps & 1:
            if single_side:
                rho = P @ rho
            else:
                rho = P @ rho @ P.conj().T

        # Shift to the next binary digit
        n_steps = n_steps >> 1

        # Square the propagator only if higher powers remain
        if n_steps > 0:
            P = clean_up(spin_system, P @ P, spin_system['tols']['prop_chop'])

    # Return the state after every active binary power has been applied
    return rho


def _as_matrix(a: np.ndarray | sps.spmatrix | int | float | complex | np.number) -> np.ndarray | sps.spmatrix:
    """Presents a numeric matrix argument as a 2-D object.

    A bare number is treated as a 1x1 matrix, since the `@` operator does not
    accept a scalar operand. Sparse containers are already 2-D, and
    np.atleast_2d returns an existing 2-D array without copying it. An integer
    dtype alone is converted to double, because repeated squaring would wrap
    in it.
    """

    # Sparse containers are two-dimensional by construction
    matrix = a if sps.issparse(a) else np.atleast_2d(a)

    # An integer dtype is converted to double, since repeated squaring would wrap in it
    # DIV: a43eaa92f57df498cc8f1c
    return matrix.astype(np.float64) if np.issubdtype(matrix.dtype, np.integer) else matrix


def _grumble(
    spin_system: dict,
    P: np.ndarray | sps.spmatrix | int | float | complex | np.number,
    rho: np.ndarray | sps.spmatrix | int | float | complex | np.number,
    N: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for multiprop inputs.

    Parameters
    ----------
    spin_system : dict
        Must carry a recognised bas['formalism'] and a non-negative real
        numeric tols['prop_chop'].
    P : ndarray or scipy sparse matrix
        Must be a finite square numeric matrix.
    rho : ndarray or scipy sparse matrix
        Must be a finite numeric matrix whose row count matches P, and which
        is square in Hilbert space formalism.
    N : int
        Must be a non-negative real integer.
    """

    # The formalism must be reachable, and a bas field that is not a dict
    # lands here
    if (
        not isinstance(spin_system, dict)
        or 'bas' not in spin_system
        or not isinstance(spin_system['bas'], dict)
        or 'formalism' not in spin_system['bas']
    ):
        raise ValueError('spin_system.bas.formalism must exist.')

    # The formalism must be a string naming one of the four Spinach knows
    formalism = spin_system['bas']['formalism']
    if (not isinstance(formalism, str)) or (formalism not in _KNOWN_FORMALISMS):
        raise ValueError('spin_system.bas.formalism is not recognised.')

    # The clean-up tolerance must be reachable, for the same reason
    if 'tols' not in spin_system or not isinstance(spin_system['tols'], dict) or 'prop_chop' not in spin_system['tols']:
        raise ValueError('spin_system.tols.prop_chop must exist.')

    # The clean-up tolerance must be a non-negative real numeric scalar; a
    # NaN passes, because NaN<0 is false
    prop_chop = _matlab_scalar(spin_system['tols']['prop_chop'])
    if prop_chop is None or prop_chop[0] < 0:
        raise ValueError('spin_system.tols.prop_chop must be a non-negative real number.')

    # P must be a square numeric matrix
    p_shape = _matlab_matrix_shape(P)
    if p_shape is None or p_shape[0] != p_shape[1]:
        raise ValueError('P must be a square matrix.')

    # rho must be a numeric matrix
    # DIV: 907a670719a136030e273c
    rho_shape = _matlab_matrix_shape(rho)
    if rho_shape is None:
        raise ValueError('rho must be a numeric matrix.')

    # N must be a real numeric scalar
    n_scalar = _matlab_scalar(N)
    if n_scalar is None:
        raise ValueError('N must be a non-negative real integer.')

    # An integer-class step count is whole, finite and bounded by construction,
    # so only its sign is checked; a double-class one is checked on all four
    # DIV: 6c09ada86376bc6407f692
    n_value, n_is_integer_class = n_scalar
    if n_is_integer_class:
        if n_value < 0:
            raise ValueError('N must be a non-negative real integer.')
    elif (not _is_whole(n_value)) or (n_value < 0) or (n_value > _FLINTMAX):
        raise ValueError('N must be a non-negative real integer not exceeding flintmax.')

    # Both matrices must be finite
    if (not _all_finite(P)) or (not _all_finite(rho)):
        raise ValueError('P and rho must be finite.')

    # Liouville-space and wavefunction states are propagated by left
    # multiplication, so only the row counts need to agree; Hilbert-space
    # density matrices are propagated on both sides and must be square
    if formalism in _SINGLE_SIDED_FORMALISMS:
        if p_shape[0] != rho_shape[0]:
            raise ValueError('dimensions of P and rho must be consistent.')
    elif rho_shape[0] != rho_shape[1]:
        raise ValueError('rho must be a square matrix in Hilbert space formalism.')
    elif p_shape[0] != rho_shape[0]:
        raise ValueError('dimensions of P and rho must be consistent.')


def _matlab_matrix_shape(a: object) -> tuple[int, int] | None:
    """Row and column counts of a numeric matrix argument, or None.

    A bare number counts as a 1x1 matrix. Numeric is a property of the TYPE,
    so a boolean is not numeric while a complex array is. A numpy 1-D array
    is refused rather than guessed at, since an (n,) shape could be either a
    1 x n or an n x 1 and nothing distinguishes them.
    """

    # Sparse containers are two-dimensional by construction
    if sps.issparse(a):
        return (int(a.shape[0]), int(a.shape[1])) if np.issubdtype(a.dtype, np.number) else None

    # A Python bool is an int subclass, but a boolean is not numeric
    if isinstance(a, bool):
        return None

    # Python and numpy numeric scalars count as 1x1 matrices
    if isinstance(a, (int, float, complex, np.number)):
        return (1, 1)

    # Dense arrays must be numeric, and either 0-D or genuinely 2-D
    if isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.number):
        if a.ndim == 0:
            return (1, 1)
        if a.ndim == 2:
            return (int(a.shape[0]), int(a.shape[1]))

    return None


def _matlab_scalar(x: object) -> tuple[int | float, bool] | None:
    """Value and integer-class flag of a real numeric scalar, or None.

    Numeric and real are properties of the TYPE, so a boolean is not numeric
    and a complex value is not real even with a zero imaginary part; a
    size-one array is a scalar. The flag is True only for a numpy integer
    scalar or integer array, and the step-count check branches on it.
    """

    # A Python bool is an int subclass, but a boolean is not numeric
    if isinstance(x, bool):
        return None

    # Plain Python numbers count as floating, not integer, class
    if isinstance(x, int):
        return x, False
    if isinstance(x, float):
        return float(x), False

    # NumPy scalars carry their class, integer or floating, in their type
    if isinstance(x, np.integer):
        return int(x), True
    if isinstance(x, np.floating):
        return float(x), False

    # A size-one array is a scalar, and its dtype carries the class
    if isinstance(x, np.ndarray) and x.size == 1:
        if np.issubdtype(x.dtype, np.integer):
            return int(x.ravel()[0]), True
        if np.issubdtype(x.dtype, np.floating):
            return float(x.ravel()[0]), False

    return None


def _is_whole(value: int | float) -> bool:
    """True for a finite value that has no fractional part.

    The test is on the VALUE rather than on the type, and it rejects the
    non-finite arguments as well.
    """

    # A Python int is finite and whole by construction, and can be far too
    # large to survive a float conversion, so it never reaches numpy
    if isinstance(value, int):
        return True

    return bool(np.isfinite(value)) and float(value) % 1 == 0


def _all_finite(a: np.ndarray | sps.spmatrix | int | float | complex | np.number) -> bool:
    """True when every element of the array is finite.

    A sparse matrix is tested through its stored values, because its implicit
    zeros are finite by construction and scipy's .size counts stored elements
    only. A complex element is finite only when both of its components are.
    """

    # Sparse matrices keep their values in a dense .data buffer
    if sps.issparse(a):
        return bool(np.all(np.isfinite(a.data)))

    return bool(np.all(np.isfinite(a)))


# Few forces can match the power of fanaticism. One
# that comes close is wounded pride.
#
# Frank Herbert, in
# the Dune series
