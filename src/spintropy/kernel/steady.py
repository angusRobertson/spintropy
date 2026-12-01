"""
Steady state under the repeated action by the same dissipative
evolution propagator. Syntax:

    rho = steady(spin_system, P, rho, method)

Parameters:

    P - propagator, an exponential of the Liouvillian
        that contains a thermalised relaxation super-
        operator (inter.equilibrium='IME' or 'dibari')
        or a product thereof (for example, from a re-
        peating block of a pulse or a pulse sequence)

    rho - optional initial guess for the steady state,
          a good one can significantly accelerate this
          function (leave empty otherwise); the state
          must have unit trace, which in sphten-liouv
          means a first element equal to 1

    method - 'newton' (default) for the Newton-Raphson
             steady state solver, 'squaring' for propa-
             gator squaring (much more expensive, but
             unconditionally numerically stable)

Outputs:

    rho - steady state under the repeated application
          of the propagator P: a 1-D vector for a 1-D or an
          absent guess, a column for a column guess, and for
          a sparse guess a sparse column where the arithmetic
          keeps it sparse

Note: available for sphten-liouv and zeeman-liouv formalisms; the
      Newton-Raphson solver pins the first state vector element in
      sphten-liouv and the density matrix trace in zeeman-liouv.

Translated from steady.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=steady.m

"""

from __future__ import annotations

from collections.abc import Callable
import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import clean_up


def _vector_norm(vector: np.ndarray | sps.spmatrix) -> float:
    """Euclidean norm of a vector held as a dense array or as a sparse row/column."""

    dense = vector.toarray() if sps.issparse(vector) else np.asarray(vector)
    return float(np.linalg.norm(dense.reshape(-1), 2))


def _unit_state(dim: int) -> sps.spmatrix:
    """The stretched unit matrix, which carries the trace in zeeman-liouv."""

    return sps.eye(dim, format='csc', dtype=complex).reshape((dim**2, 1), order='F')


def _trace_functional(spin_system: dict, P: np.ndarray | sps.spmatrix) -> sps.spmatrix | None:
    """`u0` for zeeman-liouv, and None where sphten-liouv pins the first element instead."""

    if spin_system['bas']['formalism'] != 'zeeman-liouv':
        return None
    return _unit_state(int(np.sqrt(P.shape[1])))


def _newton_trace_pinned(
    spin_system: dict,
    P: np.ndarray | sps.spmatrix,
    J: np.ndarray | sps.spmatrix,
    rho: np.ndarray,
    u0: sps.spmatrix,
) -> np.ndarray:
    """Newton iteration with the trace pinned by a bordered Jacobian."""

    # Border the Jacobian with the trace pinning
    J_sp = J if sps.issparse(J) else sps.csc_matrix(J)
    B = sps.bmat([[J_sp, u0], [u0.conj().T, None]], format='csc')

    # Pre-factor the bordered Jacobian
    solve = _sparse_solver(B)

    # Iteration counter and initial du norm
    du_norm = 1.0
    n_iter = 0

    # Newton iteration with trace pinning
    while du_norm > spin_system['tols']['stst_tol']:
        # Compute the bordered residual
        r = np.concatenate([np.asarray(P @ rho - rho).ravel(), [(u0.conj().T @ rho).ravel()[0] - 1]])

        # Re-use LU factors
        du = -solve(r.astype(complex))[:-1]

        # Update the steady state
        if np.iscomplexobj(du) and not np.iscomplexobj(rho):
            rho = rho.astype(complex)
        rho = rho + du
        du_norm = np.linalg.norm(du, 2)
        n_iter += 1

        # Detect algorithm stagnation
        if n_iter > 10:
            raise RuntimeError('steady state convergence failure.')

    return rho


def steady(
    spin_system: dict,
    P: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix | None = None,
    method: str | None = None,
) -> np.ndarray | sps.spmatrix:
    """Steady state under the repeated action by the same
    dissipative evolution propagator."""

    # Default initial guess
    if rho is None:
        if spin_system['bas']['formalism'] == 'sphten-liouv':
            rho = np.zeros(P.shape[1], dtype=complex)
            rho[0] = 1.0
        else:
            dim = int(np.sqrt(P.shape[1]))
            rho = np.eye(dim, dtype=complex).reshape(-1, order='F') / dim

    # Default method
    if method is None:
        method = 'newton'

    # Check consistency
    _grumble(spin_system, P, rho, method)

    # A column guess, full or sparse, is worked on as the 1-D vector the solvers take
    # DIV: 256b8524005aa9f091f0e2
    guess_is_sparse = sps.issparse(rho)
    guess_is_column = guess_is_sparse or rho.ndim == 2
    if guess_is_sparse:
        rho = rho.toarray()

    # Work on a copy of the initial guess, so that the caller's array is left alone
    # DIV: dcd3393efe9142f374d142
    rho = np.array(rho, copy=True)
    if guess_is_column:
        rho = rho.reshape(-1)

    # Promote an integer guess to float, since an integer array would
    # truncate every Newton correction written into it
    # DIV: 4f950b1c6f6b56d7cd34b7
    if np.issubdtype(rho.dtype, np.integer):
        rho = rho.astype(float)

    # Pick the method
    if method == 'squaring':
        # Iteration stats
        cheap_diff = 1.0
        n_iter = 1

        # Trace functional of the stretched density matrix
        u0 = _trace_functional(spin_system, P)

        # Keep going
        while cheap_diff > spin_system['tols']['stst_tol']:
            # Compute the square
            Psq = clean_up(spin_system, P @ P, spin_system['tols']['prop_chop'])

            # Pin the trace conservation row exactly
            if u0 is not None:
                dim = int(np.sqrt(P.shape[1]))
                Psq = Psq - (u0 / dim) @ (u0.conj().T @ Psq - u0.conj().T)

                # A dense array minus a sparse matrix is an np.matrix, and the iteration keeps a plain array
                if isinstance(Psq, np.matrix):
                    Psq = np.asarray(Psq)

            # Compute the difference and close the loop
            if sps.issparse(Psq) and sps.issparse(P):
                cheap_diff = abs(Psq - P).max()
            else:
                cheap_diff = np.max(
                    np.abs((Psq.toarray() if sps.issparse(Psq) else Psq) - (P.toarray() if sps.issparse(P) else P))
                )
            P = Psq
            n_iter += 1

            # Detect algorithm stagnation
            if n_iter > 30:
                raise RuntimeError('steady state convergence failure.')

        # Compute the state
        rho = P @ rho

    elif method == 'newton':
        # Get the Jacobian
        if sps.issparse(P):
            J = P - sps.eye(P.shape[0], format='csc')
        else:
            J = P - np.eye(P.shape[0])

        # Trace pinning is used in the Zeeman formalism only
        u0 = _trace_functional(spin_system, P)
        if u0 is not None:
            rho = _newton_trace_pinned(spin_system, P, J, rho, u0)
            return _guess_form(rho, guess_is_column, guess_is_sparse and sps.issparse(P))

        # Pre-factor the Jacobian (exclude first row/column)
        J_sub = J[1:, 1:]
        if sps.issparse(J_sub):
            solve = _sparse_solver(J_sub)
        else:
            from scipy.linalg import lu_factor, lu_solve

            lu_factors = lu_factor(J_sub)

            def solve(rhs: np.ndarray) -> np.ndarray:
                return lu_solve(lu_factors, rhs)

        # Initialise du norm
        du_norm = 1.0

        # Iteration counter
        n_iter = 0

        # Newton iteration
        while du_norm > spin_system['tols']['stst_tol']:
            # Compute the residual
            r = (P @ rho - rho)[1:]

            # Re-use LU factors
            # DIV: 2b1e34d5a12fbc0e37a9ad
            du = -_solve_real_factors(solve, J_sub.dtype, r)

            # Update the steady state
            # DIV: 4f950b1c6f6b56d7cd34b7
            if np.iscomplexobj(du) and not np.iscomplexobj(rho):
                rho = rho.astype(complex)
            rho[1:] = rho[1:] + du
            du_norm = np.linalg.norm(du, 2)
            n_iter += 1

            # Detect algorithm stagnation
            if n_iter > 10:
                raise RuntimeError('steady state convergence failure.')

    else:
        # Complain and bomb out
        raise ValueError('unknown steady state calculation method.')

    # The Newton update writes into the guess's storage, and the product with P is sparse when both factors are
    return _guess_form(rho, guess_is_column, guess_is_sparse and (method == 'newton' or sps.issparse(P)))


def _guess_form(rho: np.ndarray, is_column: bool, is_sparse: bool) -> np.ndarray | sps.spmatrix:
    """The solvers' 1-D vector, in the form the guess it came from asks for.

    Parameters
    ----------
    rho : ndarray
        The steady state, a 1-D vector.

    is_column : bool
        Whether the guess was a column, which a 1-D guess is not.

    is_sparse : bool
        Whether the result is held as a sparse column.

    Returns
    -------
    ndarray or scipy sparse matrix
        The vector as it came for a 1-D guess, a column otherwise.
    """

    # A sparse guess comes back as a sparse column
    if is_sparse:
        return sps.csc_matrix(rho.reshape(-1, 1))

    # A full column comes back as a full column, and a 1-D guess as it came
    if is_column:
        return rho.reshape(-1, 1)
    return rho


def _sparse_solver(matrix: sps.spmatrix) -> Callable[[np.ndarray], np.ndarray]:
    """Back-substitution against the LU factors of a sparse matrix, an exactly singular one included.

    Parameters
    ----------
    matrix : scipy sparse matrix
        Square matrix to factorise.

    Returns
    -------
    callable
        Takes a right hand side and returns the solution of the linear system.
    """

    # SuperLU refuses an exact zero pivot, and that refusal is the only one taken up here
    # DIV: b4c696543a99402d6f4f59
    try:
        return spla.splu(matrix.tocsc()).solve
    except RuntimeError as failure:
        if str(failure) != 'Factor is exactly singular':
            raise

    # Factorise densely instead, which goes on past the zero pivot
    permutation, lower, upper = sla.lu(matrix.toarray())

    def solve(rhs: np.ndarray) -> np.ndarray:
        warnings.warn('Matrix is singular to working precision.', sla.LinAlgWarning, stacklevel=2)
        return _sparse_substitution(permutation, lower, upper, rhs)

    return solve


def _sparse_substitution(permutation: np.ndarray, lower: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Triangular solves in which a value reaches only the rows with a nonzero factor element.

    Parameters
    ----------
    permutation : ndarray
        Row permutation of the factorisation, permutation @ lower @ upper.

    lower : ndarray
        Unit lower triangular factor.

    upper : ndarray
        Upper triangular factor, whose diagonal may hold an exact zero.

    rhs : ndarray
        Right hand side of the linear system.

    Returns
    -------
    ndarray
        Solution of the linear system, with IEEE values at a zero pivot.
    """

    # Work on a permuted copy of the right hand side, by index: a dense product would spread a NaN through the zeros
    solution = rhs[np.argmax(permutation, axis=0)].astype(np.result_type(lower, rhs))
    dim = solution.size

    # A zero pivot gives the IEEE results of division by zero, not an error
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        # Forward substitution over the stored elements of each column
        for k in range(dim):
            rows = k + 1 + np.flatnonzero(lower[k + 1 :, k])
            solution[rows] = solution[rows] - lower[rows, k] * solution[k]

        # Backward substitution over the stored elements of each column
        for k in range(dim - 1, -1, -1):
            solution[k] = solution[k] / upper[k, k]
            rows = np.flatnonzero(upper[:k, k])
            solution[rows] = solution[rows] - upper[rows, k] * solution[k]

    return solution


def _solve_real_factors(
    solve: Callable[[np.ndarray], np.ndarray], factor_dtype: np.dtype, rhs: np.ndarray
) -> np.ndarray:
    """Apply an LU factorisation to a right hand side that may be complex.

    Parameters
    ----------
    solve : callable
        Back-substitution against the stored LU factors.

    factor_dtype : numpy.dtype
        Element type the factors were computed in.

    rhs : ndarray
        Right hand side of the linear system.

    Returns
    -------
    ndarray
        Solution of the linear system.
    """

    # Real factors take a complex right hand side one part at a time
    if np.iscomplexobj(rhs) and not np.issubdtype(factor_dtype, np.complexfloating):
        return solve(np.real(rhs)) + 1j * solve(np.imag(rhs))

    return solve(rhs)


def _grumble(spin_system: dict, P: np.ndarray | sps.spmatrix, rho: np.ndarray | sps.spmatrix, method: str) -> None:
    """Consistency enforcement for steady."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('steady state is only available for sphten-liouv and zeeman-liouv formalisms.')

    if P.shape[0] != P.shape[1]:
        raise ValueError('P must be a square matrix.')

    if not isinstance(method, str) or method not in ('newton', 'squaring'):
        raise ValueError("method must be 'newton' or 'squaring'.")

    if spin_system['bas']['formalism'] == 'sphten-liouv':
        P_dense = P.toarray() if sps.issparse(P) else P
        if P_dense[0, 0] != 1 or np.linalg.norm(P_dense[0, 1:], 2) != 0:
            raise ValueError('P(1,:) must be [1 0 0 0 ...].')

        if np.linalg.norm(P_dense[1:, 0], 2) == 0:
            raise ValueError('the relaxation superoperator must be thermalised.')

    else:
        u0 = _unit_state(int(np.sqrt(P.shape[1])))

        # Take the Euclidean norm of each vector, dense or sparse alike
        # DIV: 7c4a0e93b2d51687fa30c9
        if _vector_norm(u0.conj().T @ P - u0.conj().T) > 1e-10 * _vector_norm(u0):
            raise ValueError('P must conserve the density matrix trace.')

        if _vector_norm(P @ u0 - u0) == 0:
            raise ValueError('the relaxation superoperator must be thermalised.')

    # A 1-D vector stands for a column, and an N-by-1 matrix, full or sparse, is accepted
    if rho.ndim != 1 and not (rho.ndim == 2 and rho.shape[1] == 1):
        raise ValueError('rho must be a column vector.')

    # Read the guess as a vector, whatever its storage
    guess = rho.toarray().reshape(-1) if sps.issparse(rho) else np.asarray(rho).reshape(-1)

    if spin_system['bas']['formalism'] == 'sphten-liouv':
        if guess[0] != 1:
            raise ValueError('rho[0] must be equal to 1.')

    else:
        u0 = _unit_state(int(np.sqrt(P.shape[1])))
        if abs((u0.conj().T @ guess).ravel()[0] - 1) > 1e-10:
            raise ValueError('rho must have unit trace.')


# People in Seville protested against mosquitoes
# spreading the West Nile fever.
#
# News section
# of The Spectator
