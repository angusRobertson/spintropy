"""
Propagation step function. Computes the action by a matrix exponential
without compuing that exponential. Supports one-, two-, and three-point
product quadratures. Syntax:

    rho = step(spin_system, L, rho, time_step)

Parameters:

    L          - Liouvillian or Hamiltonian to be used for
                 propagation; centre point piecewise-constant
                 rule if one matrix is supplied, piecewise-
                 linear rule if two matrices [left, right]
                 are supplied, piecewise-quadratic if three
                 matrices [left, midpoint, right] are given.
                 If L is assembled manually from Hamiltonian
                 commutation superoperator H, relaxation
                 superoperator R, and kinetics superoperator
                 K, use L = H + 1j*R + 1j*K

                 State-dependent evolution generators are
                 supported: if L[0] is a function handle (see
                 iserstep() documentation), L[1] is current
                 time, and L[2] is the method (see iserstep()
                 documentation), the problem is routed to a
                 an appropriate Lie group solver.

    rho        - state vector or density matrix

    time_step  - length of the time step to take

Outputs:

    rho        - state vector or density matrix

Note: we initially had a faithful implementation of the Krylov process
      here - subspace, orthogonalisation, projection, etc., but in all
      our testing it was much inferior to the reordered Taylor process
      that is currently implemented below.

Note: the peculiar sequence of algebraic operations in the code below
      is designed to minimise the memory footprint in large cases.

Translated from step.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    a.acharya@soton.ac.uk
    c.musselwhite@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=step.m

"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import warnings
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import Polyadic, clean_up, cheap_norm, mtimes_fallback, report, parfor, num2str, is_serial
from spintropy.kernel.backend import get_backend, to_gpu, is_gpu
from spintropy.kernel.utilities.poolsize import _cpu_count
from spintropy.kernel.overloads.polyadic.allfinite import allfinite

# Stored generator entries times state columns from which the Taylor series
# of a single CSC or CSR generator runs in row blocks, one thread per block
_THREADED_TAYLOR_MIN_WORK = 1_000_000

# Row-block boundaries of the threaded Taylor series fall on multiples of this
_THREADED_TAYLOR_ALIGN_ROWS = 64

# Members of a stack that the small-matrix bypass sends to a worker as one task
# KEEP: 9fe535dca7d494c8436ceb
_BYPASS_MEMBERS_PER_TASK = 16


def _step_algorithm(rho_member, spin_system, L, time_step, nsteps):
    """One element of the rho stack, which is the loop's item."""

    # Call the commutator series procedure
    return _comm_series(spin_system, L, rho_member, time_step, nsteps)


def _bypass_algorithm(rho_member, P):
    """One element of the rho stack, which is the loop's item, under the small-matrix expm bypass."""

    # Apply the propagator by similarity transformation
    return P @ rho_member @ P.conj().T


def step(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix],
    rho: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix],
    time_step: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix]:
    """Propagation step function."""

    # If L[0] is a function handle, route to iserstep
    if isinstance(L, list) and (len(L) == 3) and callable(L[0]):
        # Call state-dependent evolution generator solver
        from spintropy import iserstep

        return iserstep(spin_system, L, rho, time_step)

    # Convert deprecated np.matrix to ndarray (arises from dense+sparse arithmetic)
    if isinstance(L, np.matrix):
        L = np.asarray(L)
    elif isinstance(L, list):
        L = [np.asarray(Li) if isinstance(Li, np.matrix) else Li for Li in L]

    # Check consistency
    _grumble(L, rho, time_step)

    # A number state is a matrix of one element
    if not isinstance(rho, list):
        rho = _number_as_matrix(rho)

    # Zero time step shortcut
    if time_step == 0:
        return _narrow(rho)

    # A number is a matrix of one element, and one element beside a larger matrix is that multiple of the unit matrix
    # DIV: 09e257b43b6d522ca7e7fc
    L, rho = _scalars_as_matrices(L, rho, spin_system['bas']['formalism'])

    # Do we want to run on GPU?
    want_gpu = 'gpu' in spin_system['sys']['enable']

    # Is the generator already on GPU?
    if not isinstance(L, list):
        if want_gpu and not is_gpu(L):
            L = to_gpu(L)
    else:
        L = [to_gpu(Ln) if (want_gpu and not is_gpu(Ln)) else Ln for Ln in L]

    # Is the state already on GPU?
    if not isinstance(rho, list):
        if want_gpu and not is_gpu(rho):
            rho = to_gpu(rho)
    else:
        rho = [to_gpu(rn) if (want_gpu and not is_gpu(rn)) else rn for rn in rho]

    # Is it expm(A)*x (wavefunctions or state vectors)?
    expm_times_vec = spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef')

    # expm(A)*rho*expm(-A)
    if not expm_times_vec:
        # Process Lie generators
        if isinstance(L, list) and len(L) == 2:
            # Two-point Lie quadrature
            from spintropy import isergen

            L = isergen(L[0], None, L[1], time_step)

        elif isinstance(L, list) and len(L) == 3:
            # Three-point Lie quadrature
            from spintropy import isergen

            L = isergen(L[0], L[1], L[2], time_step)

        # Fast bypass for small density matrices
        if _get_dim(L) < spin_system['tols']['small_matrix']:
            # Densify the generator where it lives
            bk = get_backend()
            if bk.issparse_any(L):
                L_dense = L.toarray()
            elif is_gpu(L):
                L_dense = L
            else:
                L_dense = np.asarray(L)

            # Exponentiate with the expm of the device that holds the generator
            # DIV: 39dc94b9a880c4e9dbdd4d
            expm = bk.expm if bk.is_gpu(L) else sla.expm
            P = expm(-1j * L_dense * time_step)

            # A list of matrices
            if isinstance(rho, list):
                # Parallel over the stack
                # KEEP: 60250694345debcd3cd37b
                rho = parfor(
                    _bypass_algorithm,
                    rho,
                    (P,),
                    serial=False,
                    chunksize=_BYPASS_MEMBERS_PER_TASK,
                )

            else:
                # A matrix
                rho = P @ rho @ P.conj().T

            # Shortcut
            return _narrow(rho)

        else:
            # Subdivide the time step to ensure monotonic convergence
            norm_gen = cheap_norm(L) * abs(time_step)
            nsteps = int(np.ceil(norm_gen / 2))

            # Step checks
            if nsteps > 1e4:
                # Catch the common mistake of supplying wildly
                # unreasonable |L*dt|
                raise ValueError('either dt is too long, or L is too big: |L*dt|>1e4, check both.')

            elif nsteps > 100:
                # Warn user if too many substeps are needed
                report(
                    spin_system, 'WARNING: ' + num2str(nsteps) + ' substeps required, consider using evolution() here.'
                )

            # Check if we have a matrix or a list of matrices
            if not isinstance(rho, list):
                # Encapsulate into a list
                return_numeric = True
                rho = [rho]

            else:
                # Keep the list
                return_numeric = False

            # Decide if parallelisation would be beneficial
            parfor_makes_sense = (_get_dim(rho) > 256) and (len(rho) > 32) and (not want_gpu)

            # Parallel loop over rho stack
            # KEEP: 60250694345debcd3cd37b
            rho = parfor(
                _step_algorithm,
                rho,
                (spin_system, L, time_step, nsteps),
                serial=not parfor_makes_sense,
            )

            # Strip the list if needed
            if return_numeric:
                rho = rho[0]

    # expm(A)*rho
    else:
        # Make sure state is full (dense)
        bk = get_backend()
        if bk.issparse_any(rho):
            rho = rho.toarray()
        if not is_gpu(rho):
            rho = np.asarray(rho, dtype=complex)
        elif rho.dtype != complex:
            rho = rho.astype(complex)

        # Get the scaling factor, with the array module of the device that holds the state
        # DIV: a93a5959b0c8adb6884904
        xp = bk.xp if bk.is_gpu(rho) else np
        scaling = float(xp.max(xp.abs(rho)))

        # Catch zeros
        if scaling == 0:
            report(spin_system, 'WARNING: all-zero state received')
            return _narrow(rho)

        # Scale the state
        rho = rho / scaling

        # Subdivide the time step
        if not isinstance(L, list):
            norm_mat = cheap_norm(L) * abs(time_step)
        else:
            norm_mat = max(cheap_norm(Li) for Li in L) * abs(time_step)
        nsteps = int(np.ceil(norm_mat / 2))

        # Step checks
        if nsteps > 1e4:
            # Catch the common mistake of supplying wildly
            # unreasonable |L*dt|
            raise ValueError('either dt is too long, or L is too big: |L*dt|>1e4, check both.')

        elif nsteps > 100:
            # Warn user if too many substeps are needed
            report(spin_system, 'WARNING: ' + num2str(nsteps) + ' substeps required, consider using evolution() here.')

        # Call Taylor-times-vector procedure
        rho = _reordered_taylor(L, rho, time_step, nsteps)

        # Scale the result back
        rho = scaling * rho

    # KEEP: 3b3637ed0e84de478f1e43

    return _narrow(rho)


def _comm_series(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    time_step: int | float | np.integer | np.floating,
    nsteps: int,
) -> np.ndarray | sps.spmatrix:
    """Commutator series procedure for Hilbert space propagation
    of density matrices via expm(A)*rho*expm(-A)."""

    # Convergence tolerance
    tol = np.finfo(float).eps

    # Clean up the density matrix
    rho = clean_up(spin_system, rho, tol)

    # Get the scaling factor
    scaling = cheap_norm(rho)

    # Catch zeroes
    if scaling == 0:
        report(spin_system, 'WARNING: all-zero state received')
        return rho

    # Scale density matrix
    rho = rho / scaling

    # Loop over substeps
    for n in range(nsteps):
        # Start commutator series
        next_term = rho
        if sps.issparse(rho):
            next_term = rho.copy()
        elif isinstance(rho, np.ndarray):
            next_term = rho.copy()
        elif is_gpu(rho):
            next_term = rho.copy()
        iteration = 1

        # Sum up the series
        while _get_nnz(next_term) > 0:
            # Compute the next term in the commutator series
            # DIV: 487fa6a486303a1aed9749
            next_term = (-1j * (time_step / nsteps) / iteration) * (
                mtimes_fallback(spin_system, L, next_term) - mtimes_fallback(spin_system, next_term, L)
            )

            # Clean up the term
            next_term = clean_up(spin_system, next_term, tol)

            # Add and increment the counter
            rho = rho + next_term
            iteration = iteration + 1

        # Complain if the problem is badly scaled
        if iteration > 32:
            warnings.warn(
                'loss of accuracy in the commutator series, iter='
                + num2str(iteration)
                + ', use evolution() here instead of step()'
            )

        # Final clean-up for this substep
        rho = clean_up(spin_system, rho, tol)

    # Scale the result back
    rho = scaling * rho

    return rho


def _reordered_taylor(
    L: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix],
    rho: np.ndarray,
    t: int | float | np.integer | np.floating,
    nsteps: int,
) -> np.ndarray:
    """Taylor-times-vector procedure for Liouville space propagation."""

    # A large CSC or CSR generator computes each term in row blocks, in threads
    # DIV: 336bef61b34d1b6561c57b
    n_threads = _taylor_thread_count(L, rho, nsteps)
    if n_threads > 1:
        csr_generator = L.tocsr()
        if csr_generator.has_canonical_format:
            return _reordered_taylor_threaded(csr_generator, rho, t, nsteps, n_threads)

    # The array module of the device that holds the state
    # DIV: 3f1f3eceaea346203fb2d6
    bk = get_backend()
    xp = bk.xp if bk.is_gpu(rho) else np

    # Loop over substeps
    for n in range(nsteps):
        # Start the Taylor series
        next_term = rho.copy()
        k = 1
        tol = np.finfo(float).eps

        # Loop until convergence
        while int(xp.count_nonzero(xp.abs(next_term) > tol)) > 0:
            if not isinstance(L, list):
                # Centre point piecewise-constant propagator
                next_term = -(1j / k) * (t / nsteps) * (L @ next_term)

            elif len(L) == 2:
                # Re-usable intermediates
                rho_a = L[0] @ next_term
                rho_b = L[1] @ next_term

                # Left edge + right edge piecewise-linear propagator
                next_term = -(1j / 2) * (1 / k) * (t / nsteps) * (rho_a + rho_b) + (1 / 6) * (1 / k) * (
                    t**2 / nsteps
                ) * (L[0] @ rho_b - L[1] @ rho_a)

            elif len(L) == 3:
                # Re-usable intermediates
                rho_a = L[0] @ next_term
                rho_b = L[1] @ next_term
                rho_c = L[2] @ next_term

                # Left edge + midpoint + right edge
                # piecewise-quadratic propagator
                next_term = -(1j / 6) * (1 / k) * (t / nsteps) * (rho_a + 4 * rho_b + rho_c) + (1 / 12) * (1 / k) * (
                    t**2 / nsteps
                ) * (L[0] @ rho_c - L[2] @ rho_a)

            # Add the next term and increment
            rho = rho + next_term
            k = k + 1

        # Display non-monotonic convergence warning
        if k > 32:
            warnings.warn(
                'loss of accuracy in the Taylor series, k=' + num2str(k) + ', use evolution() here instead of step()'
            )

    return rho


def _taylor_thread_count(
    L: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix],
    rho: np.ndarray,
    nsteps: int,
) -> int:
    """Threads for the row-block Taylor series, or zero where the serial loop must run."""

    # Only a single CSC or CSR generator, acting on a host array
    if isinstance(L, list) or (not sps.issparse(L)) or (L.format not in ('csc', 'csr')):
        return 0
    if (not isinstance(rho, np.ndarray)) or (rho.ndim not in (1, 2)) or (nsteps < 1):
        return 0

    # Only where the measured work makes the threads pay
    n_cols = 1 if rho.ndim == 1 else rho.shape[1]
    if L.nnz * n_cols < _THREADED_TAYLOR_MIN_WORK:
        return 0

    # Never in a pool worker, under SPINTROPY_SERIAL=1, or on one core
    if is_serial():
        return 0
    n_threads = _cpu_count()
    if n_threads < 2:
        return 0

    return n_threads


def _reordered_taylor_threaded(
    L: sps.csr_matrix | sps.csr_array,
    rho: np.ndarray,
    t: int | float | np.integer | np.floating,
    nsteps: int,
    n_threads: int,
) -> np.ndarray:
    """Taylor-times-vector procedure for a single canonical CSR generator, with
    every term computed, scaled, added and tested in row blocks, one thread per block."""

    # Row blocks of about equal stored entries
    blocks = _csr_row_blocks(L, n_threads)

    # A C-ordered copy of the state, accumulated in place
    rho = np.array(rho, dtype=np.result_type(rho.dtype, L.dtype, np.complex128), order='C', copy=True)
    tol = np.finfo(float).eps

    # One thread per block, for this call only
    with ThreadPoolExecutor(max_workers=len(blocks)) as executor:
        # Loop over substeps
        for n in range(nsteps):
            # Start the Taylor series
            old_term = rho.copy()
            new_term = np.empty_like(rho)
            k = 1

            # Loop until convergence
            still_above_tol = int(np.count_nonzero(np.abs(old_term) > tol)) > 0
            while still_above_tol:
                # Every block computes its rows of the next term and adds them in
                coeff = -(1j / k) * (t / nsteps)
                futures = [
                    executor.submit(_taylor_block, block, old_term, new_term, rho, coeff, tol) for block in blocks
                ]

                # Every block has finished before the terms swap
                # KEEP: abe139313c093dae500f4f
                still_above_tol = any([future.result() for future in futures])
                old_term, new_term = new_term, old_term
                k = k + 1

            # Display non-monotonic convergence warning
            if k > 32:
                warnings.warn(
                    'loss of accuracy in the Taylor series, k='
                    + num2str(k)
                    + ', use evolution() here instead of step()'
                )

    return rho


def _taylor_block(
    block: tuple[int, int, sps.csr_array],
    old_term: np.ndarray,
    new_term: np.ndarray,
    rho: np.ndarray,
    coeff: complex,
    tol: float,
) -> bool:
    """One row block of one Taylor term: writes its rows of the next term into new_term,
    adds them to rho, and returns whether any of them is still above tol."""

    # Compute, scale and add this block's rows of the next term
    row_start, row_stop, generator_rows = block
    np.multiply(coeff, generator_rows @ old_term, out=new_term[row_start:row_stop])
    rho[row_start:row_stop] += new_term[row_start:row_stop]

    # Say whether any of these rows is still above the tolerance
    return int(np.count_nonzero(np.abs(new_term[row_start:row_stop]) > tol)) > 0


def _csr_row_blocks(
    L: sps.csr_matrix | sps.csr_array,
    n_blocks: int,
) -> list[tuple[int, int, sps.csr_array]]:
    """At most n_blocks contiguous row blocks of a CSR matrix, holding about equal
    numbers of its stored entries, as (row_start, row_stop, those rows of L) triples."""

    # Cut where the running count of stored entries reaches each share
    n_rows = L.shape[0]
    n_stored = int(L.indptr[-1])
    cuts = [0]
    for n in range(1, n_blocks):
        row = int(np.searchsorted(L.indptr, n * n_stored / n_blocks))

        # Every cut but the last falls on a whole number of alignment units
        # KEEP: b4b7bca954553f87b8673d
        row = row - row % _THREADED_TAYLOR_ALIGN_ROWS
        cuts.append(min(max(row, cuts[-1]), n_rows))
    cuts.append(n_rows)

    # The rows between consecutive cuts, dropping a block that has none
    blocks = []
    for row_start, row_stop in zip(cuts[:-1], cuts[1:]):
        if row_stop > row_start:
            first, last = L.indptr[row_start], L.indptr[row_stop]
            generator_rows = sps.csr_array(
                (L.data[first:last], L.indices[first:last], L.indptr[row_start : row_stop + 1] - first),
                shape=(row_stop - row_start, L.shape[1]),
                copy=False,
            )
            blocks.append((row_start, row_stop, generator_rows))

    return blocks


def _get_dim(L: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix]) -> int:
    """Returns the first dimension of a matrix or a list of matrices."""
    if isinstance(L, list):
        return L[0].shape[0]
    return L.shape[0]


def _get_nnz(A: np.ndarray | sps.spmatrix) -> int:
    """Returns number of non-zero elements in a matrix or array."""
    bk = get_backend()
    return bk.get_nnz(A)


def _narrow(
    value: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix],
) -> np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix]:
    """Drops an all-zero imaginary part from a dense, sparse or stacked result; anything else passes untouched."""

    # A stack narrows member by member
    if isinstance(value, list):
        return [_narrow(element) for element in value]

    # A sparse matrix keeps its sparsity pattern
    if sps.issparse(value):
        if np.iscomplexobj(value.data) and not np.any(value.data.imag):
            return value.real
        return value

    # A dense array gets a store of its own, so that the complex one can be freed
    if isinstance(value, np.ndarray) and np.iscomplexobj(value) and not np.any(value.imag):
        return value.real.copy()

    return value


def _is_number(x: object) -> bool:
    """Whether x is a Python or NumPy number; a boolean is not one."""
    return isinstance(x, (int, float, complex, np.number)) and not isinstance(x, bool)


def _is_boolean_or_text(x: object) -> bool:
    """Whether x is a boolean or a character string, or an array of them."""
    return isinstance(x, (bool, str, bytes)) or getattr(getattr(x, 'dtype', None), 'kind', '') in ('b', 'U', 'S')


def _scalars_as_matrices(
    L: np.ndarray | sps.spmatrix | complex | list,
    rho: np.ndarray | sps.spmatrix | complex | list,
    formalism: str,
) -> tuple[np.ndarray | sps.spmatrix | list, np.ndarray | sps.spmatrix | list]:
    """The generator and the state with every number as a 1x1 array, and with a 1x1 generator beside a larger
    state, or in Hilbert space a 1x1 state beside a larger generator, as that multiple of the unit matrix."""

    # A list of states is a stack in Hilbert space only
    hilbert = formalism not in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef')

    # Numbers become matrices of one element
    L = [_number_as_matrix(Ln) for Ln in L] if isinstance(L, list) else _number_as_matrix(L)
    if not isinstance(rho, list):
        rho = _number_as_matrix(rho)
    elif hilbert:
        rho = [_number_as_matrix(rn) for rn in rho]

    # One element of generator beside a larger state
    state_dim = _row_count(rho)
    if isinstance(L, list):
        L = [_multiple_of_unit(Ln, state_dim, True) for Ln in L]
    else:
        L = _multiple_of_unit(L, state_dim, True)

    # One element of state beside a larger generator
    if hilbert:
        generator_dim = _row_count(L)
        if isinstance(rho, list):
            rho = [_multiple_of_unit(rn, generator_dim, False) for rn in rho]
        else:
            rho = _multiple_of_unit(rho, generator_dim, False)

    return L, rho


def _number_as_matrix(x: np.ndarray | sps.spmatrix | complex) -> np.ndarray | sps.spmatrix:
    """A number as a 1x1 array, an integer as the double it stands for; anything else as it is."""

    if _is_number(x):
        matrix = np.array([[x]])
        return matrix.astype(float) if matrix.dtype.kind in 'iu' else matrix
    return x


def _multiple_of_unit(x: np.ndarray | sps.spmatrix, dim: int, sparse: bool) -> np.ndarray | sps.spmatrix:
    """A 1x1 NumPy array or SciPy sparse matrix as that multiple of the unit matrix of a dimension above one,
    sparse or dense; anything else as it is."""

    if dim > 1 and (isinstance(x, np.ndarray) or sps.issparse(x)) and x.shape == (1, 1):
        value = x.toarray()[0, 0] if sps.issparse(x) else x[0, 0]
        return value * sps.eye(dim, format='csc') if sparse else value * np.eye(dim)
    return x


def _row_count(x: np.ndarray | sps.spmatrix | list) -> int:
    """The row count of a matrix, a vector, or the first member of a list; one for anything without a shape."""

    if isinstance(x, list):
        return _row_count(x[0]) if len(x) > 0 else 1
    shape = getattr(x, 'shape', None)
    return int(shape[0]) if shape else 1


def _is_valid_array(x: np.ndarray | sps.spmatrix | complex) -> bool:
    """Check if x is numeric: a number, or a NumPy, SciPy sparse or CuPy array, a Polyadic or another object with
    a matrix product. Booleans and character strings are not numeric, alone or as the data type of an array."""
    bk = get_backend()
    if _is_boolean_or_text(x):
        return False
    return _is_number(x) or isinstance(x, np.ndarray) or sps.issparse(x) or bk.is_gpu(x) or hasattr(x, '__matmul__')


def _all_finite(x: np.ndarray | sps.spmatrix | complex) -> bool:
    """Finiteness of a number, of a dense, sparse or GPU array or of a Polyadic; True for anything else."""
    bk = get_backend()
    if _is_number(x):
        return bool(np.isfinite(x))
    if sps.issparse(x):
        return bool(np.all(np.isfinite(x.data)))
    if isinstance(x, np.ndarray):
        return bool(np.all(np.isfinite(x)))
    if bk.is_gpu(x):
        data = x.data if bk.issparse_any(x) else x
        return bool(bk.xp.all(bk.xp.isfinite(data)))

    # A Polyadic answers for its cores, prefixes and suffixes
    if isinstance(x, Polyadic):
        return bool(allfinite(x))
    return True


def _grumble(
    L: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix],
    rho: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix],
    time_step: int | float | np.integer | np.floating,
) -> None:
    """Input validation for step."""

    # Check time_step
    if not np.isscalar(time_step) or _is_boolean_or_text(time_step):
        raise ValueError('time_step must be a scalar.')

    # Check L
    if not isinstance(L, list):
        if not _is_valid_array(L):
            raise ValueError('L must be a matrix or a list of matrices.')

    if isinstance(L, list):
        for n in range(len(L)):
            if not _is_valid_array(L[n]):
                raise ValueError('L must be a matrix or a list of matrices.')

    # Check rho
    if not isinstance(rho, list):
        if not _is_valid_array(rho):
            raise ValueError('L must be a matrix, a vector, or a list thereof.')

    # Check L is finite
    if not isinstance(L, list):
        if not _all_finite(L):
            raise ValueError('evolution generator is not finite.')
    else:
        for n in range(len(L)):
            if not _all_finite(L[n]):
                raise ValueError('evolution generator is not finite.')

    # Check rho is finite
    if not isinstance(rho, list):
        if not _all_finite(rho):
            raise ValueError('state descriptor is not finite.')
    else:
        for n in range(len(rho)):
            if not _all_finite(rho[n]):
                raise ValueError('state descriptor is not finite.')


# Evans boldly put 50 atm of ethylene in a cell with 25 atm of oxygen. The
# apparatus subsequently blew up, but luckily not before he had obtained
# the spectra shown in Figure 8.
#
# A.J. Mehrer and R.S. Mulliken, Chem. Rev. 69 (1969) 639-656.
