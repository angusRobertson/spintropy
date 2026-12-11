"""
Calculates exponential propagator exp(-1i*L*timestep) using
scaled and squared Taylor series method.

Syntax:

    P = propagator(spin_system, L, timestep)

Parameters:

    L          - Hamiltonian or Liouvillian matrix. If L is
                 assembled manually from Hamiltonian commutation
                 superoperator H, relaxation superoperator R,
                 and kinetics superoperator K, use L=H+1i*R+1i*K

    timestep   - propagation time step

Outputs:

    P          - propagator matrix

Note: GPUs are supported, add 'gpu' to sys['enable'] list during
      calculation setup.

Note: propagator caching (https://doi.org/10.1063/1.4928978) is
      supported, add 'prop_cache' to sys['enable'] list to enable.

Note: we did have Chebyshev and Newton series here at one point,
      as well as the Pade method. None of them had lived up to
      their marketing.

Translated from propagator.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=propagator.m

"""

from __future__ import annotations

import os
import time
import pickle
import numpy as np
import scipy.sparse as sps
import scipy.linalg as sla

from spintropy import add_citation, clean_up, cheap_norm, md5_hash, mtimes_fallback, report, num2str
from spintropy.kernel.backend import get_backend, to_gpu, to_cpu, is_gpu, issparse_any, gpu_worthwhile


@add_citation('Goodwin2015', 'Propagator caching')
def propagator(
    spin_system: dict, L: np.ndarray | sps.spmatrix, timestep: int | float | np.integer | np.floating | np.ndarray
) -> np.ndarray | sps.spmatrix:
    """Calculates exponential propagator using scaled and squared
    Taylor series method."""

    # Convert deprecated np.matrix to ndarray (arises from dense+sparse arithmetic)
    if isinstance(L, np.matrix):
        L = np.asarray(L)

    # Check consistency
    _grumble(L, timestep)

    # A size-one array is the scalar it holds
    if isinstance(timestep, np.ndarray):
        timestep = timestep.item()

    # Start the timer
    t_start = time.time()

    # Fast bypass for small matrices
    if L.shape[0] < spin_system['tols']['small_matrix']:
        L_dense = L.toarray() if issparse_any(L) else L
        expm = get_backend().expm if is_gpu(L) else sla.expm
        return expm((-1j * timestep) * L_dense)

    # Check the cache
    if 'prop_cache' in spin_system['sys'].get('enable', []):
        # Hash the generator, the step, and the numerical policy
        prop_hash = md5_hash(
            [
                L,
                timestep,
                spin_system['tols']['prop_chop'],
                spin_system['tols']['small_matrix'],
                spin_system['tols']['dense_matrix'],
                'clean-up' in spin_system['sys']['disable'],
                'gpu' in spin_system['sys']['enable'],
            ]
        )

        # Generate the cache record name in the scratch directory
        filename = os.path.join(spin_system['sys']['scratch'], 'spinach_prop_' + prop_hash + '.pkl')

        # Check if the file exists
        if os.path.isfile(filename):
            # Try to use
            try:
                # Try to load the cache record
                with open(filename, 'rb') as fh:
                    P = pickle.load(fh)
                load_time = time.time() - t_start

                # A record written before the conversion below can hold an np.matrix
                if isinstance(P, np.matrix):
                    P = np.asarray(P)

                # Report the stats and return the cached propagator
                report(spin_system, 'cache record loaded in ' + num2str(load_time) + ' seconds')
                _report_prop_stats(spin_system, P)
                return P

            except Exception:
                # Do not make a fuss on fail
                report(spin_system, 'could not read the cache record, recomputing...')

        else:
            # Let the user know the propagator is being computed
            report(spin_system, 'cache record not found, computing...')

    # Set and clean up a shorthand for -i*L*dt
    A = clean_up(spin_system, (-1j * timestep) * L, spin_system['tols']['prop_chop'])

    # Inform the user about generator densities
    _report_gen_stats(spin_system, A)

    # Estimate the norm
    mat_norm = cheap_norm(A)

    # Check the norm
    if mat_norm > 1e9:
        # The user is doing something silly, bomb out
        raise ValueError('norm of -i*L*dt exceeds 1e9, check your L and your dt.')

    elif mat_norm > 1024:
        # The user is really pushing it, take precautionary measures
        report(spin_system, 'WARNING - time step greatly exceeds the timescale of system dynamics.')
        report(spin_system, "WARNING - exponentiation tolerance tightened up to eps('double').")

        # Localise before tightening, so the caller's tolerance is unchanged
        spin_system = dict(spin_system)
        spin_system['tols'] = dict(spin_system['tols'])
        spin_system['tols']['prop_chop'] = np.finfo(float).eps

    elif mat_norm > 16:
        # Inform the user just in case
        report(spin_system, 'WARNING - time step exceeds the timescale of system dynamics.')

    # A NaN norm would reach the Taylor series, which never ends on it
    # DIV: 4e48ce7cf7c9e24c9a2751
    if np.isnan(mat_norm):
        # A NaN element of the generator
        if np.isnan(L.tocoo().data if issparse_any(L) else L).any():
            raise ValueError('-i*L*dt contains NaN elements, check your L and your dt.')

        # Otherwise an infinity, whose norm the arithmetic above lost to NaN
        raise ValueError('norm of -i*L*dt exceeds 1e9, check your L and your dt.')

    # Determine scaling and squaring parameters
    if mat_norm > 0:
        n_squarings = max(0, int(np.ceil(np.log2(mat_norm))))
    else:
        n_squarings = 0
    scaling_factor = 2**n_squarings
    report(
        spin_system,
        'scaling -i*L*dt down by '
        + num2str(scaling_factor)
        + ' and squaring the propagator '
        + num2str(n_squarings)
        + ' times.',
    )

    # Scale the matrix
    if scaling_factor > 1:
        A = (1.0 / scaling_factor) * A

    # Identify series that eliminate numerical zeros through chopping
    # DIV: 4e69a385e519308e6aed47
    terms_chopped = (spin_system['tols']['prop_chop'] > 0) and ('clean-up' not in spin_system['sys'].get('disable', []))

    # Determine GPU usage from the dimension of the generator
    bk = get_backend()
    want_gpu = gpu_worthwhile(spin_system, A.shape[0], 'propagator')

    if want_gpu:
        # GPU Taylor series: the generator and the running term stay resident,
        # and only the cleaned term comes back to be accumulated into P
        A_gpu = to_gpu(A)
        if issparse_any(A):
            P = sps.eye(A.shape[0], dtype=complex, format='csc')
        else:
            P = np.eye(A.shape[0], dtype=complex)
        next_term = to_gpu(P.copy())
        n = 1

        while (_get_nnz(next_term) > 0) and (terms_chopped or _any_nonzero(next_term)):
            # Compute the next term
            if bk.issparse_any(A_gpu):
                # DIV: 487fa6a486303a1aed9749
                next_term = (1.0 / n) * mtimes_fallback(spin_system, A_gpu, next_term)
            else:
                next_term = (1.0 / n) * (next_term @ A_gpu)

            # Eliminate small elements
            next_term = clean_up(spin_system, next_term, spin_system['tols']['prop_chop'])

            # Add to the total and increment the counter
            P = P + to_cpu(next_term)
            n = n + 1

        # Inform the user
        report(spin_system, 'Taylor series converged on GPU in ' + num2str(n) + ' iterations.')

    else:
        # CPU Taylor series
        if issparse_any(A):
            P = sps.eye(A.shape[0], dtype=complex, format='csc')
        else:
            P = np.eye(A.shape[0], dtype=complex)

        # Follow the generator onto the device
        if is_gpu(A):
            P = to_gpu(P)
        next_term = P.copy()
        n = 1

        while (_get_nnz(next_term) > 0) and (terms_chopped or _any_nonzero(next_term)):
            # Compute the next term
            if issparse_any(A):
                # DIV: 487fa6a486303a1aed9749
                next_term = (1.0 / n) * mtimes_fallback(spin_system, A, next_term)
            else:
                next_term = (1.0 / n) * (next_term @ A)

            # Eliminate small elements
            next_term = clean_up(spin_system, next_term, spin_system['tols']['prop_chop'])

            # Add to the total and increment the counter
            P = P + next_term
            n = n + 1

        # Inform the user
        report(spin_system, 'Taylor series converged on CPU in ' + num2str(n) + ' iterations.')

    # Clean up the result
    P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

    # Report propagator statistics
    _report_prop_stats(spin_system, P)

    # Run the squaring stage
    if n_squarings > 0:
        # Run the appropriate squaring process, chosen by the GPU flag alone,
        # with no dimension test, unlike the Taylor stage above
        # KEEP: 0b7752235a0b0be0d66f3f
        if 'gpu' in spin_system['sys']['enable']:
            # Move to GPU
            P = to_gpu(P)

            # Run squaring on GPU
            for n in range(n_squarings):
                # Inform the user
                report(spin_system, 'GPU squaring step ' + num2str(n + 1) + '...')

                # Square the propagator
                # DIV: 487fa6a486303a1aed9749
                P = clean_up(spin_system, mtimes_fallback(spin_system, P, P), spin_system['tols']['prop_chop'])

            # Gather the propagator
            P = to_cpu(P)

        else:
            # CPU squaring
            for n in range(n_squarings):
                report(spin_system, 'CPU squaring step ' + num2str(n + 1) + '...')
                P = clean_up(
                    spin_system,
                    P @ P,
                    spin_system['tols']['prop_chop'],
                )

        # Report matrix dimension and density statistics
        _report_prop_stats(spin_system, P)

    # Convert deprecated np.matrix to ndarray (can arise from mixed
    # sparse+dense arithmetic during Taylor series or squaring)
    if isinstance(P, np.matrix):
        P = np.asarray(P)

    # Write the cache record if caching is beneficial
    # DIV: ad4bc9cafd7123fc5bca22
    elapsed = time.time() - t_start
    if 'prop_cache' in spin_system['sys'].get('enable', []) and elapsed > 0.01:
        # Do not fight other workers
        if not os.path.isfile(filename):
            # Try to save
            try:
                # Pickle format
                with open(filename, 'wb') as fh:
                    pickle.dump(P, fh, protocol=pickle.HIGHEST_PROTOCOL)
                report(spin_system, 'propagator cache record saved.')

            except Exception:
                # Do not make a fuss on fail
                report(spin_system, 'could not save cache record.')

    elif 'prop_cache' in spin_system['sys'].get('enable', []):
        # Tell the user that caching is pointless here
        report(spin_system, 'cache record not worth saving.')

    return P


def _get_nnz(A: np.ndarray | sps.spmatrix) -> int:
    """Returns number of non-zero elements in a matrix."""
    bk = get_backend()
    return bk.get_nnz(A)


def _any_nonzero(A: np.ndarray | sps.spmatrix) -> bool:
    """Returns True if a matrix has an element that is not numerically zero."""
    if issparse_any(A):
        return bool(A.count_nonzero() > 0)
    return _get_nnz(A) > 0


def _report_gen_stats(spin_system: dict, A: np.ndarray | sps.spmatrix) -> None:
    """Reports generator dimension and density statistics."""
    bk = get_backend()
    dim = A.shape[0]
    nnz = bk.get_nnz(A)
    numel = dim * dim
    density = 100.0 * nnz / numel if numel > 0 else 0.0
    is_sparse = 1 if bk.issparse_any(A) else 0
    report(
        spin_system,
        'generator dimension '
        + num2str(dim)
        + ', nnz '
        + num2str(nnz)
        + ', density '
        + num2str(density)
        + '%, sparsity '
        + num2str(is_sparse),
    )


def _report_prop_stats(spin_system: dict, P: np.ndarray | sps.spmatrix) -> None:
    """Reports propagator dimension and density statistics."""
    bk = get_backend()
    dim = P.shape[0]
    nnz = bk.get_nnz(P)
    numel = dim * dim
    density = 100.0 * nnz / numel if numel > 0 else 0.0
    is_sparse = 1 if bk.issparse_any(P) else 0
    report(
        spin_system,
        'propagator dimension '
        + num2str(dim)
        + ', nnz '
        + num2str(nnz)
        + ', density '
        + num2str(density)
        + '%, sparsity '
        + num2str(is_sparse),
    )


def _grumble(L: np.ndarray | sps.spmatrix, timestep: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Input validation for propagator."""
    bk = get_backend()

    # A polyadic generator is refused, evolution() being the function that takes one
    if hasattr(L, '__class__') and L.__class__.__name__ == 'Polyadic':
        raise ValueError('L is a polyadic - use evolution() instead.')

    # Check L is a square matrix (accept CPU or GPU arrays)
    if not (isinstance(L, np.ndarray) or sps.issparse(L) or bk.is_gpu(L)):
        raise ValueError('L argument must be a square matrix.')
    if L.shape[0] != L.shape[1]:
        raise ValueError('L argument must be a square matrix.')

    # Check timestep: an array is a scalar when it is numeric and holds one element
    if isinstance(timestep, np.ndarray):
        if timestep.size != 1 or timestep.dtype.kind not in 'iufc':
            raise ValueError('timestep must be a finite scalar.')
    elif not np.isscalar(timestep):
        raise ValueError('timestep must be a finite scalar.')
    if not np.all(np.isfinite(timestep)):
        raise ValueError('timestep must be a finite scalar.')


# To preserve one's mind intact through a modern college education is a
# test of courage and endurance, but the battle is worth it and the sta-
# kes are the highest possible to man: the survival of reason.
#
# Ayn Rand
