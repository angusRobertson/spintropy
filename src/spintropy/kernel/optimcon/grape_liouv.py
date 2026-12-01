"""
Gradient Ascent Pulse Engineering (GRAPE) objective function, gradient
and Hessian. Propagates the system through a user-supplied shaped pulse
from a given initial state and projects the result onto the given final
state. The fidelity is returned, along with its gradient and Hessian
with respect to amplitudes of all control operators at every time step
of the shaped pulse. Uses Liouville-space or wavefunction formalisms.

Syntax:

 traj_data, fidelity, grad, hess = grape_liouv(spin_system, drifts,
     controls, waveform, rho_init, rho_targ, fidelity_type,
     n_outputs=GrapeOutputs.FIDELITY)

Parameters:

   spin_system         - Spinach data object that has been through
                         the optimcon problem setup function.

   drifts              - drift generators (Liouvillians or wavefunc-
                         tion Hamiltonians): a list containing one
                         matrix (for time-independent drift) or
                         multiple matrices (one per time slice /
                         point, for time-dependent drift).

   controls            - control generators in the selected formalism
                         (list of matrices).

   waveform            - control coefficients for each control operator
                         (in vertical dimension) at each time step (in
                         horizontal dimension), rad/s

   rho_init            - initial state as a Liouville-space vector
                         or wavefunction, ignored in stroboscopic
                         steady state optimisations

   rho_targ            - target state as a Liouville-space vector
                         or wavefunction.

   fidelity_type       - 'real'   (real part of the overlap)
                         'imag'   (imaginary part of the overlap)
                         'square' (absolute square of the overlap)

Outputs:

   traj_data           - dict with 'forward' trajectory from the
                         initial condition or stroboscopic steady
                         state (a stack of state vectors)

   fidelity            - fidelity of the control sequence

   grad                - gradient of the fidelity with respect to
                         the control sequence, None below GRADIENT

   hess                - Hessian of the fidelity with respect to the
                         control sequence, not available for
                         piecewise-linear or stroboscopic steady-
                         state optimisations, or nonempty keyhole
                         schedules, None below HESSIAN

Note: this is a low level function that is not designed to be called
      directly. Use grape_xy and grape_phase instead.

Note: nonempty keyhole schedules with 'newton' or 'goodwin' are not
      implemented in the supported state-vector formalisms:
      'sphten-liouv', 'zeeman-liouv', and 'zeeman-wavef'. First-order
      'lbfgs' and 'rbfgs' keyhole methods and empty schedules remain
      available. The method restriction applies at setup and direct
      entry, regardless of the number of outputs requested. Any
      HESSIAN request with keyholes is also refused.

Note: zero fidelities and derivatives are valid for auxiliary costates.
      Initial-guess checks belong to the assembled optimisation objective
      in fmaxnewton, not to individual GRAPE contributions.

Note: trajectory cost terms are read from spin_system['control']: when
      fid_type is 'average', the fidelity is averaged over the pulse
      nodes 1..N instead of being taken at the last node; traj_pen
      operators are summed, their expectation value is averaged over
      the same nodes and subtracted from the fidelity. Both terms use
      costates that ride on the backward sweep, the trajectory never
      leaves the worker. Hessians are not available with these terms.

Translated from grape_liouv.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il
    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grape_liouv.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from copy import deepcopy

from spintropy import parfor
from spintropy.kernel.backend import to_cpu, is_gpu, issparse_any
from spintropy.kernel.optimcon.output_levels import GrapeOutputs

# Largest index that int32 storage holds, which sps.bmat uses whenever the indices fit
_INT32_MAX = np.iinfo(np.int32).max

# Largest generator dimension whose auxiliary propagations are batched
_BATCH_MAX_DIM = 128

# Bound on one batch of auxiliary propagations: stored values plus four times the vector elements
_BATCH_MAX_COST = 2_000_000

# Convergence tolerance of the Taylor series, the one step() uses
_TAYLOR_TOL = np.finfo(float).eps


class _BatchFallback(Exception):
    """The batched auxiliary propagation does not cover this case; the per-step code answers instead."""


def _grape_liouv_rect_grad_algorithm(
    n,
    nctrls,
    ss_parfor,
    L_forw,
    controls,
    zero_drift,
    zero_state,
    fwd_traj,
    bwd_traj,
    dt,
    waveform,
    bss_on,
    resp_ops,
    pen_on,
    pen_traj,
    frozen,
):
    """One time step of the rectangle integrator gradient."""

    # Lazy import to avoid circular dependencies
    from spintropy import step

    # Allocate local gradient columns
    grad_col = np.zeros(nctrls, dtype=complex)
    pen_col = None
    if pen_on:
        pen_col = np.zeros(nctrls)

    # Calculate gradient at this timestep
    for k in range(nctrls):
        # Check the freeze mask
        if not frozen[k, n]:
            # Pull the derivative direction through the Bloch-Siegert map
            if bss_on:
                deriv_op = controls[k] + 2 * waveform[k, n] * resp_ops[k]
            else:
                deriv_op = controls[k]

            # Create auxiliary system
            # KEEP: a68dcac7b46429a9878889
            aux_matrix = _aux_matrix(L_forw[n], deriv_op, zero_drift)

            # Build the auxiliary vector
            aux_vec = np.concatenate([zero_state, fwd_traj[:, n]])

            # Propagate the auxiliary vector
            aux_vec = to_cpu(step(ss_parfor, aux_matrix, aux_vec, dt[n]))

            # Compute the derivative
            half = len(aux_vec) // 2
            grad_col[k] = bwd_traj[:, n + 1].conj() @ aux_vec[:half]
            if pen_on:
                pen_col[k] = np.real(pen_traj[:, n + 1].conj() @ aux_vec[:half])

        else:
            # No step
            grad_col[k] = 0

    # Hand the gradient columns back to the client
    return grad_col, pen_col


def _aux_matrix(generator, direction, zero_drift):
    """The auxiliary matrix [[generator, direction], [zero_drift, generator]] as a csc_matrix.

    The result is the matrix that sps.bmat(..., format='csc') assembles from
    the same four blocks: a csc_matrix of the same dtype and shape, with int32
    indices and the same stored entries in the same order, so every product
    with it is the same to the last bit. sps.bmat costs some hundreds of
    microseconds a call whatever the size of its blocks; here the compressed
    columns of the two blocks are concatenated directly. Blocks that
    _aux_parts does not cover, blocks that are not square and alike in shape,
    a zero block that is not an empty complex128 csc_matrix, and a result
    whose indices need more than int32 go through sps.bmat itself.
    """

    # Compressed columns of the two blocks, where the direct assembly covers them
    gen_parts = _aux_parts(generator)
    dir_parts = _aux_parts(direction)

    # Anything the direct assembly does not cover goes through sps.bmat
    if (
        gen_parts is None
        or dir_parts is None
        or generator.shape[0] != generator.shape[1]
        or direction.shape != generator.shape
        or type(zero_drift) is not sps.csc_matrix
        or zero_drift.shape != generator.shape
        or zero_drift.dtype != np.complex128
        or zero_drift.nnz != 0
        or 2 * generator.shape[0] > _INT32_MAX
        or 2 * gen_parts[2].size + dir_parts[2].size > _INT32_MAX
    ):
        return sps.bmat([[generator, direction], [zero_drift, generator]], format='csc')

    # Column pointers and row indices, and where each block's values go
    dim = generator.shape[0]
    aux_ptr, aux_rows, gen_dests, dir_dests = _aux_layout(gen_parts, [dir_parts], dim)

    # Values of every stored entry, promoted to complex as the zero block promotes them in sps.bmat
    aux_data = np.empty(aux_rows.size, dtype=np.complex128)
    for gen_dest in gen_dests:
        aux_data[gen_dest] = gen_parts[2]
    aux_data[dir_dests[0]] = dir_parts[2]

    # Wrap the compressed columns, which are already in their final order and index type
    return sps.csc_matrix((aux_data, aux_rows, aux_ptr), shape=(2 * dim, 2 * dim))


def _aux_layout(gen_parts, dir_parts, dim):
    """Storage of an auxiliary matrix: the generator down the block diagonal, each direction above it.

    With one direction the matrix is [[G, D], [0, G]], as _aux_matrix stores
    it; with two it is [[G, D1, 0], [0, G, D2], [0, 0, G]], as _aux_matrix_hess
    stores it. Block column 0 holds the generator's columns; each column of a
    later block column holds the direction's column above the generator's, every
    block's rows shifted down to its block row. gen_parts and each element of
    dir_parts are _aux_parts triples of dim x dim blocks. Returns the int32
    column pointers and row indices of the whole matrix, the positions of the
    generator's values in each block column, and the positions of each
    direction's values.
    """

    # Pieces of the generator
    gen_ptr, gen_rows, gen_data = gen_parts
    gen_nnz = gen_data.size

    # Block column 0 holds the generator's columns alone
    ptr_pieces = [gen_ptr]
    gen_dests = [np.arange(gen_nnz)]
    dir_dests = []
    filled = gen_nnz

    # Each later block column holds a direction's column above the generator's
    for dir_ptr, _, dir_data in dir_parts:
        dir_nnz = dir_data.size
        ptr_pieces.append(filled + dir_ptr[1:] + gen_ptr[1:])
        dir_dests.append(filled + np.arange(dir_nnz) + np.repeat(gen_ptr[:-1], dir_ptr[1:] - dir_ptr[:-1]))
        gen_dests.append(filled + np.arange(gen_nnz) + np.repeat(dir_ptr[1:], gen_ptr[1:] - gen_ptr[:-1]))
        filled = filled + dir_nnz + gen_nnz
    aux_ptr = np.concatenate(ptr_pieces).astype(np.int32)

    # Row indices of every stored entry, each block shifted down to its block row
    aux_rows = np.empty(filled, dtype=np.int32)
    for block_col, gen_dest in enumerate(gen_dests):
        aux_rows[gen_dest] = gen_rows + block_col * dim
    for block_row, (dir_block, dir_dest) in enumerate(zip(dir_parts, dir_dests)):
        aux_rows[dir_dest] = dir_block[1] + block_row * dim

    return aux_ptr, aux_rows, gen_dests, dir_dests


def _aux_parts(block):
    """A block's compressed columns (indptr, row indices, values), as sps.bmat stores them, or None.

    A dense block (np.ndarray or np.matrix) stores its nonzeros column by
    column, rows ascending. A canonical (sorted and duplicate-free) csc_matrix
    or csr_matrix with int32 indices stores every entry it holds, explicit
    zeros included, in the same order. Any other block, sparse arrays among
    them, an empty block, or values other than float64 or complex128 give
    None, and the caller leaves the assembly to sps.bmat.
    """

    # Only double precision values are laid out here
    if not hasattr(block, 'dtype') or block.dtype not in (np.float64, np.complex128):
        return None

    # Dense blocks store their nonzeros, column by column
    if isinstance(block, np.ndarray):
        if block.ndim != 2 or 0 in block.shape:
            return None
        dense_block = np.asarray(block)
        cols, rows = np.nonzero(dense_block.T)
        indptr = np.searchsorted(cols, np.arange(dense_block.shape[1] + 1))
        return indptr, rows, dense_block[rows, cols]

    # Canonical compressed matrices store every entry they hold, column by column
    if (
        type(block) in (sps.csc_matrix, sps.csr_matrix)
        and 0 not in block.shape
        and block.indices.dtype == np.int32
        and block.indptr.dtype == np.int32
        and block.has_canonical_format
    ):
        block_csc = block.tocsc()
        return block_csc.indptr, block_csc.indices, block_csc.data

    # Anything else is left to sps.bmat
    return None


def _aux_matrix_hess(generator, first_direction, second_direction, zero_drift):
    """The Hessian's auxiliary matrix as a csc_matrix: the 3x3 block below, with each zero block empty.

    [[generator, first_direction, zero_drift],
     [zero_drift, generator, second_direction],
     [zero_drift, zero_drift, generator]]

    The result is the matrix that sps.bmat(..., format='csc') assembles from
    the same nine blocks, in the same storage, as _aux_matrix's result is for
    its four. What _aux_parts does not cover, blocks that are not square and
    alike in shape, a zero block that is not an empty complex128 csc_matrix,
    and a result whose indices need more than int32 go through sps.bmat itself.
    """

    # Compressed columns of the three blocks, where the direct assembly covers them
    gen_parts = _aux_parts(generator)
    first_parts = _aux_parts(first_direction)
    second_parts = _aux_parts(second_direction)

    # Anything the direct assembly does not cover goes through sps.bmat
    if (
        gen_parts is None
        or first_parts is None
        or second_parts is None
        or generator.shape[0] != generator.shape[1]
        or first_direction.shape != generator.shape
        or second_direction.shape != generator.shape
        or type(zero_drift) is not sps.csc_matrix
        or zero_drift.shape != generator.shape
        or zero_drift.dtype != np.complex128
        or zero_drift.nnz != 0
        or 3 * generator.shape[0] > _INT32_MAX
        or 3 * gen_parts[2].size + first_parts[2].size + second_parts[2].size > _INT32_MAX
    ):
        return sps.bmat(
            [
                [generator, first_direction, zero_drift],
                [zero_drift, generator, second_direction],
                [zero_drift, zero_drift, generator],
            ],
            format='csc',
        )

    # Column pointers and row indices, and where each block's values go
    dim = generator.shape[0]
    aux_ptr, aux_rows, gen_dests, dir_dests = _aux_layout(gen_parts, [first_parts, second_parts], dim)

    # Values of every stored entry, promoted to complex as the zero block promotes them in sps.bmat
    aux_data = np.empty(aux_rows.size, dtype=np.complex128)
    for gen_dest in gen_dests:
        aux_data[gen_dest] = gen_parts[2]
    aux_data[dir_dests[0]] = first_parts[2]
    aux_data[dir_dests[1]] = second_parts[2]

    # Wrap the compressed columns, which are already in their final order and index type
    return sps.csc_matrix((aux_data, aux_rows, aux_ptr), shape=(3 * dim, 3 * dim))


def _grape_liouv_trap_grad_algorithm(
    n,
    nsteps,
    nctrls,
    ss_parfor,
    drifts,
    ndrifts,
    controls,
    waveform,
    cc_comm_idx,
    cc_comm,
    zero_state,
    fwd_traj,
    bwd_traj,
    dt,
    pen_on,
    pen_traj,
):
    """One time step of the trapezium integrator gradient."""

    # Lazy import to avoid circular dependencies
    from spintropy import step, aux_mat

    # Allocate local gradient columns
    grad_col = np.zeros(nctrls, dtype=complex)
    pen_col = None
    if pen_on:
        pen_col = np.zeros(nctrls)

    # First step is special
    if n == 0:
        # Left pair of drifts
        L = [drifts[0 % ndrifts], drifts[1 % ndrifts]]

        # Loop over controls
        for k in range(nctrls):
            # Build the auxiliary matrix
            DL_first, _ = aux_mat(L, controls, cc_comm_idx, cc_comm, dt[0], waveform[:, 0], waveform[:, 1], k)

            # Build the auxiliary vector
            aux_vec = np.concatenate([zero_state, fwd_traj[:, 0]])

            # Propagate the auxiliary vector
            aux_vec = to_cpu(step(ss_parfor, DL_first, aux_vec, dt[0]))

            # Compute the derivative
            half = len(aux_vec) // 2
            grad_col[k] = bwd_traj[:, 1].conj() @ aux_vec[:half]
            if pen_on:
                pen_col[k] = np.real(pen_traj[:, 1].conj() @ aux_vec[:half])

    # Last step is special
    elif n == nsteps:
        # Right pair of drifts
        L = [drifts[(n - 1) % ndrifts], drifts[n % ndrifts]]

        # Loop over controls
        for k in range(nctrls):
            # Build the auxiliary matrix
            _, DR_last = aux_mat(L, controls, cc_comm_idx, cc_comm, dt[n - 1], waveform[:, n - 1], waveform[:, n], k)

            # Build the auxiliary vector
            aux_vec = np.concatenate([zero_state, fwd_traj[:, n - 1]])

            # Propagate the auxiliary vector
            aux_vec = to_cpu(step(ss_parfor, DR_last, aux_vec, dt[n - 1]))

            # Compute the derivative
            half = len(aux_vec) // 2
            grad_col[k] = bwd_traj[:, -1].conj() @ aux_vec[:half]
            if pen_on:
                pen_col[k] = np.real(pen_traj[:, -1].conj() @ aux_vec[:half])

    # Middle steps
    else:
        # Loop over controls
        for k in range(nctrls):
            # Left pair of drifts
            L = [drifts[n % ndrifts], drifts[(n + 1) % ndrifts]]

            # Auxiliary matrix
            Right_DL, _ = aux_mat(L, controls, cc_comm_idx, cc_comm, dt[n], waveform[:, n], waveform[:, n + 1], k)

            # Build the auxiliary vector
            aux_vec_a = np.concatenate([zero_state, fwd_traj[:, n]])

            # Propagate and extract derivative action
            aux_vec_a = to_cpu(step(ss_parfor, Right_DL, aux_vec_a, dt[n]))

            # Product rule: [dP2]*[P1]*rho part
            half = len(aux_vec_a) // 2
            grad_col[k] += bwd_traj[:, n + 1].conj() @ aux_vec_a[:half]
            if pen_on:
                pen_col[k] += np.real(pen_traj[:, n + 1].conj() @ aux_vec_a[:half])

            # Right pair of drifts
            L = [drifts[(n - 1) % ndrifts], drifts[n % ndrifts]]

            # Auxiliary vector and matrix
            _, Left_DR = aux_mat(L, controls, cc_comm_idx, cc_comm, dt[n - 1], waveform[:, n - 1], waveform[:, n], k)

            # Build the auxiliary vector
            aux_vec_b = np.concatenate([zero_state, fwd_traj[:, n - 1]])

            # Propagate and extract derivative action
            aux_vec_b = to_cpu(step(ss_parfor, Left_DR, aux_vec_b, dt[n - 1]))

            # Product rule: [P2]*[dP1]*rho part
            half = len(aux_vec_b) // 2
            grad_col[k] += bwd_traj[:, n].conj() @ aux_vec_b[:half]
            if pen_on:
                pen_col[k] += np.real(pen_traj[:, n].conj() @ aux_vec_b[:half])

    # Hand the gradient columns back to the client
    return grad_col, pen_col


def _goodwin_fwd_stack(vectors):
    """The vectors as the columns of one array, as np.column_stack lays them out, or None.

    None unless every vector is a 1-D ndarray of the first one's dtype and
    length, so that every leading block of columns of the stack has the dtype
    and the layout that np.column_stack gives those columns alone.
    """

    # Only vectors that stack into one dtype and one length
    first_vector = vectors[0]
    if not all(
        isinstance(vector, np.ndarray)
        and vector.ndim == 1
        and vector.dtype == first_vector.dtype
        and vector.shape == first_vector.shape
        for vector in vectors
    ):
        return None
    return np.column_stack(vectors)


def _batch_gate(spin_system, zero_drift, dim):
    """Raises _BatchFallback unless the batched auxiliary propagation covers the case: the host, dim, the zero block."""

    # A GPU run keeps the per-step path
    if 'gpu' in spin_system['sys']['enable']:
        raise _BatchFallback('a GPU run')

    # Larger generators keep the per-step path, which is faster for them
    if dim > _BATCH_MAX_DIM:
        raise _BatchFallback('a generator dimension above the batch gate')

    # The direct layout assumes the empty complex zero block the engine passes
    if (
        type(zero_drift) is not sps.csc_matrix
        or zero_drift.shape != (dim, dim)
        or zero_drift.dtype != np.complex128
        or zero_drift.nnz != 0
    ):
        raise _BatchFallback('a zero block outside the direct layout')


def _batch_block_parts(block, dim):
    """A block's _aux_parts triple where the direct layout covers it; _BatchFallback where sps.bmat would assemble."""

    # Only blocks that _aux_matrix would lay out itself
    parts = _aux_parts(block)
    if parts is None or block.shape != (dim, dim):
        raise _BatchFallback('a block outside the direct layout')
    return parts


def _batched_aux_steps(problems, block_parts, dim, traj):
    """Every auxiliary vector of a case propagated as step() propagates it alone, many vectors per Taylor series.

    problems lists (block_keys, traj_col, time_step) triples. block_keys names
    the generator and then each direction of an auxiliary matrix stored as
    _aux_layout stores it, and block_parts(key) gives a block's _aux_parts
    triple. The vector is zero but for column traj_col of traj, in its last
    block, and time_step is what step() would be handed. Consecutive problems
    go through in batches whose stored values, plus four times their vector
    elements, come to at most _BATCH_MAX_COST, so memory is bounded whatever
    the case's size; the vectors of a batch share one block-diagonal generator.

    Yields, batch after batch, the index of the batch's first problem and the
    list of its vectors, each propagated, scaled back and narrowed as step()
    does it. Raises _BatchFallback where step() would refuse, report or warn,
    or return without its Taylor series.
    """

    # Lazy import to avoid circular dependencies
    from spintropy.kernel.step import _narrow

    # No problems, no batches
    if not problems:
        return

    # Every vector has one block of the state dimension per block row of its matrix
    aux_dim = len(problems[0][0]) * dim
    first = 0
    while first < len(problems):
        # Blocks, patterns and layouts are kept for one batch only
        parts = {}
        patterns = {}
        layouts = {}
        layout_keys = []
        cost = 0
        last = first

        # Consecutive problems until the next one would take the batch past its bound
        while last < len(problems):
            block_keys = problems[last][0]
            for key in block_keys:
                if key not in parts:
                    parts[key] = block_parts(key)
                    patterns[key] = (parts[key][0].tobytes(), parts[key][1].tobytes())
            layout_key = tuple(patterns[key] for key in block_keys)
            if layout_key not in layouts:
                layouts[layout_key] = _aux_layout(parts[block_keys[0]], [parts[key] for key in block_keys[1:]], dim)
            problem_cost = layouts[layout_key][1].size + 4 * aux_dim
            if last > first and cost + problem_cost > _BATCH_MAX_COST:
                break
            cost = cost + problem_cost
            layout_keys.append(layout_key)
            last = last + 1

        # Where each vector's block starts in the batch's block-diagonal storage
        n_vecs = last - first
        batch_nnz = np.array([layouts[key][1].size for key in layout_keys], dtype=np.int64)
        block_starts = np.concatenate([[0], np.cumsum(batch_nnz)[:-1]])
        total_nnz = int(batch_nnz.sum())
        big_data = np.empty(total_nnz, dtype=np.complex128)
        big_rows = np.empty(total_nnz, dtype=np.int32)
        big_ptr = np.empty(n_vecs * aux_dim + 1, dtype=np.int32)
        big_ptr[-1] = total_nnz

        # The vectors of one layout share its index arrays, and their values go in block by block
        members_of: dict = {}
        for position, layout_key in enumerate(layout_keys):
            members_of.setdefault(layout_key, []).append(position)
        for layout_key, member_list in members_of.items():
            aux_ptr, aux_rows, gen_dests, dir_dests = layouts[layout_key]
            members = np.asarray(member_list)
            member_start = block_starts[members][:, np.newaxis]
            member_shift = (members * aux_dim)[:, np.newaxis]
            big_ptr[member_shift + np.arange(aux_dim)] = member_start + aux_ptr[:-1]
            big_rows[member_start + np.arange(aux_rows.size)] = member_shift + aux_rows
            for slot, dests in enumerate([gen_dests] + [[dir_dest] for dir_dest in dir_dests]):
                slot_keys = [problems[first + position][0][slot] for position in member_list]
                if len(set(slot_keys)) == 1:
                    slot_values = parts[slot_keys[0]][2]
                else:
                    slot_values = np.stack([parts[key][2] for key in slot_keys])
                for dest in dests:
                    big_data[member_start + dest] = slot_values
        big_dim = n_vecs * aux_dim
        generator = sps.csc_matrix((big_data, big_rows, big_ptr), shape=(big_dim, big_dim))

        # The vectors, zero but for their trajectory column in the last block
        time_steps = [problems[first + position][2] for position in range(n_vecs)]
        traj_cols = [problems[first + position][1] for position in range(n_vecs)]
        vecs = np.zeros((n_vecs, aux_dim), dtype=complex)
        vecs[:, aux_dim - dim :] = traj[:, traj_cols].T

        # What step() refuses or returns early, the per-step code answers
        if not (np.all(np.isfinite(big_data)) and np.all(np.isfinite(vecs))):
            raise _BatchFallback('a generator or a state that is not finite')
        if any(time_step == 0 or not np.isfinite(time_step) for time_step in time_steps):
            raise _BatchFallback('a time step that is zero or not finite')
        scalings = np.abs(vecs).max(axis=1).tolist()
        if 0 in scalings:
            raise _BatchFallback('an all-zero state, which step() reports')

        # Each generator's 1-norm, every column summed from zero in storage order as cheap_norm sums it
        entry_cols = np.repeat(np.arange(big_dim), np.diff(big_ptr))
        col_sums = np.bincount(entry_cols, weights=np.abs(big_data), minlength=big_dim)
        norms = col_sums.reshape(n_vecs, aux_dim).max(axis=1).tolist()

        # Substep counts, step()'s expression per vector
        substeps = [int(np.ceil(norms[p] * abs(time_steps[p]) / 2)) for p in range(n_vecs)]
        if max(substeps) > 100:
            raise _BatchFallback('more than 100 substeps, which step() reports')

        # Each vector scaled by its own largest element, as step() scales it
        state = np.empty_like(vecs)
        for p in range(n_vecs):
            state[p] = vecs[p] / scalings[p]

        # Vectors that share a time step and a substep count share every Taylor coefficient
        coef_lists: dict = {}
        for p in range(n_vecs):
            coef_lists.setdefault((time_steps[p], substeps[p]), []).append(p)
        coef_members = {coef_key: np.asarray(member_list) for coef_key, member_list in coef_lists.items()}
        single_coef_key = next(iter(coef_members)) if len(coef_members) == 1 else None

        # step()'s Taylor series, each vector with its own substeps, coefficients and convergence
        # KEEP: 2689a02368d77f32e3ad32
        substep_counts = np.asarray(substeps)
        for substep in range(max(substeps)):
            next_term = state.copy()
            active = (substep_counts > substep) & (np.abs(next_term) > _TAYLOR_TOL).any(axis=1)
            k = 1
            while active.any():
                product = (generator @ next_term.ravel()).reshape(n_vecs, aux_dim)
                if single_coef_key is not None and active.all():
                    # Every vector is live and shares the coefficient
                    time_step, nsteps = single_coef_key
                    next_term = -(1j / k) * (time_step / nsteps) * product
                    state += next_term
                else:
                    # Only the live vectors of each coefficient group take the term
                    for (time_step, nsteps), coef_group in coef_members.items():
                        live = coef_group[active[coef_group]]
                        if live.size:
                            next_term[live] = -(1j / k) * (time_step / nsteps) * product[live]
                    state[active] = state[active] + next_term[active]
                k = k + 1
                active = active & (np.abs(next_term) > _TAYLOR_TOL).any(axis=1)

            # Where step() would warn of a badly scaled problem, the per-step code answers
            if k > 32:
                raise _BatchFallback('more than 32 Taylor terms, where step() warns')

        # Each vector scaled back and narrowed, as step() returns it
        yield first, [_narrow(scalings[p] * state[p]) for p in range(n_vecs)]
        first = last


def _grape_liouv_rect_grad_batched(
    nsteps,
    nctrls,
    ss_parfor,
    L_forw,
    controls,
    zero_drift,
    zero_state,
    fwd_traj,
    bwd_traj,
    dt,
    waveform,
    bss_on,
    resp_ops,
    pen_on,
    pen_traj,
    frozen,
):
    """The rectangle gradient's columns, as the parfor over _grape_liouv_rect_grad_algorithm returns them.

    One auxiliary vector per unfrozen (time step, control) pair, propagated by
    _batched_aux_steps instead of one step() call each; the overlaps are taken
    as the body takes them. Raises _BatchFallback where the batch does not cover
    the case.
    """

    # The batch covers the host, small generators and the empty zero block
    dim = zero_state.size
    _batch_gate(ss_parfor, zero_drift, dim)

    # One auxiliary problem per unfrozen pair, time step outer and control inner, as the body orders them
    pairs = [(n, k) for n in range(nsteps) for k in range(nctrls) if not frozen[k, n]]
    problems = [((('generator', n, None), ('direction', n if bss_on else None, k)), n, dt[n]) for n, k in pairs]

    def block_parts(key):
        # The generator, or the direction pulled through the Bloch-Siegert map where it is on
        kind, n, k = key
        if kind == 'generator':
            return _batch_block_parts(L_forw[n], dim)
        if bss_on:
            return _batch_block_parts(controls[k] + 2 * waveform[k, n] * resp_ops[k], dim)
        return _batch_block_parts(controls[k], dim)

    # Gradient columns, zero where frozen, as the body allocates them
    grad_cols = [np.zeros(nctrls, dtype=complex) for _ in range(nsteps)]
    pen_cols = [np.zeros(nctrls) if pen_on else None for _ in range(nsteps)]

    # The derivatives, the overlaps the body takes, batch by batch
    for first, aux_vecs in _batched_aux_steps(problems, block_parts, dim, fwd_traj):
        for offset, aux_vec in enumerate(aux_vecs):
            n, k = pairs[first + offset]
            half = len(aux_vec) // 2
            grad_cols[n][k] = bwd_traj[:, n + 1].conj() @ aux_vec[:half]
            if pen_on:
                pen_cols[n][k] = np.real(pen_traj[:, n + 1].conj() @ aux_vec[:half])

    # The pairs the parfor would hand back
    return list(zip(grad_cols, pen_cols))


def _grape_liouv_hess_derivatives_batched(
    fwd_dP,
    bwd_dP,
    fwd_d2P,
    spin_system,
    L_forw,
    L_back,
    controls,
    zero_drift,
    zero_state,
    fwd_traj,
    bwd_traj,
    dt,
    nsteps,
    nctrls,
):
    """The Hessian's derivative trajectories, stored as _grape_liouv_hess_derivatives_per_step stores them.

    One forward 3x3 auxiliary vector per (time step, control, control) and one
    backward 2x2 vector per (time step, control), each set propagated by
    _batched_aux_steps instead of one step() call each. Raises _BatchFallback
    where the batch does not cover the case.
    """

    # The batch covers the host, small generators and the empty zero block
    dim = zero_state.size
    _batch_gate(spin_system, zero_drift, dim)

    def block_parts(key):
        # A generator, a control, or a control's conjugate transpose
        kind, index = key
        if kind == 'forward':
            return _batch_block_parts(L_forw[index], dim)
        if kind == 'backward':
            return _batch_block_parts(L_back[index], dim)
        if kind == 'control':
            return _batch_block_parts(controls[index], dim)
        return _batch_block_parts(controls[index].conj().T, dim)

    # Forward problems, the 3x3 block with controls[k] in the first block row and controls[j] in the second
    triples = [(n, k, j) for n in range(nsteps) for k in range(nctrls) for j in range(nctrls)]
    fwd_problems = [((('forward', n), ('control', k), ('control', j)), n, dt[n]) for n, k, j in triples]
    for first, aux_vecs in _batched_aux_steps(fwd_problems, block_parts, dim, fwd_traj):
        for offset, aux_vec in enumerate(aux_vecs):
            n, k, j = triples[first + offset]

            # Store the action by dP on rho, then by d2P on rho
            third = len(aux_vec) // 3
            if k == j:
                fwd_dP[k][n] = aux_vec[third : 2 * third]
            fwd_d2P[k][j][n] = 2 * aux_vec[:third]

    # Backward problems, the 2x2 block with the conjugate transpose of controls[k]
    pairs = [(n, k) for n in range(nsteps) for k in range(nctrls)]
    bwd_problems = [((('backward', n), ('adjoint', k)), n, -dt[nsteps - 1 - n]) for n, k in pairs]
    for first, aux_vecs in _batched_aux_steps(bwd_problems, block_parts, dim, bwd_traj):
        for offset, aux_vec in enumerate(aux_vecs):
            n, k = pairs[first + offset]

            # Store the action by dP on rho
            half = len(aux_vec) // 2
            bwd_dP[k][n] = aux_vec[:half]


def _grape_liouv_hess_derivatives_per_step(
    fwd_dP,
    bwd_dP,
    fwd_d2P,
    spin_system,
    L_forw,
    L_back,
    controls,
    zero_drift,
    zero_state,
    fwd_traj,
    bwd_traj,
    dt,
    nsteps,
    nctrls,
):
    """The Hessian's derivative trajectories, one step() call each."""

    # Lazy import to avoid circular dependencies
    from spintropy import step

    # Compute derivative trajectories
    for n in range(nsteps):
        # Loop over control pairs
        for k in range(nctrls):
            for j in range(nctrls):
                # Diagonal elements
                if k == j:
                    # Create forward auxiliary matrix (3x3 block)
                    # KEEP: 2290eed11736e54e804c5b
                    aux_matrix = _aux_matrix_hess(L_forw[n], controls[k], controls[j], zero_drift)

                    # Create forward auxiliary vector
                    aux_vec = np.concatenate([zero_state, zero_state, fwd_traj[:, n]])

                    # Propagate the auxiliary vector
                    aux_vec = to_cpu(step(spin_system, aux_matrix, aux_vec, dt[n]))

                    # Store action by dP on rho
                    third = len(aux_vec) // 3
                    fwd_dP[k][n] = aux_vec[third : 2 * third]

                    # Store action by d2P on rho
                    fwd_d2P[k][j][n] = 2 * aux_vec[:third]

                    # Create backward auxiliary matrix (2x2 block)
                    aux_matrix_bwd = _aux_matrix(L_back[n], controls[k].conj().T, zero_drift)

                    # Create backward auxiliary vector
                    aux_vec_bwd = np.concatenate([zero_state, bwd_traj[:, n]])

                    # Propagate the auxiliary vector
                    aux_vec_bwd = to_cpu(
                        step(
                            spin_system,
                            aux_matrix_bwd,
                            aux_vec_bwd,
                            -dt[nsteps - 1 - n],
                        )
                    )

                    # Store the action by dP on rho
                    half = len(aux_vec_bwd) // 2
                    bwd_dP[k][n] = aux_vec_bwd[:half]

                # Off-diagonal elements
                else:
                    # Create the forward auxiliary matrix (3x3 block)
                    aux_matrix = _aux_matrix_hess(L_forw[n], controls[k], controls[j], zero_drift)

                    # Create forward auxiliary vector
                    aux_vec = np.concatenate([zero_state, zero_state, fwd_traj[:, n]])

                    # Propagate the auxiliary vector
                    aux_vec = to_cpu(step(spin_system, aux_matrix, aux_vec, dt[n]))

                    # Store action by d2P on rho
                    third = len(aux_vec) // 3
                    fwd_d2P[k][j][n] = 2 * aux_vec[:third]


def grape_liouv(
    spin_system: dict,
    drifts: list,
    controls: list,
    waveform: np.ndarray,
    rho_init: np.ndarray | sps.spmatrix,
    rho_targ: np.ndarray | sps.spmatrix,
    fidelity_type: str,
    n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY,
) -> tuple[dict, float, np.ndarray | None, np.ndarray | None]:
    """Liouville space GRAPE objective function, gradient, and Hessian.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    drifts : list
        Drift generators, Liouvillians or wavefunction Hamiltonians (list of matrices).
    controls : list
        Control generators in the selected formalism (list of matrices).
    waveform : np.ndarray
        Control coefficients, shape (nctrls, nsteps) or (nctrls, nsteps+1).
    rho_init : np.ndarray
        Initial state vector, ignored in stroboscopic steady state optimisations.
    rho_targ : np.ndarray
        Target state vector.
    fidelity_type : str
        'real', 'imag', or 'square'.
    n_outputs : GrapeOutputs
        FIDELITY for traj_data+fidelity, GRADIENT for +gradient,
        HESSIAN for +Hessian.

    Returns
    -------
    traj_data : dict
        Trajectory data with 'forward' key.
    fidelity : float
        Fidelity of the control sequence.
    grad : np.ndarray or None
        Gradient; None below GrapeOutputs.GRADIENT.
    hess : np.ndarray or None
        Hessian; None below GrapeOutputs.HESSIAN.
    """
    # Convert sparse to dense (GRAPE operates on dense vectors)
    if issparse_any(rho_init):
        rho_init = np.asarray(rho_init.toarray()).ravel()
    if issparse_any(rho_targ):
        rho_targ = np.asarray(rho_targ.toarray()).ravel()

    # Check consistency
    _grumble(spin_system, drifts, controls, waveform, rho_init, rho_targ, fidelity_type, n_outputs)

    # Lazy imports to avoid circular dependencies
    from spintropy import step, propagator, clean_up, steady

    # Pull the trajectory cost term settings
    fid_avg = spin_system['control']['fid_type'] == 'average'
    pen_on = len(spin_system['control']['traj_pen']) > 0

    # Sum the trajectory penalty operators
    if pen_on:
        pen_op = spin_system['control']['traj_pen'][0]
        for k in range(1, len(spin_system['control']['traj_pen'])):
            pen_op = pen_op + spin_system['control']['traj_pen'][k]

        # Densify a state vector penalty, keep a sparse matrix penalty sparse
        # DIV: a487bf70aaaeeee6c63bd1
        if spin_system['bas']['formalism'] != 'zeeman-wavef' and issparse_any(pen_op):
            pen_op = pen_op.toarray()
        if not issparse_any(pen_op):
            pen_op = np.asarray(pen_op)

    # Extract the timing grid
    dt = np.asarray(spin_system['control']['pulse_dt'])

    # Make freeze mask explicit
    # DIV: c6406d311785cdbf92bee4
    freeze = spin_system['control'].get('freeze')
    if freeze is None or np.size(freeze) == 0:
        frozen = np.zeros(waveform.shape, dtype=bool)
    else:
        frozen = np.asarray(freeze, dtype=bool)

    # Run array preallocations
    integrator = spin_system['control']['integrator']

    if integrator == 'rectangle':
        # Number of time intervals and control operators
        nsteps = waveform.shape[1]
        nctrls = waveform.shape[0]

        # Steady state needs propagators
        if spin_system['control']['steady']:
            P: list = [None] * nsteps
        else:
            P = []

    elif integrator == 'trapezium':
        # Number of time intervals and control operators
        nsteps = waveform.shape[1] - 1
        nctrls = waveform.shape[0]

        # No precomputed propagators for trapezium
        P = []

    else:
        # Complain and bomb out
        raise ValueError("unknown integrator: must be 'rectangle' or 'trapezium'.")

    # Preallocate forward and backward trajectories as 2D arrays
    dim = rho_init.shape[0]
    fwd_traj = np.zeros((dim, nsteps + 1), dtype=complex)
    bwd_traj = np.zeros((dim, nsteps + 1), dtype=complex)

    # Preallocate arrays used in Hessian calculation
    if integrator == 'rectangle' and n_outputs > 3:
        fwd_dP: list[list] = [[None] * nsteps for _ in range(nctrls)]
        bwd_dP = [[None] * nsteps for _ in range(nctrls)]
        fwd_d2P = [[[None] * nsteps for _ in range(nctrls)] for _ in range(nctrls)]
        if spin_system['control']['method'] == 'goodwin':
            P_cum = [None] * nsteps
        else:
            P_cum = []
    else:
        fwd_dP = []
        bwd_dP = []
        fwd_d2P = []
        P_cum = []

    # Hush up the output
    spin_system = deepcopy(spin_system)
    spin_system['sys']['output'] = 'hush'

    # Pull the target back through dead time using the last drift generator
    if spin_system['control']['dead_time'] != 0:
        rho_targ = step(spin_system, drifts[-1].conj().T, rho_targ, -spin_system['control']['dead_time'])

    # Push the source through the prefix using the first drift generator
    if spin_system['control'].get('prefix') is not None:
        prefix = spin_system['control']['prefix']
        rho_init = prefix(spin_system, drifts[0], rho_init)

    # Push the target through the reverse-time suffix using the last drift
    if spin_system['control'].get('suffix') is not None:
        suffix = spin_system['control']['suffix']
        rho_targ = suffix(spin_system, drifts[-1], rho_targ)

    # Bring the two states back to the host
    rho_init = to_cpu(rho_init)
    rho_targ = to_cpu(rho_targ)

    # Initialise forward and backward trajectories
    fwd_traj[:, 0] = np.asarray(rho_init).ravel()
    bwd_traj[:, 0] = np.asarray(rho_targ).ravel()

    # Parallelisation prep
    if n_outputs > 2:
        # Strip the spin system object for communication efficiency
        ss_parfor = {
            'sys': spin_system['sys'],
            'tols': spin_system['tols'],
            'bas': {'formalism': spin_system['bas']['formalism']},
        }

        # Define a vector and a matrix of zeroes for auxiliary systems
        zero_state = np.zeros_like(rho_init, dtype=complex).ravel()
        zero_drift = sps.csc_matrix(drifts[0].shape, dtype=complex)

    # Count the drifts
    ndrifts = len(drifts)

    # Pull Bloch-Siegert response operators
    # DIV: 6c3e4c6c04bd0cf0a6b02d
    bss_on = bool(spin_system['control'].get('bsiegert', False))
    if bss_on:
        resp_ops = spin_system['control']['resp_ops']
    else:
        resp_ops = None

    # Run forward and backward propagation
    if integrator == 'rectangle':
        # Precompute evolution generators
        L_forw = [None] * nsteps
        L_back = [None] * nsteps

        for n in range(nsteps):
            # Cycle through the drifts array
            L_forw[n] = drifts[n % ndrifts].copy()
            L_back[n] = drifts[(nsteps - 1 - n) % ndrifts].conj().T.copy()

            # Add real controls to drifts, conjugating dissipative controls
            for k in range(nctrls):
                # Forward evolution generator
                L_forw[n] = L_forw[n] + waveform[k, n] * controls[k]

                # Backward evolution generator
                L_back[n] = L_back[n] + waveform[k, nsteps - 1 - n] * controls[k].conj().T

            # Add Bloch-Siegert terms to the generators
            # DIV: 9a83860804e35faeaf60e3
            if bss_on:
                for k in range(nctrls):
                    L_forw[n] = L_forw[n] + waveform[k, n] ** 2 * resp_ops[k]
                    L_back[n] = L_back[n] + waveform[k, nsteps - 1 - n] ** 2 * resp_ops[k].conj().T

        # Set the stage for StStSt
        if spin_system['control']['steady']:
            # Compute all propagators
            P_tot = sps.eye(dim, format='csc')
            for n in range(nsteps):
                # Get the step propagator
                P[n] = propagator(spin_system, L_forw[n], dt[n])

                # Merge into the total (physical: no keyholes)
                P_tot = clean_up(spin_system, P[n] @ P_tot, spin_system['tols']['prop_chop'])

            # Overwrite the initial state
            rho_init = steady(spin_system, P_tot)

            # Start trajectory
            fwd_traj[:, 0] = rho_init

            # Make sure the target state is a valid observable
            rho_targ = np.asarray(rho_targ).ravel()
            if rho_targ[0] != 0:
                raise ValueError('target state must have a zero trace.')

            # Tiptoe around the unit state singularity
            rho_targ_dressed = np.zeros(rho_targ.shape, dtype=complex)
            if issparse_any(P_tot):
                Q = (sps.eye(dim, format='csc') - P_tot).conj().T.tocsc()[1:, 1:]
                rho_targ_dressed[1:] = spla.spsolve(Q, rho_targ[1:].astype(complex))
            else:
                Q = (np.eye(dim) - P_tot).conj().T[1:, 1:]
                try:
                    rho_targ_dressed[1:] = np.linalg.solve(Q, rho_targ[1:])
                except np.linalg.LinAlgError:
                    # An exactly singular dressing matrix has no finite solution
                    raise ValueError('destination state dressing failed.') from None

            # Check if destination state dressing succeeded
            if np.any(~np.isfinite(rho_targ_dressed)):
                raise ValueError('destination state dressing failed.')

            # Overwrite backward traj start
            bwd_traj[:, 0] = rho_targ_dressed

    elif integrator == 'trapezium':
        # Preallocate evolution generators
        L_forw = [None] * nsteps
        L_back = [None] * nsteps

        # Precompute evolution generators
        for n in range(nsteps):
            # Cycle through the drifts array
            forw_left = drifts[n % ndrifts].copy()
            forw_right = drifts[(n + 1) % ndrifts].copy()
            back_left = drifts[(nsteps - 1 - n) % ndrifts].conj().T.copy()
            back_right = drifts[(nsteps - n) % ndrifts].conj().T.copy()

            # Add current controls to the node generators
            for k in range(nctrls):
                forw_left = forw_left + waveform[k, n] * controls[k]
                forw_right = forw_right + waveform[k, n + 1] * controls[k]
                back_left = back_left + waveform[k, nsteps - 1 - n] * controls[k].conj().T
                back_right = back_right + waveform[k, nsteps - n] * controls[k].conj().T

            # Assemble the product quadrature generator triplets
            L_forw[n] = [forw_left, (forw_left + forw_right) / 2, forw_right]
            L_back[n] = [back_right, (back_right + back_left) / 2, back_left]

    else:
        # Complain and bomb out
        raise ValueError("unknown integrator: must be 'rectangle' or 'trapezium'.")

    # Run the forward trajectory
    for n in range(nsteps):
        # Get the forward keyhole operator
        keyhole_forw = spin_system['control']['keyholes'][n]

        # Goodwin's optimiser needs cumulative propagators
        if spin_system['control']['method'] == 'goodwin' and n_outputs > 3:
            P_cum[n] = propagator(ss_parfor, L_forw[n], dt[n])
            if n > 0:
                P_cum[n] = P_cum[n] @ P_cum[n - 1]
                P_cum[n] = clean_up(
                    spin_system,
                    P_cum[n],
                    spin_system['tols']['prop_chop'],
                )

        # Take a time step forwards
        # GAP: 276363c5a49eec99035dbb
        if len(P) > 0 and P[n] is not None:
            fwd_traj[:, n + 1] = to_cpu(P[n] @ fwd_traj[:, n])
        else:
            fwd_traj[:, n + 1] = to_cpu(step(spin_system, L_forw[n], fwd_traj[:, n], +dt[n]))

        # Apply keyhole to forward trajectory
        if keyhole_forw is not None:
            fwd_traj[:, n + 1] = keyhole_forw(fwd_traj[:, n + 1])

    # Overlaps with the target at the nodes
    overlaps = rho_targ.conj().ravel() @ fwd_traj[:, 1:]
    overlap = overlaps[-1]

    # Trajectory penalty value and costate sources at the nodes
    if pen_on:
        if spin_system['bas']['formalism'] == 'zeeman-wavef':
            pen_src = pen_op @ fwd_traj[:, 1:]
            src_idx = np.arange(nsteps)
            pen_val = float(np.mean(np.real(np.sum(np.conj(pen_src) * fwd_traj[:, 1:], axis=0))))
            pen_src = 2 * pen_src / nsteps
        else:
            pen_val = float(np.mean(np.real(pen_op.conj().ravel() @ fwd_traj[:, 1:])))
            pen_src = pen_op.reshape(-1, 1) / nsteps
            src_idx = np.zeros(nsteps, dtype=int)

    # Run the backward trajectories
    if n_outputs > 2:
        # Fidelity costate source weights at the nodes
        if fid_avg and fidelity_type == 'square':
            weights = overlaps / nsteps
        elif fid_avg:
            weights = np.ones(nsteps) / nsteps
        else:
            weights = np.concatenate([np.zeros(nsteps - 1), [1.0]])

        # Scale the fidelity costate start by the last node weight
        bwd_traj[:, 0] = weights[nsteps - 1] * bwd_traj[:, 0]

        # Start the penalty costate at the last node
        pen_traj = None
        if pen_on:
            pen_traj = np.zeros(fwd_traj.shape, dtype=complex)
            pen_traj[:, 0] = pen_src[:, src_idx[nsteps - 1]]

        # Loop over time steps
        for n in range(nsteps):
            # Get the backward keyhole operator
            keyhole_back = spin_system['control']['keyholes'][nsteps - 1 - n]

            # Apply keyhole to the costates
            if keyhole_back is not None:
                bwd_traj[:, n] = keyhole_back(bwd_traj[:, n])
                if pen_on:
                    pen_traj[:, n] = keyhole_back(pen_traj[:, n])

            # Take a time step backwards
            if len(P) > 0 and P[n] is not None:
                bwd_traj[:, n + 1] = to_cpu(P[nsteps - 1 - n].conj().T @ bwd_traj[:, n])
            else:
                bwd_traj[:, n + 1] = to_cpu(step(spin_system, L_back[n], bwd_traj[:, n], -dt[nsteps - 1 - n]))
            if pen_on:
                pen_traj[:, n + 1] = to_cpu(step(spin_system, L_back[n], pen_traj[:, n], -dt[nsteps - 1 - n]))

            # Add the sources at the previous node
            if n < nsteps - 1:
                bwd_traj[:, n + 1] = bwd_traj[:, n + 1] + weights[nsteps - 2 - n] * np.asarray(rho_targ).ravel()
                if pen_on:
                    pen_traj[:, n + 1] = pen_traj[:, n + 1] + pen_src[:, src_idx[nsteps - 2 - n]]

        # Flip the costates to match forward indexing
        bwd_traj = bwd_traj[:, ::-1]
        if pen_on:
            pen_traj = pen_traj[:, ::-1]

    # Compute gradient
    grad = None
    pen_grad = None
    if n_outputs > 2:
        # Preallocate results
        grad = np.zeros(waveform.shape, dtype=complex)
        if pen_on:
            pen_grad = np.zeros(waveform.shape)

        # Integrator-specific paths
        if integrator == 'rectangle':
            # The loop body's operands
            # DIV: c78f1072ea9531322929c1
            rect_broadcast = (
                nctrls,
                ss_parfor,
                L_forw,
                controls,
                zero_drift,
                zero_state,
                fwd_traj,
                bwd_traj,
                dt,
                waveform,
                bss_on,
                resp_ops,
                pen_on,
                pen_traj,
                frozen,
            )

            # Loop over control sequence, all of the case's auxiliary vectors at once where the batch covers it
            # DIV: a50d78be3200cee163b589
            try:
                grad_cols = _grape_liouv_rect_grad_batched(nsteps, *rect_broadcast)
            except _BatchFallback:
                grad_cols = parfor(_grape_liouv_rect_grad_algorithm, range(nsteps), rect_broadcast)

            # Add to the gradient arrays
            for n in range(nsteps):
                grad[:, n] = grad_cols[n][0]
                if pen_on:
                    pen_grad[:, n] = grad_cols[n][1]

        elif integrator == 'trapezium':
            # Pull the control commutators
            cc_comm_idx = spin_system['control']['cc_comm_idx']
            cc_comm = spin_system['control']['cc_comm']

            # Loop over control sequence
            grad_cols = parfor(
                _grape_liouv_trap_grad_algorithm,
                range(nsteps + 1),
                (
                    nsteps,
                    nctrls,
                    ss_parfor,
                    drifts,
                    ndrifts,
                    controls,
                    waveform,
                    cc_comm_idx,
                    cc_comm,
                    zero_state,
                    fwd_traj,
                    bwd_traj,
                    dt,
                    pen_on,
                    pen_traj,
                ),
            )

            # Add to the gradient arrays
            for n in range(nsteps + 1):
                grad[:, n] = grad_cols[n][0]
                if pen_on:
                    pen_grad[:, n] = grad_cols[n][1]

    # Compute Hessian
    hess = None
    if integrator == 'rectangle' and n_outputs > 3:
        # Flip the backward trajectory for ease of parallelisation
        bwd_traj = bwd_traj[:, ::-1]

        # The derivative trajectories' operands
        hess_operands = (
            fwd_dP,
            bwd_dP,
            fwd_d2P,
            spin_system,
            L_forw,
            L_back,
            controls,
            zero_drift,
            zero_state,
            fwd_traj,
            bwd_traj,
            dt,
            nsteps,
            nctrls,
        )

        # Compute derivative trajectories, all of the case's at once where the batch covers it
        # DIV: 6770a3208739b2f74c4bbd
        try:
            _grape_liouv_hess_derivatives_batched(*hess_operands)
        except _BatchFallback:
            _grape_liouv_hess_derivatives_per_step(*hess_operands)

        # Preallocate Hessian matrix
        hess = np.zeros((nctrls, nsteps, nctrls, nsteps), dtype=complex)

        # Off-diagonal Hessian elements
        method = spin_system['control']['method']

        if method == 'goodwin':
            # Flip the backward derivative trajectory
            for k in range(nctrls):
                bwd_dP[k] = bwd_dP[k][::-1]

            # Loop over timesteps: propagate derivatives
            for n in range(nsteps):
                for k in range(nctrls):
                    # Propagate forward derivatives to the first time step
                    fwd_dP[k][n] = P_cum[n].conj().T @ fwd_dP[k][n]

                    # From second step
                    if n > 0:
                        # Propagate backward derivatives to the first time step
                        bwd_dP[k][n] = bwd_dP[k][n].conj() @ P_cum[n - 1]

            # Flip the backward trajectory
            bwd_traj = bwd_traj[:, ::-1]

            # Stack each control's forward derivatives once, in the layout np.column_stack gives them
            # DIV: a0d81ead82ce081d359b3a
            fwd_dP_stack = [_goodwin_fwd_stack(fwd_dP[j]) for j in range(len(controls))]

            # Loop over timesteps
            for n in range(nsteps):
                # Outer control loop
                for k in range(len(controls)):
                    # From second step
                    if n > 0:
                        # Inner control loop
                        for j in range(len(controls)):
                            # Construct array of forward derivatives, a contiguous copy of the stack's first n columns
                            # KEEP: 527bc784d6dc733ca11cf8
                            if fwd_dP_stack[j] is not None:
                                array_fwd_dP: np.ndarray = np.ascontiguousarray(fwd_dP_stack[j][:, :n])
                            else:
                                array_fwd_dP = np.column_stack([fwd_dP[j][m] for m in range(n)])

                            # Multiply backward derivatives by all forward derivatives
                            hess[j, :n, k, n] = bwd_dP[k][n] @ array_fwd_dP

                    # Inner control loop
                    for j in range(len(controls)):
                        # Calculate non-mixed derivatives
                        hess[j, n, k, n] = bwd_traj[:, n + 1].conj() @ fwd_d2P[k][j][n]

        elif method == 'newton':
            # Flip the backward trajectory and backward derivatives
            bwd_traj = bwd_traj[:, ::-1]
            for k in range(nctrls):
                bwd_dP[k] = bwd_dP[k][::-1]

            # Loop over timesteps
            for n in range(nsteps):
                # Outer control loop
                for k in range(nctrls):
                    # Pull backward propagated left derivative
                    bwd_dPk = bwd_dP[k][n].copy()

                    # From second step
                    if n > 0:
                        # Inner control loop
                        for j in range(nctrls):
                            # Calculate mixed derivatives
                            hess[j, n - 1, k, n] = bwd_dPk.conj() @ fwd_dP[j][n - 1]

                        # Loop over remaining time slices
                        for m in range(n - 2, -1, -1):
                            # Loop through the drifts array
                            L_bk = drifts[(m + 1) % ndrifts].conj().T.copy()

                            # Add current controls
                            for j_ctrl in range(len(controls)):
                                L_bk = L_bk + waveform[j_ctrl, m + 1] * controls[j_ctrl].conj().T

                            # Propagate left derivative backwards
                            bwd_dPk = to_cpu(step(spin_system, L_bk, bwd_dPk, -dt[m + 1]))

                            # Inner control loop
                            for j in range(len(controls)):
                                # Calculate mixed derivatives
                                hess[j, m, k, n] = bwd_dPk.conj() @ fwd_dP[j][m]

                    # Inner control loop
                    for j in range(len(controls)):
                        # Calculate non-mixed derivatives
                        hess[j, n, k, n] = bwd_traj[:, n + 1].conj() @ fwd_d2P[k][j][n]

        else:
            # Complain and bomb out
            raise ValueError("Hessian calculation methods are 'newton' and 'goodwin'.")

        # Merge the blocks and reorder column-major, so that controls vary fastest: [X1 Y1 X2 Y2 ... Xn Yn]
        hess = hess.reshape(nsteps * nctrls, nsteps * nctrls, order='F')

        # Force Hessian symmetry and fill empty Hessian entries
        eye_nsteps = np.eye(nsteps)
        ones_nctrls = np.ones((nctrls, nctrls))
        off_diag_mask = ~np.kron(eye_nsteps, ones_nctrls).astype(bool)
        on_diag_mask = np.kron(eye_nsteps, ones_nctrls).astype(bool)
        hess = (hess + hess.T) * off_diag_mask + (hess + hess.T) / 2 * on_diag_mask

    # Fidelity and its derivatives
    if fidelity_type == 'real':
        # Real part of the overlap, averaged over the nodes if requested
        if fid_avg:
            fidelity = float(np.mean(np.real(overlaps)))
        else:
            fidelity = float(np.real(overlap))

        # Update Hessian
        if hess is not None:
            hess = np.real(hess)

        # Update gradient
        if n_outputs > 2:
            grad = np.real(grad)

    elif fidelity_type == 'imag':
        # Imaginary part of the overlap, averaged over the nodes if requested
        if fid_avg:
            fidelity = float(np.mean(np.imag(overlaps)))
        else:
            fidelity = float(np.imag(overlap))

        # Update Hessian
        if hess is not None:
            hess = np.imag(hess)

        # Update gradient
        if n_outputs > 2:
            grad = np.imag(grad)

    elif fidelity_type == 'square':
        # Absolute square of the overlap, averaged over the nodes if requested
        if fid_avg:
            fidelity = float(np.mean(np.abs(overlaps) ** 2))
        else:
            fidelity = float(np.real(overlap * np.conj(overlap)))

        # Update Hessian
        if hess is not None:
            # Product rule (F-order ravel to match F-order Hessian layout)
            grad_vec = grad.ravel(order='F')
            hess = (
                hess * np.conj(overlap)
                + np.outer(grad_vec, np.conj(grad_vec))
                + np.outer(np.conj(grad_vec), grad_vec)
                + np.conj(hess) * overlap
            )

            # Cleaning up
            hess = np.real(hess)

        # Update gradient
        if n_outputs > 2:
            # Product rule, averaged overlaps are inside the costate
            if fid_avg:
                grad = 2 * np.real(grad)
            else:
                grad = np.real(grad * np.conj(overlap) + overlap * np.conj(grad))

    else:
        # Complain and bomb out
        raise ValueError('unknown fidelity type.')

    # Decouple frozen directions
    if hess is not None:
        hess[frozen.ravel(order='F'), :] = 0
        hess[:, frozen.ravel(order='F')] = 0
        hess[np.ix_(frozen.ravel(order='F'), frozen.ravel(order='F'))] = 1

    # Return the trajectory (a huge array) only if needed
    plotting = spin_system['control'].get('plotting', [])
    traj_plots = {
        'correlation_order',
        'coherence_order',
        'local_each_spin',
        'total_each_spin',
        'level_populations',
        'trajectory',
    }
    if spin_system['control'].get('return_traj', False) or any(p in traj_plots for p in plotting):
        traj_data: dict = {'forward': fwd_traj}
    else:
        traj_data = {'forward': None}

    # Subtract the trajectory penalty
    if pen_on:
        fidelity = fidelity - pen_val
        if n_outputs > 2:
            grad = grad - pen_grad

    # Hand the fixed-arity answer back to the client
    return traj_data, fidelity, grad, hess


def _grumble(
    spin_system: dict,
    drifts: list,
    controls: list,
    waveform: np.ndarray,
    rho_init: np.ndarray | sps.spmatrix,
    rho_targ: np.ndarray | sps.spmatrix,
    fidelity_type: str,
    n_outputs: GrapeOutputs,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef'):
        raise ValueError('this function requires a state vector based formalism.')
    if (
        spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef')
        and spin_system['control']['method'] in ('newton', 'goodwin')
        and any(keyhole is not None for keyhole in spin_system['control']['keyholes'])
    ):
        raise ValueError('Liouville and wavefunction keyholes with Newton/Goodwin Hessians are not implemented.')
    if n_outputs > 3 and any(keyhole is not None for keyhole in spin_system['control']['keyholes']):
        raise ValueError('Liouville and wavefunction keyhole Hessians are not implemented.')
    fid_avg = spin_system['control']['fid_type'] == 'average'
    pen_on = len(spin_system['control']['traj_pen']) > 0
    if n_outputs > 3 and (fid_avg or pen_on):
        raise ValueError('Hessians are not available with trajectory cost terms.')
    if spin_system['control']['steady'] and (fid_avg or pen_on):
        raise ValueError('trajectory cost terms are not available with stroboscopic steady states.')
    if pen_on and spin_system['control']['phase_cycle'].size > 0:
        raise ValueError('trajectory penalties are not available with phase cycles.')
    if spin_system['control'].get('steady', False):
        if spin_system['control']['method'] in ('newton', 'goodwin'):
            raise ValueError('Newton-Raphson unavailable for stroboscopic steady states.')
        if spin_system['control']['integrator'] != 'rectangle':
            raise ValueError('only rectangle integrator supported for stroboscopic steady states.')
        if spin_system['control']['dead_time'] != 0:
            raise ValueError('dead times are inapplicable to stroboscopic steady states.')
        if spin_system['control'].get('prefix') is not None or spin_system['control'].get('suffix') is not None:
            raise ValueError('prefixes and suffixes are inapplicable to stroboscopic steady states.')
        if spin_system['bas']['formalism'] != 'sphten-liouv':
            raise ValueError('sphten-liouv formalism is required for stroboscopic steady states.')
    if not (isinstance(rho_init, np.ndarray) or issparse_any(rho_init) or is_gpu(rho_init)) or rho_init.ndim > 2:
        raise ValueError('rho_init must be a column vector.')
    if not (isinstance(rho_targ, np.ndarray) or issparse_any(rho_targ) or is_gpu(rho_targ)) or rho_targ.ndim > 2:
        raise ValueError('rho_targ must be a column vector.')
    if not isinstance(fidelity_type, str) or fidelity_type not in ('real', 'imag', 'square'):
        raise ValueError("fidelity_type must be 'real', 'imag', or 'square'.")
    if not isinstance(spin_system['control']['fid_type'], str) or spin_system['control']['fid_type'] not in (
        'terminal',
        'average',
    ):
        raise ValueError("spin_system.control.fid_type must be 'terminal' or 'average'.")
    if not isinstance(drifts, list):
        raise ValueError('drifts must be a list of matrices.')
    for n in range(len(drifts)):
        if drifts[n].shape[0] != drifts[n].shape[1]:
            raise ValueError('all elements of drifts list must be square matrices.')
        if drifts[n].shape[0] != rho_init.shape[0] or drifts[n].shape[0] != rho_targ.shape[0]:
            raise ValueError('dimensions of drift, rho_init and rho_targ must be consistent.')
    if not isinstance(controls, list):
        raise ValueError('controls must be a list of square matrices.')
    for n in range(len(controls)):
        if controls[n].shape[0] != controls[n].shape[1] or controls[n].shape[0] != drifts[0].shape[0]:
            raise ValueError('control operators must have the same size as drift operators.')
    if not np.isrealobj(waveform):
        raise ValueError('waveform must be a real numeric array.')
    if waveform.shape[0] != len(controls):
        raise ValueError('number of waveform rows must be equal to the number of controls.')
    if waveform.shape[1] != spin_system['control']['pulse_ntpts']:
        raise ValueError(f'waveform must have {spin_system["control"]["pulse_ntpts"]} columns.')
    if (
        spin_system['control']['integrator'] == 'rectangle'
        and len(spin_system['control']['pulse_dt']) != waveform.shape[1]
    ):
        raise ValueError('pulse_dt must have the same length as waveform for rectangle integrator.')
    if (
        spin_system['control']['integrator'] == 'trapezium'
        and len(spin_system['control']['pulse_dt']) + 1 != waveform.shape[1]
    ):
        raise ValueError('pulse_dt must be one element shorter than waveform for trapezium integrator.')

    # Only the rectangle integrator has a Hessian
    # DIV: 8638a2b7e4e3057e37d28c
    if n_outputs >= GrapeOutputs.HESSIAN and spin_system['control']['integrator'] != 'rectangle':
        raise ValueError("Hessian calculation requires the 'rectangle' integrator.")
