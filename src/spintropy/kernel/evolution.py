"""
Time evolution function. Performs all types of time propagation
with automatic trajectory level state space restriction.

Syntax:

    answer = evolution(spin_system, L, coil, rho, timestep,
                       nsteps, output, destination)

Parameters:

  For Liouville space calculations:

    L      - the Liouvillian to be used during evolution. If L is
             assembled manually from the Hamiltonian commutation
             superoperator H, the relaxation superoperator R, and
             the kinetics superoperator K, use L = H + 1j*R + 1j*K.

    rho    - the initial state vector or a horizontal stack thereof

    output - a string giving the type of evolution that is required

               'final' - returns the final state vector or a horizontal
                         stack thereof.

               'trajectory' - returns the stack of state vectors giving
                              the trajectory of the system starting from
                              rho with the user-specified number of steps
                              and step length.

               'total'   - returns the integral of the observable trace
                           from the simulation start to infinity. This
                           option requires the presence of relaxation.

               'refocus' - evolves the first vector for zero steps,
                           second vector for one step, third vector for
                           two steps, etc., consistent with the second
                           stage of evolution in the indirect dimension
                           after a refocusing pulse.

               'observable' - returns the time dynamics of an observable
                              as a vector (if starting from a single ini-
                              tial state) or a matrix (if starting from a
                              stack of initial states).

               'multichannel' - returns the time dynamics of several
                                observables as rows of a matrix (if
                                starting from a single initial state)
                                or as a channels-by-time-by-states
                                array (if starting from a stack of
                                initial states). Note that destination
                                state screening may be less efficient
                                when there are multiple destinations
                                to screen against.

    coil   - the detection state, used when 'observable' is specified as
             the output option. If 'multichannel' is selected, the coil
             should contain multiple columns corresponding to individual
             observable vectors.

    destination - (optional) the state to be used for destination state
                  screening.

  For Hilbert space calculations:

    L         - Hamiltonian matrix

    coil      - observable operator (if any)

    rho       - initial density matrix

    timestep  - duration of a single time step (seconds)

    nsteps    - number of steps to take

    output    - a string giving the type of evolution that is required

               'final' - returns the final density matrix.

               'trajectory' - returns a list of density matrices
                              giving the trajectory of the system star-
                              ting from rho with the user-specified num-
                              ber of steps and step length.

               'refocus' - evolves the first matrix for zero steps,
                           second matrix for one step, third matrix for
                           two steps, etc., consistent with the second
                           stage of evolution in the indirect dimension
                           after a refocusing pulse.

               'observable' - returns the time dynamics of an observable
                              as a vector.

    destination - this argument is ignored.

 For wavefunction calculations the Liouville space call signature
 applies with L the Hamiltonian matrix, rho a wavefunction or a
 horizontal stack thereof, and coil a reference wavefunction: the
 'observable' and 'multichannel' outputs return overlap trajectories
 of the coil with the evolving wavefunction; expectation values of
 operators require a density matrix formalism. Stacks are supported
 by 'final', 'refocus', 'observable', and 'multichannel'; the
 'trajectory' output takes a single column, and 'total' is not
 defined for unitary wavefunction evolution.

Outputs:

    answer - a vector, a matrix, a channels-by-time-by-states array,
             or a list of matrices, depending on the options
             set during the call

Translated from evolution.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    ohad.levinkron@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=evolution.m

"""

from __future__ import annotations

import math
import operator
import numpy as np
import scipy.sparse as sps
from spintropy import report, clean_up, hdot, krylov, reduce, propagator, parfor, num2str, isworkernode, poolsize
from spintropy import mtimes_fallback
from spintropy.kernel.backend import to_gpu, to_cpu, is_gpu, issparse_any


def _evolution_final_algorithm(subspace, spin_system, nsubs, timestep, nsteps):
    """One subspace of a final state evolution."""

    # Grab the subspace number and local copies of its slices
    sub, L_loc, rho_loc, proj_loc = subspace

    # Inform the user
    report(spin_system, 'evolving subspace ' + num2str(sub + 1) + ' of ' + num2str(nsubs) + '...')

    # Clean up the local copies
    L_loc = clean_up(spin_system, L_loc, spin_system['tols']['liouv_zero'])
    rho_loc = clean_up(spin_system, rho_loc, spin_system['tols']['zte_tol'])

    # Decide if Krylov should be used
    krylov_tol = spin_system['tols']['krylov_tol']
    krylov_disabled = 'krylov' in spin_system['sys'].get('disable', [])
    krylov_enabled = 'krylov' in spin_system['sys'].get('enable', [])

    if ((L_loc.shape[1] < krylov_tol) or krylov_disabled) and (not krylov_enabled):
        # Ignore user timing and use optimal one
        rho_loc_ncols = rho_loc.shape[1] if rho_loc.ndim == 2 else 1
        nsteps_opt = math.ceil(math.log2(L_loc.shape[0] / (rho_loc_ncols * math.log(2))))
        nsteps_opt = max(1, nsteps_opt)
        total_time = timestep * nsteps
        timestep_loc = total_time / nsteps_opt

        # Inform the user
        report(
            spin_system,
            'dim(L)='
            + num2str(L_loc.shape[0])
            + ', rho stack size '
            + num2str(rho_loc_ncols)
            + ', '
            + num2str(nsteps_opt)
            + ' substeps in optimal stepping.',
        )

        # Get the exponential propagator
        report(spin_system, 'building the propagator...')
        P = propagator(spin_system, L_loc, timestep_loc)

        # Ensure rho_loc is dense 2D
        rho_loc = _to_dense_2d(rho_loc)

        # Run the propagation
        want_gpu = 'gpu' in spin_system['sys']['enable']
        if want_gpu:
            report(spin_system, 'propagating the system on GPU...')
            P = to_gpu(P)
            rho_loc = to_gpu(rho_loc)
            for n in range(nsteps_opt):
                rho_loc = P @ rho_loc
            rho_loc = to_cpu(rho_loc)
        else:
            report(spin_system, 'propagating the system on CPU...')
            for n in range(nsteps_opt):
                rho_loc = P @ rho_loc

    else:
        # For very large subspaces use Krylov
        report(spin_system, 'large Liouvillian, propagating using Krylov algorithm... ')
        rho_loc = krylov(spin_system, L_loc, None, rho_loc, timestep, nsteps, 'final')

    # Project back into full space and convert to COO
    rho_loc = clean_up(spin_system, rho_loc, spin_system['tols']['zte_tol'])
    rho_full = _proj_back(proj_loc, _to_sparse(rho_loc))
    rho_coo = sps.coo_matrix(rho_full)
    return rho_coo.row, rho_coo.col, rho_coo.data


def _evolution_total_algorithm(subspace, spin_system, nsubs):
    """One subspace of a trajectory integral."""

    # Grab the subspace number and local copies of its slices
    sub, L_loc, rho_loc, coil_loc = subspace

    # Inform the user
    report(spin_system, 'evolving subspace ' + num2str(sub + 1) + ' of ' + num2str(nsubs) + '...')

    # Clean up the local copies
    L_loc = clean_up(spin_system, L_loc, spin_system['tols']['liouv_zero'])
    rho_loc = clean_up(spin_system, rho_loc, spin_system['tols']['zte_tol'])
    coil_loc = clean_up(spin_system, coil_loc, spin_system['tols']['zte_tol'])

    # Compute the integral
    report(spin_system, 'integrating the trajectory...')
    rho_dense = _to_dense(rho_loc)
    coil_dense = _to_dense(coil_loc)

    # Solve (1i*L)*x = rho with the sparse or the dense solver
    if sps.issparse(L_loc):
        # KEEP: 931accafe48c8d0292da41
        solution = sps.linalg.spsolve(sps.csc_matrix(1j * L_loc), rho_dense).reshape(rho_dense.shape)
    else:
        solution = np.linalg.solve(1j * _to_dense(L_loc), rho_dense)

    # Project the solution onto the coil
    answer_loc = np.real(coil_dense.conj().T @ solution)

    # Update the user
    report(spin_system, 'integration finished.')

    return answer_loc


def _evolution_trajectory_algorithm(subspace, spin_system, nsubs, timestep, nsteps):
    """One subspace of a trajectory evolution."""

    # Grab the subspace number and local copies of its slices
    sub, L_loc, rho_loc, proj_loc = subspace

    # Inform the user
    report(spin_system, 'evolving subspace ' + num2str(sub + 1) + ' of ' + num2str(nsubs) + '...')

    # Clean up the local copies
    L_loc = clean_up(spin_system, L_loc, spin_system['tols']['liouv_zero'])
    rho_loc = clean_up(spin_system, rho_loc, spin_system['tols']['zte_tol'])

    # Propagate the system
    krylov_tol = spin_system['tols']['krylov_tol']
    krylov_disabled = 'krylov' in spin_system['sys'].get('disable', [])
    krylov_enabled = 'krylov' in spin_system['sys'].get('enable', [])

    if ((L_loc.shape[1] < krylov_tol) or krylov_disabled) and (not krylov_enabled):
        # Preallocate the answer
        traj = np.zeros((rho_loc.shape[0], nsteps + 1), dtype=np.complex128)

        # Get the exponential propagator
        report(spin_system, 'building the propagator...')
        P = propagator(spin_system, L_loc, timestep)

        # Propagate the system
        want_gpu = 'gpu' in spin_system['sys']['enable']
        if want_gpu:
            report(spin_system, 'propagating the system on GPU...')
            P = to_gpu(P)
            rho_loc = to_gpu(rho_loc)
            for n in range(nsteps + 1):
                traj[:, n] = _to_col(to_cpu(rho_loc))
                # DIV: 487fa6a486303a1aed9749
                rho_loc = mtimes_fallback(spin_system, P, rho_loc)
        else:
            report(spin_system, 'propagating the system on CPU...')
            for n in range(nsteps + 1):
                traj[:, n] = _to_col(rho_loc)
                rho_loc = P @ rho_loc

    else:
        # Krylov propagation
        report(spin_system, 'large Liouvillian, propagating using Krylov algorithm... ')
        traj = krylov(spin_system, L_loc, None, rho_loc, timestep, nsteps, 'trajectory')

    # Project back into the full space
    traj = clean_up(spin_system, traj, spin_system['tols']['zte_tol'])
    traj_full = _proj_back(proj_loc, _to_sparse(traj))
    traj_coo = sps.coo_matrix(traj_full)
    return traj_coo.row, traj_coo.col, traj_coo.data


def _evolution_refocus_algorithm(subspace, spin_system, nsubs, timestep):
    """One subspace of a refocusing evolution."""

    # Grab the subspace number and local copies of its slices
    sub, L_loc, rho_loc, proj_loc = subspace

    # Inform the user
    report(spin_system, 'evolving subspace ' + num2str(sub + 1) + ' of ' + num2str(nsubs) + '...')

    # Clean up the local copies
    L_loc = clean_up(spin_system, L_loc, spin_system['tols']['liouv_zero'])
    rho_loc = clean_up(spin_system, rho_loc, spin_system['tols']['zte_tol'])

    # Note whether the stack arrives real
    real_stack = not np.iscomplexobj(rho_loc)

    # Propagate the system
    krylov_tol = spin_system['tols']['krylov_tol']
    krylov_disabled = 'krylov' in spin_system['sys'].get('disable', [])
    krylov_enabled = 'krylov' in spin_system['sys'].get('enable', [])

    if ((L_loc.shape[1] < krylov_tol) or krylov_disabled) and (not krylov_enabled):
        # Get the exponential propagator
        report(spin_system, 'building the propagator...')
        P = propagator(spin_system, L_loc, timestep)

        # Ensure rho_loc is a dense complex 2D array this body owns
        rho_loc = _to_dense_2d(rho_loc, copy=True).astype(np.complex128, copy=False)

        # Propagate the system
        want_gpu = 'gpu' in spin_system['sys']['enable']
        if want_gpu:
            report(spin_system, 'propagating the system on GPU...')
            P_gpu = to_gpu(P)
            for n in range(1, rho_loc.shape[1]):
                rho_cur = to_gpu(rho_loc[:, n].reshape(-1, 1))
                for k in range(1, n + 1):
                    rho_cur = P_gpu @ rho_cur
                rho_loc[:, n] = to_cpu(rho_cur).ravel()
        else:
            report(spin_system, 'propagating the system on CPU...')
            for n in range(1, rho_loc.shape[1]):
                rho_loc[:, n:] = P @ rho_loc[:, n:]

    else:
        # Krylov propagation
        report(spin_system, 'large Liouvillian, propagating using Krylov algorithm... ')
        rho_loc = krylov(spin_system, L_loc, None, rho_loc, timestep, None, 'refocus')

    # Keep the stack complex only while an imaginary part is non-zero
    # DIV: ac91e8873fe913cb88a6d6
    if (real_stack or rho_loc.shape[1] > 1) and not rho_loc.imag.any():
        rho_loc = rho_loc.real

    # Project back into the full space
    rho_loc = clean_up(spin_system, rho_loc, spin_system['tols']['zte_tol'])
    rho_full = _proj_back(proj_loc, _to_sparse(rho_loc))
    rho_coo = sps.coo_matrix(rho_full)
    return rho_coo.row, rho_coo.col, rho_coo.data


def _evolution_observable_algorithm(subspace, spin_system, nsubs, timestep, nsteps):
    """One subspace of an observable evolution."""

    # Grab the subspace number and local copies of its slices
    sub, L_loc, rho_loc, coil_loc = subspace

    # Inform the user
    report(spin_system, 'evolving subspace ' + num2str(sub + 1) + ' of ' + num2str(nsubs) + '...')

    # Clean up the local copies
    L_loc = clean_up(spin_system, L_loc, spin_system['tols']['liouv_zero'])
    rho_loc = clean_up(spin_system, rho_loc, spin_system['tols']['zte_tol'])
    coil_loc = clean_up(spin_system, coil_loc, spin_system['tols']['zte_tol'])

    # Propagate the system
    krylov_tol = spin_system['tols']['krylov_tol']
    krylov_disabled = 'krylov' in spin_system['sys'].get('disable', [])
    krylov_enabled = 'krylov' in spin_system['sys'].get('enable', [])

    if ((L_loc.shape[1] < krylov_tol) or krylov_disabled) and (not krylov_enabled):
        # Get the exponential propagator
        report(spin_system, 'building the propagator...')
        P = propagator(spin_system, L_loc, timestep)

        # Preallocate the local answer
        rho_loc_ncols = rho_loc.shape[1] if rho_loc.ndim == 2 else 1
        answer_loc = np.zeros((nsteps + 1, rho_loc_ncols), dtype=complex)

        # Propagate and detect
        want_gpu = 'gpu' in spin_system['sys']['enable']
        if want_gpu:
            report(spin_system, 'propagating the system on GPU...')
            P = to_gpu(P)
            rho_loc = to_gpu(rho_loc)
            coil_loc = to_gpu(coil_loc)
            for n in range(nsteps + 1):
                # DIV: 487fa6a486303a1aed9749
                answer_loc[n, :] = _to_dense(to_cpu(mtimes_fallback(spin_system, coil_loc.conj().T, rho_loc))).ravel()
                rho_loc = mtimes_fallback(spin_system, P, rho_loc)
        else:
            report(spin_system, 'propagating the system on CPU...')
            for n in range(nsteps + 1):
                answer_loc[n, :] = _to_dense(coil_loc.conj().T @ rho_loc).ravel()
                rho_loc = P @ rho_loc

    else:
        # Krylov propagation
        report(spin_system, 'large Liouvillian, propagating using Krylov algorithm... ')
        answer_loc = krylov(spin_system, L_loc, coil_loc, rho_loc, timestep, nsteps, 'observable')

    # Update the user
    report(spin_system, 'propagation finished.')

    return answer_loc


def _evolution_multichannel_algorithm(subspace, spin_system, nsubs, timestep, nsteps):
    """One subspace of a multichannel evolution."""

    # Grab the subspace number and local copies of its slices
    sub, L_loc, rho_loc, coil_loc = subspace

    # Inform the user
    # DIV: c2bce8209defdc20d73371
    report(spin_system, 'evolving subspace ' + num2str(sub + 1) + ' of ' + num2str(nsubs) + '...')

    # Clean up the local copies
    L_loc = clean_up(spin_system, L_loc, spin_system['tols']['liouv_zero'])
    rho_loc = clean_up(spin_system, rho_loc, spin_system['tols']['zte_tol'])
    coil_loc = clean_up(spin_system, coil_loc, spin_system['tols']['zte_tol'])

    # Propagate the system
    krylov_tol = spin_system['tols']['krylov_tol']
    krylov_disabled = 'krylov' in spin_system['sys'].get('disable', [])
    krylov_enabled = 'krylov' in spin_system['sys'].get('enable', [])

    if ((L_loc.shape[1] < krylov_tol) or krylov_disabled) and (not krylov_enabled):
        # Get the exponential propagator
        report(spin_system, 'building the propagator...')
        P = propagator(spin_system, L_loc, timestep)

        # Preallocate the local answer
        rho_loc_ncols = rho_loc.shape[1] if rho_loc.ndim == 2 else 1
        answer_loc = np.zeros((coil_loc.shape[1], nsteps + 1, rho_loc_ncols), dtype=np.complex128)

        # Propagate the system
        want_gpu = 'gpu' in spin_system['sys']['enable']
        if want_gpu:
            report(spin_system, 'propagating the system on GPU...')
            P = to_gpu(P)
            rho_loc = to_gpu(rho_loc)
            coil_loc = to_gpu(coil_loc)
            for n in range(nsteps + 1):
                # DIV: 487fa6a486303a1aed9749
                answer_loc[:, n, :] = _to_dense_2d(to_cpu(mtimes_fallback(spin_system, coil_loc.conj().T, rho_loc)))
                rho_loc = mtimes_fallback(spin_system, P, rho_loc)
        else:
            report(spin_system, 'propagating the system on CPU...')
            for n in range(nsteps + 1):
                answer_loc[:, n, :] = _to_dense_2d(coil_loc.conj().T @ rho_loc)
                rho_loc = P @ rho_loc

        # A single initial state gives a channels-by-time matrix
        # DIV: b04f05ed730cb1decb0602
        if answer_loc.shape[2] == 1:
            answer_loc = answer_loc[:, :, 0]

    else:
        # Krylov propagation
        report(spin_system, 'large Liouvillian, propagating using Krylov algorithm... ')
        answer_loc = krylov(spin_system, L_loc, coil_loc, rho_loc, timestep, nsteps, 'multichannel')

    # Update the user
    report(spin_system, 'propagation finished.')

    return answer_loc


def _evolution_split_algorithm(blocks, P_sub, coil_sub, nsteps):
    """One worker's columns of the Kuprov-Edwards parallel split."""

    # Localize the problem
    rho_local, cov_local = blocks
    fid_local = np.zeros(nsteps + 1, dtype=complex)

    # Loop over time steps
    for n in range(nsteps + 1):
        # Write local fid
        fid_local[n] = hdot(coil_sub @ cov_local, rho_local)

        # Step forward on rho and cov
        rho_local = P_sub @ rho_local
        cov_local = P_sub @ cov_local

    return fid_local


def evolution(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    coil: np.ndarray | sps.spmatrix | None,
    rho: np.ndarray | sps.spmatrix | list,
    timestep: int | float | np.integer | np.floating | None,
    nsteps: int | float | np.integer | np.floating | None,
    output: str,
    destination: np.ndarray | sps.spmatrix | None = None,
) -> np.ndarray | sps.spmatrix | list:
    """Time evolution function with automatic state space restriction."""

    # Normalize an empty list coil to None
    if isinstance(coil, list) and len(coil) == 0:
        coil = None

    # Check consistency
    _grumble(L, coil, rho, timestep, nsteps, output)

    # A whole-valued float counts steps as the integer it equals; 'final' only multiplies by it
    # DIV: 44d6586a7cf170d457d51a
    if output != 'final' and isinstance(nsteps, (float, np.floating)) and float(nsteps).is_integer():
        nsteps = int(nsteps)

    # Call Krylov propagation for polyadics
    if hasattr(L, '__class__') and L.__class__.__name__ == 'Polyadic':
        report(spin_system, 'polyadic generator received, forwarding to krylov()...')
        answer = krylov(spin_system, L, coil, rho, timestep, nsteps, output)

        # Squeeze a single-column observable to a 1D vector
        if output == 'observable':
            answer = _ravel_single_column(answer)
        return answer

    # Gather state vectors from GPUs
    rho = to_cpu(rho)

    # Gather the remaining operands: this function is host-side throughout
    L = to_cpu(L)
    coil = to_cpu(coil)
    destination = to_cpu(destination)

    # Decide how to proceed
    formalism = spin_system['bas']['formalism']

    if formalism in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef'):
        # Apply trajectory-level reduction algorithms
        report(spin_system, 'trying to reduce the problem dimension...')

        # Decide the screening algorithm
        if 'dss' in spin_system['sys'].get('disable', []):
            # If DSS is disabled, run forward reduction
            report(spin_system, 'WARNING - destination state screening is disabled.')
            projectors = reduce(spin_system, L, rho)

        elif destination is not None:
            # If destination state is supplied, use it for DSS
            report(spin_system, 'destination state screening using supplied state.')
            projectors = reduce(spin_system, L.conj().T, destination)

        elif output in ('observable',):
            # If coil state is supplied, use it for DSS
            report(spin_system, 'destination state screening using coil state.')
            projectors = reduce(spin_system, L.conj().T, coil)

        else:
            # Default to the usual forward screening
            report(spin_system, 'destination state screening is not applicable.')
            projectors = reduce(spin_system, L, rho)

        # Count subspaces
        nsubs = len(projectors)

        # Run the evolution
        if output == 'final':
            # Create arrays of projections
            L_sub = [None] * nsubs
            rho_sub = [None] * nsubs
            report(spin_system, 'splitting the space...')
            for sub in range(nsubs):
                L_sub[sub] = _proj_both(projectors[sub], L)
                rho_sub[sub] = _proj_fwd(projectors[sub], rho)

            # Loop in parallel over independent subspaces
            # KEEP: d5333a07163090011bead8
            results = parfor(
                _evolution_final_algorithm,
                list(zip(range(nsubs), L_sub, rho_sub, projectors, strict=True)),
                (spin_system, nsubs, timestep, nsteps),
            )

            # Update the user
            report(spin_system, 'propagation finished.')

            # Recombine the subspaces, of which there may be none with entries
            report(spin_system, 'recombining subspaces...')
            non_empty = [result for result in results if len(result[0]) > 0]
            out_shape = (
                rho.shape[0],
                rho.shape[1] if rho.ndim == 2 else 1,
            )
            if non_empty:
                all_rows = np.concatenate([result[0] for result in non_empty])
                all_cols = np.concatenate([result[1] for result in non_empty])
                all_vals = np.concatenate([result[2] for result in non_empty])
            else:
                all_rows = all_cols = np.zeros(0, dtype=int)
                all_vals = np.zeros(0)
            answer = sps.csc_matrix((all_vals, (all_rows, all_cols)), shape=out_shape)
            answer = clean_up(spin_system, answer, spin_system['tols']['zte_tol'])
            report(spin_system, 'data retrieval finished.')

        elif output == 'total':
            # Refuse integrals of unitary dynamics
            if formalism == 'zeeman-wavef':
                raise ValueError('total observable integral is not defined for unitary wavefunction evolution.')

            # Create arrays of projections
            L_sub = [None] * nsubs
            rho_sub = [None] * nsubs
            coil_sub = [None] * nsubs
            report(spin_system, 'splitting the space...')
            for sub in range(nsubs):
                L_sub[sub] = _proj_both(projectors[sub], L)
                rho_sub[sub] = _to_dense(_proj_fwd(projectors[sub], rho))
                coil_sub[sub] = _proj_fwd(projectors[sub], coil)

            # Loop in parallel over independent subspaces, starting with zero
            # KEEP: d5333a07163090011bead8
            answer = parfor(
                _evolution_total_algorithm,
                list(zip(range(nsubs), L_sub, rho_sub, coil_sub, strict=True)),
                (spin_system, nsubs),
                reduction=operator.add,
                initial=0,
            )

            # Make sure a full array is returned
            if sps.issparse(answer):
                answer = answer.toarray()
            answer = np.asarray(answer)

        elif output == 'trajectory':
            # Refuse state vector stacks
            if getattr(rho, 'ndim', 1) == 2 and rho.shape[1] > 1:
                raise ValueError('trajectory output is not available for state vector stacks.')

            # Create arrays of projections
            L_sub = [None] * nsubs
            rho_sub = [None] * nsubs
            report(spin_system, 'splitting the space...')
            for sub in range(nsubs):
                L_sub[sub] = _proj_both(projectors[sub], L)
                rho_sub[sub] = _proj_fwd(projectors[sub], rho)

            # Loop in parallel over independent subspaces
            # KEEP: d5333a07163090011bead8
            results = parfor(
                _evolution_trajectory_algorithm,
                list(zip(range(nsubs), L_sub, rho_sub, projectors, strict=True)),
                (spin_system, nsubs, timestep, nsteps),
            )

            # Update the user
            report(spin_system, 'propagation finished.')

            # Recombine the subspaces, of which there may be none
            report(spin_system, 'recombining subspaces...')
            if results:
                all_rows = np.concatenate([result[0] for result in results])
                all_cols = np.concatenate([result[1] for result in results])
                all_vals = np.concatenate([result[2] for result in results])
            else:
                all_rows = all_cols = np.zeros(0, dtype=int)
                all_vals = np.zeros(0)
            answer = sps.csc_matrix(
                (all_vals, (all_rows, all_cols)),
                shape=(rho.shape[0], nsteps + 1),
            )
            answer = clean_up(spin_system, answer, spin_system['tols']['zte_tol'])
            report(spin_system, 'data retrieval finished.')

        elif output == 'refocus':
            # Create arrays of projections
            L_sub = [None] * nsubs
            rho_sub = [None] * nsubs
            report(spin_system, 'splitting the space...')
            for sub in range(nsubs):
                L_sub[sub] = _proj_both(projectors[sub], L)
                rho_sub[sub] = _proj_fwd(projectors[sub], rho)

            # Loop in parallel over independent subspaces
            # KEEP: d5333a07163090011bead8
            results = parfor(
                _evolution_refocus_algorithm,
                list(zip(range(nsubs), L_sub, rho_sub, projectors, strict=True)),
                (spin_system, nsubs, timestep),
            )

            # Update the user
            report(spin_system, 'propagation finished.')

            # Recombine the subspaces, of which there may be none
            report(spin_system, 'recombining subspaces...')
            if results:
                all_rows = np.concatenate([result[0] for result in results])
                all_cols = np.concatenate([result[1] for result in results])
                all_vals = np.concatenate([result[2] for result in results])
            else:
                all_rows = all_cols = np.zeros(0, dtype=int)
                all_vals = np.zeros(0)
            answer = sps.csc_matrix(
                (all_vals, (all_rows, all_cols)),
                shape=(rho.shape[0], rho.shape[1] if rho.ndim == 2 else 1),
            )
            answer = clean_up(spin_system, answer, spin_system['tols']['zte_tol'])
            report(spin_system, 'data retrieval finished.')

        elif output == 'observable':
            # Create arrays of projections
            L_sub = [None] * nsubs
            rho_sub = [None] * nsubs
            coil_sub = [None] * nsubs
            report(spin_system, 'splitting the space...')
            for sub in range(nsubs):
                L_sub[sub] = _proj_both(projectors[sub], L)
                rho_sub[sub] = _proj_fwd(projectors[sub], rho)
                coil_sub[sub] = _proj_fwd(projectors[sub], coil)

            # Preallocate the answer
            rho_ncols = rho.shape[1] if rho.ndim == 2 else 1
            answer = np.zeros((nsteps + 1, rho_ncols), dtype=complex)

            # Loop in parallel over independent subspaces
            # KEEP: d5333a07163090011bead8
            answer = parfor(
                _evolution_observable_algorithm,
                list(zip(range(nsubs), L_sub, rho_sub, coil_sub, strict=True)),
                (spin_system, nsubs, timestep, nsteps),
                reduction=operator.add,
                initial=answer,
            )

            # Squeeze a single-column result to a 1D vector
            answer = _ravel_single_column(answer)

        elif output == 'multichannel':
            # Create arrays of projections
            L_sub = [None] * nsubs
            rho_sub = [None] * nsubs
            coil_sub = [None] * nsubs
            report(spin_system, 'splitting the space...')
            for sub in range(nsubs):
                L_sub[sub] = _proj_both(projectors[sub], L)
                rho_sub[sub] = _proj_fwd(projectors[sub], rho)
                coil_sub[sub] = _proj_fwd(projectors[sub], coil)

            # Preallocate the answer
            rho_ncols = rho.shape[1] if rho.ndim == 2 else 1
            answer = np.zeros((coil.shape[1], nsteps + 1, rho_ncols), dtype=complex)

            # A single initial state gives a channels-by-time matrix
            # DIV: 63a01620620586bb63ad88
            if rho_ncols == 1:
                answer = answer[:, :, 0]

            # Loop in parallel over independent subspaces
            # KEEP: d5333a07163090011bead8
            answer = parfor(
                _evolution_multichannel_algorithm,
                list(zip(range(nsubs), L_sub, rho_sub, coil_sub, strict=True)),
                (spin_system, nsubs, timestep, nsteps),
                reduction=operator.add,
                initial=answer,
            )

        else:
            # Complain and bomb out
            raise ValueError('invalid output option.')

    # KEEP: 12dbe54eacc5dddfc3516a
    elif formalism == 'zeeman-hilb':
        # Run the reduction
        projectors = reduce(spin_system, L, rho)

        # Run the evolution
        if output == 'final':
            # Ignore user timing
            total_time = timestep * nsteps

            # Decide how to proceed
            if spin_system['bas']['approximation'] == 'none':
                # Compute the exponential propagator
                P = propagator(spin_system, L, total_time)

                # Report to the user
                report(spin_system, 'propagating the system...')

                # Parallelise if possible
                if isinstance(rho, list):
                    # Run over list elements (sequential)
                    for k in range(len(rho)):
                        rho[k] = P @ rho[k] @ P.conj().T

                    # Return the result
                    answer = rho

                else:
                    # Just apply the propagator
                    answer = P @ rho @ P.conj().T

                # Report to the user
                report(spin_system, 'propagation finished.')

            else:
                # Complain and bomb out
                raise ValueError('unrecognised approximation specification.')

        elif output == 'observable':
            # Decide how to proceed
            if spin_system['bas']['approximation'] == 'none':
                # If a stack is received, run 2D acquisition
                if isinstance(rho, list):
                    # Compute the exponential propagator
                    P = propagator(spin_system, L, timestep)

                    # Preallocate the answer
                    answer = np.zeros((nsteps + 1, len(rho)), dtype=complex)

                    # Report to the user
                    report(spin_system, 'propagating the system (sequential over stack)...')

                    # Loop over the elements of the stack
                    for k in range(len(rho)):
                        # Grab local copies
                        rho_local = rho[k]
                        ans_local = np.zeros_like(answer[:, k])

                        # Loop over time steps
                        for n in range(nsteps + 1):
                            # Compute the observable
                            ans_local[n] = hdot(coil, rho_local)

                            # Step forward
                            rho_local = P @ rho_local @ P.conj().T

                        # Assign the slice
                        answer[:, k] = ans_local

                # If inside a parallel loop, avoid spmd
                elif isworkernode():
                    # Compute the exponential propagator
                    P = propagator(spin_system, L, timestep)

                    # Preallocate the answer
                    answer = np.zeros(nsteps + 1, dtype=complex)

                    # Report to the user
                    report(spin_system, 'propagating the system (worker node)...')

                    # Loop over time steps
                    for n in range(nsteps + 1):
                        # Compute the observable
                        answer[n] = hdot(coil, rho)

                        # Step forward
                        rho = P @ rho @ P.conj().T

                # Otherwise use Kuprov-Edwards parallel split
                else:
                    # Preallocate the answer
                    answer = np.zeros(nsteps + 1, dtype=complex)

                    # Report to the user
                    report(spin_system, 'propagating the system (Kuprov-Edwards parallel split)...')

                    # Loop over the irreps
                    for sub in range(len(projectors)):
                        # Report to the user
                        report(
                            spin_system,
                            'irreducible representation ' + num2str(sub + 1) + '/' + num2str(len(projectors)) + '...',
                        )

                        # Project the calculation
                        L_sub = _proj_both(projectors[sub], L)
                        rho_sub = _proj_both(projectors[sub], rho)
                        coil_sub = _proj_both(projectors[sub], coil)

                        # Compute the exponential propagator
                        P_sub = propagator(spin_system, L_sub, timestep)

                        # One column block per worker, and none of them empty
                        n_blocks = max(1, min(poolsize(), rho_sub.shape[1]))

                        # Distribute the initial condition
                        rho_blocks = _column_blocks(rho_sub, n_blocks)

                        # Distribute covector array
                        cov_sub = sps.eye(rho_sub.shape[0], rho_sub.shape[1], format='csc')
                        cov_blocks = _column_blocks(cov_sub, n_blocks)

                        # Parallel processing, summing the local fids
                        # DIV: 7c885e9158491b07174d33
                        answer_sub = parfor(
                            _evolution_split_algorithm,
                            zip(rho_blocks, cov_blocks),
                            (P_sub, coil_sub, nsteps),
                            reduction=operator.add,
                        )

                        # Return the result
                        answer = answer + answer_sub

                # Report to the user
                report(spin_system, 'propagation finished.')

            else:
                # Complain and bomb out
                raise ValueError('unrecognised approximation specification.')

            # Make sure a full array is returned
            if sps.issparse(answer):
                answer = answer.toarray()
            answer = np.asarray(answer)

        elif output == 'trajectory':
            # Decide how to proceed
            if spin_system['bas']['approximation'] == 'none':
                # Compute the exponential propagator
                P = propagator(spin_system, L, timestep)

                # Preallocate the answer
                answer = [None] * (nsteps + 1)

                # Compute the trajectory
                report(spin_system, 'propagating the system...')
                for n in range(nsteps + 1):
                    answer[n] = rho
                    rho = P @ rho @ P.conj().T
                report(spin_system, 'propagation finished.')

            else:
                # Complain and bomb out
                raise ValueError('unrecognised approximation specification.')

        elif output == 'refocus':
            # Decide how to proceed
            if spin_system['bas']['approximation'] == 'none':
                # Only a list holds a stack of density matrices
                # DIV: a84a070a68057ecef1a0a8
                if not isinstance(rho, list):
                    raise ValueError('refocus in zeeman-hilb requires a list of density matrices.')

                # The caller keeps its own list
                rho = list(rho)

                # Compute the exponential propagator
                P = propagator(spin_system, L, timestep)

                # Propagate the system
                report(spin_system, 'propagating the system...')
                for k in range(1, len(rho)):
                    # Grab a local copy
                    rho_local = rho[k]

                    # Propagate local copy
                    for n in range(1, k + 1):
                        rho_local = P @ rho_local @ P.conj().T

                    # Return local copy
                    rho[k] = rho_local

                answer = rho
                report(spin_system, 'propagation finished.')

            else:
                # Complain and bomb out
                raise ValueError('unrecognised approximation specification.')

        else:
            # Complain and bomb out
            raise ValueError('unknown evolution option for zeeman-hilb formalism.')

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')

    return answer


def _proj_fwd(P: np.ndarray | sps.spmatrix | int | float, A: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Apply projector: compute P.conj().T @ A, handling scalar P=1."""
    if isinstance(P, (int, float, np.integer, np.floating)) and P == 1:
        return A
    return P.conj().T @ A


def _proj_both(P: np.ndarray | sps.spmatrix | int | float, A: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Apply projector on both sides: P.conj().T @ A @ P, handling scalar P=1."""
    if isinstance(P, (int, float, np.integer, np.floating)) and P == 1:
        return A
    return P.conj().T @ A @ P


def _proj_back(P: np.ndarray | sps.spmatrix | int | float, A: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Apply reverse projector: P @ A, handling scalar P=1."""
    if isinstance(P, (int, float, np.integer, np.floating)) and P == 1:
        return A
    return P @ A


def _column_blocks(A: np.ndarray | sps.spmatrix, n_blocks: int) -> list:
    """Split A into n_blocks column blocks, the first rem(ncols, n_blocks) of them one column wider."""

    # Slice sparse storage by columns
    if sps.issparse(A):
        A = A.tocsc()

    # Default partition of a one-dimensional codistributor
    n_cols = A.shape[1]
    widths = [n_cols // n_blocks + 1] * (n_cols % n_blocks) + [n_cols // n_blocks] * (n_blocks - n_cols % n_blocks)
    part_limits = np.concatenate(([0], np.cumsum(widths)))
    return [A[:, part_limits[k] : part_limits[k + 1]] for k in range(n_blocks)]


def _to_sparse(A: np.ndarray | sps.spmatrix) -> sps.spmatrix:
    """Convert to sparse CSC if not already sparse."""
    if sps.issparse(A):
        return A
    return sps.csc_matrix(A)


def _to_dense(A: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Convert to dense ndarray if sparse."""
    if sps.issparse(A):
        return A.toarray()
    return np.asarray(A)


def _to_dense_2d(A: np.ndarray | sps.spmatrix, copy: bool = False) -> np.ndarray:
    """Convert to dense 2D ndarray, into a private buffer when copy is set."""
    if sps.issparse(A):
        A = A.toarray()
    elif copy:
        A = np.array(A)
    A = np.asarray(A)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    return A


def _ravel_single_column(A: np.ndarray) -> np.ndarray:
    """Ravel a single-column 2D array to a 1D vector, and return any other shape unchanged."""
    if A.ndim == 2 and A.shape[1] == 1:
        return A.ravel()
    return A


def _to_col(A: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Convert to a 1D column for assignment to array columns."""
    if is_gpu(A):
        A = to_cpu(A)
    if sps.issparse(A):
        return np.asarray(A.toarray()).ravel()
    return np.asarray(A).ravel()


def _grumble(
    L: np.ndarray | sps.spmatrix,
    coil: np.ndarray | sps.spmatrix | None,
    rho: np.ndarray | sps.spmatrix | list,
    timestep: float | None,
    nsteps: int | float | np.integer | np.floating | None,
    output: str,
) -> None:
    """Input validation for evolution."""

    if not (isinstance(L, np.ndarray) or sps.issparse(L) or hasattr(L, '__matmul__')):
        raise ValueError('Liouvillian must be numeric.')

    if coil is not None and not (isinstance(coil, np.ndarray) or issparse_any(coil) or is_gpu(coil)):
        raise ValueError('coil argument must be numeric.')

    if not (isinstance(rho, np.ndarray) or issparse_any(rho) or is_gpu(rho) or isinstance(rho, list)):
        raise ValueError('rho argument must either be numeric or a cell array')

    # Timestep and nsteps may be None, which output='total' passes for both
    if timestep is not None and not isinstance(timestep, (int, float, np.integer, np.floating)):
        raise ValueError('timestep argument must be numeric.')

    if nsteps is not None and not isinstance(nsteps, (int, float, np.integer, np.floating)):
        raise ValueError('nsteps must be numeric.')

    valid_outputs = ('observable', 'final', 'trajectory', 'total', 'multichannel', 'refocus')
    if not isinstance(output, str) or output not in valid_outputs:
        raise ValueError('observable argument must be a valid character string.')

    if hasattr(L, '__class__') and L.__class__.__name__ == 'Polyadic' and output == 'total':
        raise ValueError('total observable integral is not available for polyadic generators.')


# Degrees of ability vary, but the basic principle remains the same: the
# degree of a man's independence, initiative and personal love for his work
# determines his talent as a worker and his worth as a man. Independence is
# the only gauge of human virtue and value. What a man is and makes of him-
# self; not what he has or hasn't done for others. There is no substitute
# for personal dignity. There is no standard of personal dignity except
# independence.
#
# Ayn Rand, "The Fountainhead"
