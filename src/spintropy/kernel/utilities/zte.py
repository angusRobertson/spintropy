"""
Zero track elimination function. Inspects the first few steps in the
system trajectory and drops the states that did not get populated to
a user-specified tolerance. Syntax:

    projector = zte(spin_system, L, rho, nstates=None)

Parameters:

    L       - the Liouvillian to be used for time
              propagation

    rho     - the initial state to be used for
              time propagation

    nstates - if this parameter is specified, only
              nstates most populated states are kept,
              irrespective of the tolerance parameter

Output:

    projector - projector matrix into the reduced space,
                to be used as follows:

                    L_reduced = P.conj().T @ L @ P
                    rho_reduced = P.conj().T @ rho

Note: default tolerance may be altered by setting
      sys['tols']['zte_tol'] before calling create.

Note: further information on how this function works is available
      in IK's JMR paper on the subject

              http://dx.doi.org/10.1016/j.jmr.2008.08.008

Note: if tiny interactions or nearly equivalent spins are present,
      it is best to leave zero track elimination disabled. Enable it
      explicitly by adding 'zte' to the sys['enable'] list.

Translated from zte.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=zte.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, cheap_norm, report, step, num2str
from spintropy.kernel.backend import to_cpu


@add_citation('Kuprov2008', 'Krylov propagation and zero track elimination')
def zte(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    nstates: int | float | np.integer | np.floating | None = None,
) -> sps.spmatrix | int:
    """Zero track elimination for Liouville space trajectories."""

    # Validate the input
    _grumble(spin_system, L, rho)

    # Validate the number of states if it is specified
    if nstates is not None and (
        not isinstance(nstates, (int, float, np.integer, np.floating))
        or not np.isreal(nstates)
        or not np.isscalar(nstates)
        or nstates < 1
        or nstates % 1 != 0
        or nstates > int(np.prod(rho.shape))
    ):
        raise ValueError('nstates must be a positive integer not exceeding the state space dimension.')

    # Take the state count as a Python integer, which slicing requires
    if nstates is not None:
        nstates = int(nstates)

    # Run Zero Track Elimination
    if 'zte' not in spin_system['sys']['enable']:
        # Skip if instructed to do so by the user
        report(spin_system, 'zero track elimination not enabled, basis left unchanged.')

        # Return a unit matrix
        return 1

    # Ensure rho is a dense 1D array for element-wise operations
    if sps.issparse(rho):
        rho_vec = np.asarray(rho.toarray()).ravel()
    else:
        rho_vec = np.asarray(rho).ravel()

    if np.count_nonzero(rho_vec) / rho_vec.size > spin_system['tols']['zte_maxden']:
        # Skip if the benefit is likely to be minor
        report(spin_system, 'WARNING - too few zeros in the state vector, basis left unchanged.')

        # Return a unit matrix
        return 1

    elif np.linalg.norm(rho_vec, 1) < spin_system['tols']['zte_tol']:
        # Skip if the state vector norm is too small for Krylov procedure
        report(spin_system, 'WARNING - state vector norm below drop tolerance, basis left unchanged.')

        # Return a unit matrix
        return 1

    else:
        # Get the time step
        # DIV: 878051225136ff9e65d48b
        with np.errstate(divide='ignore'):
            timestep = 1.0 / np.float64(cheap_norm(L))

        # Do not allow infinite time step
        if np.isinf(timestep):
            report(spin_system, 'zero Liouvillian supplied, using unit time step.')
            timestep = 1.0

        # Extract ZTE parameters
        zte_tol = spin_system['tols']['zte_tol']
        zte_nsteps = spin_system['tols']['zte_nsteps']

        # Report to the user
        if nstates is not None:
            report(spin_system, 'keeping ' + num2str(nstates) + ' states with the greatest trajectory weight.')
        else:
            report(
                spin_system,
                'dropping states with amplitudes below '
                + num2str(zte_tol)
                + ' within the first '
                + num2str(timestep * zte_nsteps)
                + ' seconds.',
            )
        report(
            spin_system,
            'a maximum of ' + num2str(zte_nsteps) + ' steps shall be taken, ' + num2str(timestep) + ' seconds each.',
        )

        # Preallocate the trajectory column-major, so that each column is one contiguous block
        # KEEP: 2e69e40ca54a872393fa1c
        n_elements = rho_vec.size
        trajectory = np.zeros((n_elements, zte_nsteps), dtype=complex, order='F')

        # Set the starting point
        trajectory[:, 0] = rho_vec
        report(
            spin_system,
            'evolution step 0, active space dimension ' + num2str(np.count_nonzero(np.abs(trajectory[:, 0]) > zte_tol)),
        )

        # Compute trajectory steps with Krylov technique
        for n in range(1, zte_nsteps):
            # Take a step forward
            # GAP: 673814a573dffd6384c9ae
            rho_next = to_cpu(step(spin_system, L, trajectory[:, n - 1].reshape(-1, 1), timestep))
            trajectory[:, n] = np.asarray(rho_next).ravel()

            # Analyze the trajectory
            prev_space_dim = np.count_nonzero(np.max(np.abs(trajectory[:, :n]), axis=1) > zte_tol)
            curr_space_dim = np.count_nonzero(np.max(np.abs(trajectory[:, : n + 1]), axis=1) > zte_tol)

            # Inform the user
            report(spin_system, 'evolution step ' + num2str(n) + ', active space dimension ' + num2str(curr_space_dim))

            # Terminate if done early
            if curr_space_dim == prev_space_dim:
                trajectory = trajectory[:, : n + 1]
                break

        # Determine which tracks to drop
        if nstates is not None:
            # Determine state amplitudes
            amplitudes = np.max(np.abs(trajectory), axis=1)

            # Sort the maximum amplitudes in descending order, with ties in ascending index order
            # KEEP: 982d92073d666ab1c39e9d
            index = amplitudes.size - 1 - np.argsort(amplitudes[::-1], kind='stable')[::-1]

            # Drop all states beyond a given number
            zero_track_mask = np.ones(n_elements, dtype=bool)
            zero_track_mask[index[:nstates]] = False

        else:
            # Drop all states with maximum amplitude below the threshold
            zero_track_mask = np.max(np.abs(trajectory), axis=1) < zte_tol

        # Take a unit matrix and delete the columns
        # corresponding to zero tracks
        projector = sps.eye(L.shape[0], format='csc')
        keep_cols = np.where(~zero_track_mask)[0]
        projector = projector[:, keep_cols]

        # Report back to the user
        report(
            spin_system,
            'state space dimension reduced from ' + num2str(L.shape[1]) + ' to ' + num2str(projector.shape[1]),
        )

    return projector


def _grumble(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement for zte."""

    if spin_system['bas']['formalism'] not in ('zeeman-liouv', 'sphten-liouv'):
        raise ValueError('zero track elimination is only available for zeeman-liouv and sphten-liouv formalisms.')

    if not (isinstance(L, np.ndarray) or sps.issparse(L)):
        raise ValueError('both inputs must be numeric.')

    if not (isinstance(rho, np.ndarray) or sps.issparse(rho)):
        raise ValueError('both inputs must be numeric.')

    rho_arr = rho.toarray() if sps.issparse(rho) else np.asarray(rho)
    if rho_arr.ndim > 2 or (rho_arr.ndim == 2 and min(rho_arr.shape) > 1):
        raise ValueError('single state vector expected, not a stack.')

    if L.shape[0] != L.shape[1]:
        raise ValueError('Liouvillian must be square.')

    if L.shape[1] != rho_arr.shape[0]:
        raise ValueError('Liouvillian and state vector dimensions must be consistent.')


# Every great scientific truth goes through three stages. First, people say
# it conflicts with the Bible. Next they say it had been discovered before.
# Lastly they say they always believed it.
#
# Louis Agassiz
