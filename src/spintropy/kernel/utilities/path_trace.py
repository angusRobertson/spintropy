"""
Liouvillian path tracing. Treats the user-supplied Liouvillian as
the adjacency matrix of a graph, computes the weakly connected sub-
graphs of that graph and returns a list of projectors into indepen-
dently evolving populated subspaces. Syntax:

    projectors = path_trace(spin_system, L, rho)

Parameters:

    L   -  Hamiltonian or Liouvillian matrix

    rho -  the initial state (source state screening)
           or the detection state (destination state
           screening); pass None to disable screening

Outputs:

    projectors - a list of projectors into independently
                 evolving populated subspaces. The projectors
                 are to be used as follows:

                     L_reduced = P.conj().T @ L @ P
                     rho_reduced = P.conj().T @ rho

Note: further information on how this function works is available
      in our papers on this subject

            http://dx.doi.org/10.1063/1.3398146
            http://dx.doi.org/10.1016/j.jmr.2011.03.010

Translated from path_trace.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    matthew.krzystyniak@oerc.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=path_trace.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, report, scomponents, binpack, num2str


@add_citation('Hogben2010', 'State space restriction strategies')
@add_citation('Krzystyniak2011', 'Destination state screening')
def path_trace(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix | None,
) -> list[sps.csc_matrix | int]:
    """Liouvillian path tracing into independently evolving
    populated subspaces."""

    # Check the input
    _grumble(L, rho)

    # Check run conditions
    if 'pt' in spin_system['sys'].get('disable', []):
        # Return a unit projector if path tracing is disabled
        report(spin_system, 'WARNING - path tracing disabled by the user.')
        return [1]

    elif L.shape[1] < spin_system['tols']['merge_dim']:
        # Return a unit projector if the space is small anyway
        report(spin_system, 'small state space - path tracing skipped.')
        return [1]

    else:
        # Report to the user
        report(spin_system, 'analyzing ' + num2str(L.shape[0]) + '-dimensional state space.')
        report(spin_system, 'Liouvillian zero tolerance ' + num2str(spin_system['tols']['liouv_zero']))
        report(spin_system, 'population tolerance for subspace drop ' + num2str(spin_system['tols']['subs_drop']))

    # Get the connectivity matrix
    if sps.issparse(L):
        G = abs(L) > spin_system['tols']['liouv_zero']
    else:
        G = sps.csc_matrix(np.abs(L) > spin_system['tols']['liouv_zero'])

    # Make sure isolated states do not get lost
    G = G + G.T
    G = G + sps.eye(G.shape[0], format='csc')
    G = (G > 0).astype(float)

    # Get the weakly connected subgraphs
    member_states = scomponents(G)

    # Determine the number of subspaces
    n_subspaces = int(np.max(member_states))
    report(spin_system, 'found ' + num2str(n_subspaces) + ' non-interacting subspaces.')
    report(spin_system, 'running subspace population analysis...')

    # All subspaces matter by default
    subspace_important = np.ones(n_subspaces, dtype=bool)

    # Screen by population
    if rho is not None:
        # Extract switches
        tolerance = spin_system['tols']['subs_drop']
        formalism = spin_system['bas']['formalism']

        # Ensure rho is workable
        if sps.issparse(rho):
            rho_arr = rho.toarray()
        else:
            rho_arr = np.asarray(rho)

        # Look at actual populations
        for n in range(n_subspaces):
            # Determine the importance
            mask = member_states == (n + 1)

            if formalism in ('sphten-liouv', 'zeeman-liouv'):
                # Liouville space has state vectors
                rho_sub = rho_arr.ravel() * mask
                subspace_important[n] = np.linalg.norm(rho_sub, 1) > tolerance

            elif formalism == 'zeeman-hilb':
                # Hilbert space has state matrices
                subspace_important[n] = (
                    np.linalg.norm(rho_arr[mask, :], 1) > tolerance or np.linalg.norm(rho_arr[:, mask], 1) > tolerance
                )

            else:
                # Complain and bomb out
                raise ValueError('unexpected formalism specification.')

    # Ignore unpopulated subspaces
    significant_subspaces = np.where(subspace_important)[0] + 1
    n_subspaces = len(significant_subspaces)

    # Preallocate projectors
    projectors = [None] * n_subspaces

    # Build projectors into significant subspaces
    for n in range(n_subspaces):
        # Find states populating the current subspace
        state_index = np.where(member_states == significant_subspaces[n])[0]

        # Determine subspace dimension
        subspace_dim = len(state_index)

        # Build the projector into the current subspace
        projectors[n] = sps.csc_matrix(
            (np.ones(subspace_dim), (state_index, np.arange(subspace_dim))), shape=(L.shape[0], subspace_dim)
        )

    # Compile dimension statistics
    subspace_dims = np.array([p.shape[1] for p in projectors])
    unique_dims = np.unique(subspace_dims)

    # Report to the user
    for dim in unique_dims:
        current_dim_count = np.sum(subspace_dims == dim)
        report(spin_system, num2str(current_dim_count) + ' populated subspaces of dimension ' + num2str(dim))

    total_dim = sum(p.shape[1] for p in projectors)
    report(
        spin_system,
        'keeping a total of '
        + num2str(n_subspaces)
        + ' independent subspaces of total dimension '
        + num2str(total_dim),
    )

    # Merge small subspaces
    if 'merge' in spin_system['sys'].get('disable', []):
        # Inform the user
        report(spin_system, 'WARNING - small subspace merging disabled by the user.')

    else:
        # Inform the user
        report(
            spin_system,
            'merging small subspaces into batches of dimension ' + num2str(spin_system['tols']['merge_dim']) + '...',
        )

        # Call the bin packer
        bins = binpack(subspace_dims, spin_system['tols']['merge_dim'])

        # Group the subspaces
        new_projectors = []
        for bin_indices in bins:
            merged = sps.hstack([projectors[i] for i in bin_indices], format='csc')
            new_projectors.append(merged)
        projectors = new_projectors

        # Report to the user
        for n, p in enumerate(projectors):
            report(spin_system, 'working subspace ' + num2str(n + 1) + ', dim ' + num2str(p.shape[1]))

    return projectors


def _grumble(
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix | None,
) -> None:
    """Consistency enforcement for path_trace."""

    if not (isinstance(L, np.ndarray) or sps.issparse(L)):
        raise ValueError('both inputs must be numeric.')

    if rho is not None and not (isinstance(rho, np.ndarray) or sps.issparse(rho)):
        raise ValueError('both inputs must be numeric.')

    if L.shape[0] != L.shape[1]:
        raise ValueError('L must be square.')

    if rho is not None and L.shape[1] != rho.shape[0]:
        raise ValueError('dimensions of L and rho must be consistent.')


# "My dear fellow, who will let you?"
# "That's not the point. The point is, who will stop me?"
#
# Ayn Rand, "The Fountainhead"
