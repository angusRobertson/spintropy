"""
Symmetry and trajectory-level state space reduction. Tries all
applicable reduction methods (unless disabled during the call to create)
and returns a list of projectors into a set of independently evolving
reduced subspaces.

Syntax:

    projectors = reduce(spin_system, L, rho)

Parameters:

    L   - Liouvillian matrix

    rho - initial state (source state screening) or
          destination state (destination state screening)

Outputs:

    projectors - a list of projectors into independently
                 evolving reduced subspaces. The projectors are
                 to be used as follows:

                     L_reduced = P.conj().T @ L @ P    (for matrices)
                     rho_reduced = P.conj().T @ rho     (for state vectors)

Notes: further information on what this function does is available
       in our papers on this subject

             http://dx.doi.org/10.1016/j.jmr.2008.08.008
             http://dx.doi.org/10.1063/1.3398146
             http://dx.doi.org/10.1016/j.jmr.2011.03.010

       Briefly, the function tries symmetry factorisation, followed
       by zero track elimination, followed by disconnected subspace
       identification by path tracing.

Translated from reduce.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    matthew.krzystyniak@oerc.ox.ac.uk
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=reduce.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, report, zte, path_trace, num2str


@add_citation('Kuprov2008', 'Krylov propagation and zero track elimination')
@add_citation('Hogben2010', 'State space restriction strategies')
@add_citation('Krzystyniak2011', 'Destination state screening')
def reduce(
    spin_system: dict, L: np.ndarray | sps.spmatrix, rho: np.ndarray | sps.spmatrix | list
) -> list[sps.spmatrix]:
    """Symmetry and trajectory-level state space reduction."""

    # Check the input
    _grumble(spin_system, L, rho)

    # Check for blanket ban
    if 'trajlevel' in spin_system['sys'].get('disable', []):
        report(spin_system, 'WARNING - trajectory level state space restriction disabled by user.')
        return [1]

    # Decide how to proceed
    formalism = spin_system['bas']['formalism']

    if formalism == 'zeeman-hilb':
        # If a list is supplied, make a representative density matrix
        if isinstance(rho, list):
            rho_rep = np.abs(rho[0])
            for n in range(1, len(rho)):
                rho_rep = rho_rep + np.abs(rho[n])
            rho = rho_rep / len(rho)

        # Run symmetry factorization
        if 'symmetry' in spin_system['sys'].get('disable', []):
            # Issue a reminder to the user
            report(spin_system, 'WARNING - permutation symmetry treatment disabled by user.')

            # Return unit matrix
            projectors = [1]

        elif 'irrep' not in spin_system['bas']:
            # Inform the user
            report(spin_system, 'no permutation symmetry information has been supplied.')

            # Return unit matrix
            projectors = [1]

        else:
            # Decide which irreps to keep
            n_irreps = len(spin_system['bas']['irrep'])
            irrep_keep_index = [True] * n_irreps
            for n in range(n_irreps):
                # Check the irrep contribution to the total norm
                irrep_n = spin_system['bas']['irrep'][n]
                if irrep_n['dimension'] == 0:
                    # Update the user
                    report(spin_system, 'irrep #' + num2str(n + 1) + ' has no states in it - dropped.')

                    # Flag the irrep for dropping
                    irrep_keep_index[n] = False

                elif (
                    _matrix_norm(irrep_n['projector'].conj().T @ rho @ irrep_n['projector'])
                    < spin_system['tols']['irrep_drop']
                ):
                    # Update the user
                    report(
                        spin_system,
                        'irrep #'
                        + num2str(n + 1)
                        + ' has less than '
                        + num2str(spin_system['tols']['irrep_drop'])
                        + ' of the initial state norm - dropped.',
                    )

                    # Flag the irrep for dropping
                    irrep_keep_index[n] = False

                else:
                    # Update the user
                    report(
                        spin_system,
                        'irrep #' + num2str(n + 1) + ' contains ' + num2str(irrep_n['dimension']) + ' states - kept.',
                    )

            # Compile the projector list
            projectors = [spin_system['bas']['irrep'][n]['projector'] for n in range(n_irreps) if irrep_keep_index[n]]

    elif formalism == 'zeeman-wavef':
        # If a stack is supplied, choose a representative wavefunction
        if sps.issparse(rho) and rho.shape[1] > 1:
            rho = np.asarray(np.abs(rho).mean(axis=1)).ravel()
        elif hasattr(rho, 'shape') and rho.ndim == 2 and rho.shape[1] > 1:
            rho = np.mean(np.abs(rho), axis=1)

        # Run symmetry factorization
        if 'symmetry' in spin_system['sys'].get('disable', []):
            # Issue a reminder to the user
            report(spin_system, 'WARNING - permutation symmetry treatment disabled by user.')

            # Return unit matrix
            projectors = [1]

        elif 'irrep' not in spin_system['bas']:
            # Inform the user
            report(spin_system, 'no permutation symmetry information has been supplied.')

            # Return unit matrix
            projectors = [1]

        else:
            # Decide which irreps to keep
            n_irreps = len(spin_system['bas']['irrep'])
            irrep_keep_index = [True] * n_irreps
            for n in range(n_irreps):
                # Check the irrep contribution to the total norm
                irrep_n = spin_system['bas']['irrep'][n]
                if irrep_n['dimension'] == 0:
                    # Update the user
                    report(spin_system, 'irrep #' + num2str(n + 1) + ' has dimension zero - dropped.')

                    # Flag the irrep for dropping
                    irrep_keep_index[n] = False

                elif _matrix_norm(irrep_n['projector'].conj().T @ rho) < spin_system['tols']['irrep_drop']:
                    # Update the user
                    report(
                        spin_system,
                        'irrep #'
                        + num2str(n + 1)
                        + ', dimension '
                        + num2str(irrep_n['dimension'])
                        + ' has less than '
                        + num2str(spin_system['tols']['irrep_drop'])
                        + ' of the state norm - dropped.',
                    )

                    # Flag the irrep for dropping
                    irrep_keep_index[n] = False

                else:
                    # Update the user
                    report(
                        spin_system,
                        'irrep #'
                        + num2str(n + 1)
                        + ', dimension '
                        + num2str(irrep_n['dimension'])
                        + ' is active - kept.',
                    )

            # Compile the projector array
            projectors = [spin_system['bas']['irrep'][n]['projector'] for n in range(n_irreps) if irrep_keep_index[n]]

    elif formalism in ('zeeman-liouv', 'sphten-liouv'):
        # If a stack is supplied, choose a representative state vector
        if sps.issparse(rho) and rho.shape[1] > 1:
            rho = np.asarray(np.abs(rho).mean(axis=1)).ravel()
        elif hasattr(rho, 'shape') and rho.ndim == 2 and rho.shape[1] > 1:
            rho = np.mean(np.abs(rho), axis=1)

        # Run symmetry factorization and ZTE
        if 'symmetry' in spin_system['sys'].get('disable', []):
            # Issue a reminder to the user
            report(spin_system, 'WARNING - permutation symmetry treatment disabled by user.')

            # Run zero track elimination
            report(spin_system, 'attempting zero track elimination...')
            projectors = [zte(spin_system, L, rho)]

        elif 'irrep' not in spin_system['bas']:
            # Inform the user
            report(spin_system, 'no permutation symmetry information has been supplied.')

            # Run zero track elimination
            report(spin_system, 'attempting zero track elimination...')
            projectors = [zte(spin_system, L, rho)]

        else:
            # Decide which irreps to keep
            n_irreps = len(spin_system['bas']['irrep'])
            irrep_keep_index = [True] * n_irreps
            for n in range(n_irreps):
                # Check the irrep contribution to the total norm
                irrep_n = spin_system['bas']['irrep'][n]
                if irrep_n['dimension'] == 0:
                    # Update the user
                    report(spin_system, 'irrep #' + num2str(n + 1) + ' has dimension zero - dropped.')

                    # Flag the irrep for dropping
                    irrep_keep_index[n] = False

                elif _matrix_norm(irrep_n['projector'].conj().T @ rho) < spin_system['tols']['irrep_drop']:
                    # Update the user
                    report(
                        spin_system,
                        'irrep #'
                        + num2str(n + 1)
                        + ', dimension '
                        + num2str(irrep_n['dimension'])
                        + ' has less than '
                        + num2str(spin_system['tols']['irrep_drop'])
                        + ' of the state norm - dropped.',
                    )

                    # Flag the irrep for dropping
                    irrep_keep_index[n] = False

                else:
                    # Update the user
                    report(
                        spin_system,
                        'irrep #'
                        + num2str(n + 1)
                        + ', dimension '
                        + num2str(irrep_n['dimension'])
                        + ' is active - kept.',
                    )

            # Compile the projector list
            projectors = [spin_system['bas']['irrep'][n]['projector'] for n in range(n_irreps) if irrep_keep_index[n]]

            # Loop over permutation group irreps
            for n in range(len(projectors)):
                # Report to the user
                report(spin_system, 'irrep #' + num2str(n + 1) + ', attempting zero track elimination...')

                # Run zero track elimination
                zte_projector = zte(spin_system, _proj_both(projectors[n], L), _proj_fwd(projectors[n], rho))

                # Project the projectors
                projectors[n] = _proj_back(projectors[n], zte_projector)

        # Run path tracing
        new_projectors = []
        for n in range(len(projectors)):
            # Inform the user
            report(spin_system, 'path-tracing subspace #' + num2str(n + 1) + '...')

            # Run the path tracing
            pt_projectors = path_trace(spin_system, _proj_both(projectors[n], L), _proj_fwd(projectors[n], rho))

            # Project the projectors
            for k in range(len(pt_projectors)):
                if np.isscalar(pt_projectors[k]):
                    pt_projectors[k] = projectors[n]
                else:
                    pt_projectors[k] = _proj_back(projectors[n], pt_projectors[k])
            new_projectors.extend(pt_projectors)

        # Flatten out the list
        projectors = new_projectors

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')

    return projectors


def _proj_both(P: np.ndarray | sps.spmatrix | int, A: np.ndarray | sps.spmatrix | int) -> np.ndarray | sps.spmatrix:
    """Apply projector on both sides: P' @ A @ P, handling scalar P or A."""
    if np.isscalar(P) and P == 1:
        return A
    if np.isscalar(A) and A == 1:
        return P.conj().T @ P
    return P.conj().T @ A @ P


def _proj_fwd(P: np.ndarray | sps.spmatrix | int, A: np.ndarray | sps.spmatrix | int) -> np.ndarray | sps.spmatrix:
    """Apply projector forward: P' @ A, handling scalar P or A."""
    if np.isscalar(P) and P == 1:
        return A
    if np.isscalar(A) and A == 1:
        return P.conj().T
    return P.conj().T @ A


def _proj_back(P: np.ndarray | sps.spmatrix | int, A: np.ndarray | sps.spmatrix | int) -> np.ndarray | sps.spmatrix:
    """Apply projector backward: P @ A, handling scalar P or A."""
    if np.isscalar(P) and P == 1:
        return A
    if np.isscalar(A) and A == 1:
        return P
    return P @ A


def _matrix_norm(A: np.ndarray | sps.spmatrix) -> float:
    """Compute the 1-norm of a matrix (sparse or dense)."""
    if sps.issparse(A):
        return sps.linalg.norm(A, 1)
    else:
        return np.linalg.norm(A, 1)


def _grumble(spin_system: dict, L: np.ndarray | sps.spmatrix, rho: np.ndarray | sps.spmatrix | list) -> None:
    """Input validation for reduce."""

    if not (isinstance(L, np.ndarray) or sps.issparse(L)):
        raise ValueError('L must be numeric.')

    if L.shape[0] != L.shape[1]:
        raise ValueError('L must be a square matrix.')


# For centuries, the battle of morality was fought between those who claimed
# that your life belongs to God and those who claimed that it belongs to your
# neighbours - between those who preached that the good is self-sacrifice for
# the sake of ghosts in heaven and those who preached that the good is self-
# sacrifice for the sake of incompetents on earth. And no one came to say that
# your life belongs to you and the good is to live it.
#
# Ayn Rand, "Atlas Shrugged"
