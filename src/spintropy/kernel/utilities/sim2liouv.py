"""
Moves a zeeman-hilb simulation context into Liouville space. When
the formalism specified in the spin system object is 'zeeman-hilb',
this function projects the evolution generators into Liouville
space, converts the standard state-like and operator-like fields
of the parameters structure, rebuilds the basis index table, mig-
rates the symmetry irrep projectors into the adjoint representa-
tion, and sets the formalism to 'zeeman-liouv'; for all other
formalisms, every argument is returned unchanged. This makes
Liouville-space pulse sequences callable with zeeman-hilb
inputs. Syntax:

    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

Parameters:

    spin_system  - Spinach spin system object

    parameters   - pulse sequence parameters structure; the
                   state-like fields rho0, coil, and screen
                   (matrices or their horizontal concatena-
                   tions) are stretched into state vectors,
                   and the operator-like fields pulse_op,
                   mw_oper, ez_oper, and homodec_oper become
                   commutation superoperators, when present

    H            - Hamiltonian operator, converted into a
                   commutation superoperator; an empty
                   matrix is passed through

    R            - relaxation matrix, converted into an
                   anticommutation superoperator with the
                   unit state exempted from damping; an
                   empty matrix is passed through

    K            - kinetics matrix, converted into an
                   anticommutation superoperator; an empty
                   matrix is passed through

Outputs:

    spin_system  - spin system object with zeeman-liouv
                   formalism and basis information

    parameters   - parameters structure with the standard
                   fields converted into Liouville space

    H,R,K        - Liouville space evolution generators

Note: a Hilbert space density matrix block S(n)*Y*S(k)' maps to
      the state vector kron(conj(S(k)),S(n))*Y(:), and so each
      ordered pair of Hilbert space irrep projectors yields the
      Liouville space irrep projector kron(conj(S(k)),S(n)).
      Every such subspace is invariant under superoperators
      built from symmetry-respecting Hilbert space generators;
      unpopulated subspaces are dropped by reduce() at run time
      in the usual way.

Note: the anticommutation superoperator of a Hilbert space rela-
      xation matrix damps the unit state, which the Liouville
      space branch of relaxation() never does. The row and the
      column of the unit state are therefore projected out of
      the converted R, so that the unit state is neither damped
      nor a source of relaxation and the trace is conserved. For
      the scalar damping matrix that the kernel builds in Hilbert
      space the result coincides with the Liouville space damp
      operator. The unit state spans all diagonal irrep pairs,
      and those are merged into one subspace so that the projec-
      ted R stays block-diagonal in the irrep table that reduce()
      evolves independently.

Translated from sim2liouv.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sim2liouv.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import hilb2liouv, md5_hash, num2str, report, unit_state


def sim2liouv(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> tuple[dict, dict, object, object, object]:
    """Move a zeeman-hilb simulation context into Liouville space.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object.
    parameters : dict
        Pulse sequence parameters.
    H, R, K : array_like or sparse
        Hamiltonian, relaxation and kinetics operators.

    Returns
    -------
    tuple
        ``(spin_system, parameters, H, R, K)``, converted when the
        formalism was zeeman-hilb and unchanged otherwise.
    """

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Only the zeeman-hilb formalism needs the move
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        # Do not write through to the caller's structures
        # DIV: 2e0c4b7f16a9d3850be7c1
        spin_system = dict(spin_system)
        spin_system['bas'] = dict(spin_system['bas'])
        parameters = dict(parameters)

        # Inform the user
        report(spin_system, 'projecting zeeman-hilb simulation into Liouville space...')

        # Project the evolution generators into Liouville space
        H = hilb2liouv(H, 'comm')
        R = hilb2liouv(R, 'acomm')
        K = hilb2liouv(K, 'acomm')

        # Get the Hilbert space basis table and dimension
        zbas = spin_system['bas']['basis']
        zbas = zbas.toarray() if sps.issparse(zbas) else np.asarray(zbas)
        hdim = zbas.shape[0]

        # Stretch the state-like parameters
        for name in ('rho0', 'coil', 'screen'):
            if name in parameters:
                parameters[name] = _stretch(parameters[name], hdim)

        # Project the operator-like parameters
        for name in ('pulse_op', 'mw_oper', 'ez_oper', 'homodec_oper'):
            if name in parameters:
                parameters[name] = hilb2liouv(parameters[name], 'comm')

        # Rebuild the basis index table for the Liouville space
        basis_table = np.hstack([np.tile(zbas, (hdim, 1)), np.kron(zbas, np.ones((hdim, 1), dtype=zbas.dtype))])
        spin_system['bas']['basis'] = sps.csc_matrix(basis_table)

        # Refresh existing cache identity using the canonical basis hash
        # KEEP: 5457a93008e4abae109286
        if 'basis_hash' in spin_system['bas']:
            spin_system['bas']['basis_hash'] = md5_hash(spin_system['bas']['basis'])

        # Migrate the irreps into the adjoint representation
        if 'irrep' in spin_system['bas']:
            # Grab the Hilbert space irreps
            hs_irreps = spin_system['bas']['irrep']
            n_irreps = len(hs_irreps)

            # Preallocate the Liouville space irrep array
            ls_irreps: list[dict] = [{'projector': None, 'dimension': None} for _ in range(n_irreps**2 - n_irreps + 1)]

            # Diagonal irrep pairs share the unit state and are merged into the first subspace
            # KEEP: 1b81059b82bf8cabb1d9f8
            ls_irreps[0]['projector'] = sps.csc_matrix((hdim**2, 0))
            ls_irreps[0]['dimension'] = 0
            pair_idx = 0

            # Loop over ordered pairs of Hilbert space irreps
            for n in range(n_irreps):
                for k in range(n_irreps):
                    # Build the irrep pair projector and dimension
                    pair_proj = sps.kron(_conj(hs_irreps[n]['projector']), hs_irreps[k]['projector'], format='csc')
                    pair_dim = hs_irreps[n]['dimension'] * hs_irreps[k]['dimension']

                    # Merge diagonal pairs, store off-diagonal pairs separately
                    if n == k:
                        ls_irreps[0]['projector'] = sps.hstack([ls_irreps[0]['projector'], pair_proj], format='csc')
                        ls_irreps[0]['dimension'] = ls_irreps[0]['dimension'] + pair_dim
                    else:
                        pair_idx = pair_idx + 1
                        ls_irreps[pair_idx]['projector'] = pair_proj
                        ls_irreps[pair_idx]['dimension'] = pair_dim

            # Write the Liouville space irreps
            spin_system['bas']['irrep'] = ls_irreps
            report(
                spin_system,
                'Hilbert space irreps migrated into Liouville space, '
                + num2str(len(ls_irreps))
                + ' irrep pair subspaces.',
            )

        # Update the formalism setting
        spin_system['bas']['formalism'] = 'zeeman-liouv'

        # Project the unit state out of the relaxation superoperator
        # KEEP: bfdbf665cd0fa7ee09233a
        if 0 not in R.shape:
            U = unit_state(spin_system)
            R = R - U @ (U.conj().T @ R) - (R @ U) @ U.conj().T + U @ (U.conj().T @ R @ U) @ U.conj().T
            report(spin_system, 'unit state exempted from the projected relaxation superoperator.')

    return spin_system, parameters, H, R, K


def _stretch(field: np.ndarray | sps.spmatrix, hdim: int) -> np.ndarray | sps.spmatrix:
    """Reshapes a field to hdim^2 rows by stacking its columns.

    A horizontal concatenation of matrices becomes a horizontal
    concatenation of state vectors, one per column.
    """

    if sps.issparse(field):
        field = field.toarray()
    return np.asarray(field).reshape((hdim**2, -1), order='F')


def _conj(projector: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Elementwise conjugate, for a dense or a sparse projector."""

    return projector.conj()


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: object,
    R: object,
    K: object,
) -> None:
    """Consistency enforcement for sim2liouv inputs."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv', 'zeeman-hilb', 'zeeman-wavef'):
        raise ValueError("unrecognised formalism in spin_system['bas']['formalism'].")
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')
    for operator in (H, R, K):
        if sps.issparse(operator):
            continue
        array = np.asarray(operator)
        if array.dtype == bool or not np.issubdtype(array.dtype, np.number):
            raise ValueError('H, R, and K must be numeric arrays.')
