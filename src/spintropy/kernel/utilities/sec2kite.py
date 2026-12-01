"""
Converts a secular relaxation superoperator into the Redfield
kite form by dropping all non-longitudinal cross-relaxation pro-
cesses. Useful when the relaxation superoperator is huge, but
TROSY-like effects are negligible. Syntax:

    R = sec2kite(spin_system, R)

Parameters:

    R - relaxation superoperator

Outputs:

    R - relaxation superoperator

Translated from sec2kite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sec2kite.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import lin2lm, report, unit_state


def sec2kite(spin_system: dict, R: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Drops non-longitudinal cross-relaxation processes from R.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.
    R : numpy.ndarray or scipy.sparse matrix
        A relaxation superoperator in sphten-liouv formalism.

    Returns
    -------
    numpy.ndarray or scipy.sparse matrix
        The relaxation superoperator in Redfield kite form.
    """

    # Check consistency
    _grumble(spin_system, R)

    # Get nonzero count
    if sps.issparse(R):
        nnz_before = R.nnz
    else:
        nnz_before = np.count_nonzero(R)

    # Compile the index of all longitudinal product states in the basis
    _, M = lin2lm(spin_system['bas']['basis'])
    long_states = np.where(np.sum(np.abs(M), axis=1) == 0)[0]

    # Convert R to COO format for element-wise filtering
    if sps.issparse(R):
        R_coo = R.tocoo()
        rows = R_coo.row
        cols = R_coo.col
        vals = R_coo.data.copy()
    else:
        rows, cols = np.nonzero(R)
        vals = R[rows, cols].copy()

    # Build sets for fast membership testing
    long_set = set(long_states.tolist())
    n = R.shape[0]

    # Zero all rates except self-relaxation and longitudinal
    # cross-relaxation terms
    mask = np.array([(r in long_set and c in long_set) or (r == c) for r, c in zip(rows, cols)], dtype=bool)
    vals = vals * mask

    # Recompose the relaxation superoperator
    R = sps.csc_matrix((vals, (rows, cols)), shape=(n, n))
    R.eliminate_zeros()

    # Get nonzero count after
    nnz_after = R.nnz

    # Inform the user
    report(spin_system, 'non-longitudinal cross-relaxation processes dropped,')
    report(spin_system, f'nnz(R) reduced from {nnz_before} to {nnz_after}')

    return R


def _grumble(spin_system: dict, R: np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for sec2kite inputs."""

    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function requires sphten-liouv formalism.')

    if sps.issparse(R):
        if R.shape[0] != R.shape[1]:
            raise ValueError('R must be a square matrix.')
    elif isinstance(R, np.ndarray):
        if R.ndim != 2 or R.shape[0] != R.shape[1]:
            raise ValueError('R must be a square matrix.')
    else:
        raise ValueError('R must be a square matrix.')

    u = unit_state(spin_system)
    if sps.issparse(R):
        norm_val = sps.linalg.norm(R @ u)
    else:
        u_dense = u.toarray().ravel() if sps.issparse(u) else np.asarray(u).ravel()
        R_dense = R if isinstance(R, np.ndarray) else R.toarray()
        norm_val = np.linalg.norm(R_dense @ u_dense)
    if norm_val > 1e-10:
        raise ValueError('R appears to be thermalised, cannot proceed.')
