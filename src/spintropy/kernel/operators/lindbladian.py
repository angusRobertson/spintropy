"""
Generates a Lindblad superoperator from user-specified
left-side and right-side product superoperators and calibrates it
using the experimental relaxation rate of a user-specified state.

Syntax:

    R = lindbladian(A_left, A_right, rho, rlx_rate)

Parameters:

    A_left   - left side product superoperator of the
               interaction that is causing relaxation
               (see operator and hamiltonian)

    A_right  - right side product superoperator of the
               same interaction

    rho      - the state vector whose relaxation rate
               is known from the experiment

    rlx_rate - experimental relaxation rate of rho

Outputs:

    R        - Lindblad relaxation superoperator indu-
               ced by the interaction A, such that
               <rho|R|rho>/norm(rho,2)^2 = -rlx_rate

Translated from lindbladian.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lindbladian.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import isnumeric


def lindbladian(
    A_left: np.ndarray | sps.spmatrix,
    A_right: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    rlx_rate: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix:
    """Generates a calibrated Lindblad relaxation superoperator."""

    # Check consistency
    _grumble(A_left, A_right, rho, rlx_rate)

    # Generate a Lindbladian
    R = A_left @ A_right.conj().T - (A_left.conj().T @ A_left + A_right @ A_right.conj().T) / 2

    # Get a dense copy of the state for the quadratic forms
    if sps.issparse(rho):
        rho_dense = rho.toarray().ravel()
    else:
        rho_dense = np.asarray(rho).ravel()

    # A sparse R stays sparse for the quadratic forms, and anything else reads as an array
    if sps.issparse(R):
        R_form = R
    else:
        R_form = np.asarray(R)

    # Remove the arbitrary scale of the user-supplied state
    # KEEP: 01fffba83aa7a64633d1ff
    # KEEP: 667162065775f12cdeafc7
    rho_dense = rho_dense / sla.norm(rho_dense, 2, check_finite=False)

    # Check for silly inputs, relative to the part of R that acts on rho
    test_val = rho_dense.conj() @ R_form @ rho_dense
    # KEEP: 433213c65009a3fdd316b1
    if abs(test_val) <= 1e-10 * sla.norm(R_form @ rho_dense, 2, check_finite=False):
        raise ValueError('the operator supplied does not appear to relax the given state.')

    # Calibrate the Lindbladian
    R = -rlx_rate * R / test_val

    return R


def _grumble(
    A_left: np.ndarray | sps.spmatrix,
    A_right: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    rlx_rate: int | float | np.integer | np.floating,
) -> None:
    """Input validation for lindbladian."""

    # All inputs must be numeric
    for operand in (A_left, A_right, rho):
        if not (isinstance(operand, (np.ndarray, sps.spmatrix)) or np.isscalar(operand)) or not isnumeric(operand):
            raise ValueError('all inputs must be numeric.')
    # KEEP: 894a623ad6cad77ddff6d6
    if not np.isscalar(rlx_rate) or not isnumeric(rlx_rate):
        raise ValueError('all inputs must be numeric.')

    # rlx_rate must be a finite non-negative real scalar
    if not np.isscalar(rlx_rate) or not np.isrealobj(rlx_rate) or not np.isfinite(rlx_rate) or rlx_rate < 0:
        raise ValueError('rlx_rate must be a finite non-negative real number.')

    # rho must not be a zero vector
    rho_vec = rho.toarray().ravel() if sps.issparse(rho) else np.asarray(rho).ravel()
    # KEEP: f90d0f188b632ddf94b0d5
    if sla.norm(rho_vec, 2, check_finite=False) == 0:
        raise ValueError('rho must not be a zero vector.')


# Morality, it could be argued, represents the way that people
# would like the world to work, wheareas economics represents
# how it actually does work.
#
# Steven D. Levitt, "Freakonomics"
