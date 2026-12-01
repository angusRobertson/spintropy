"""
Builds auxiliary matrices for the calculation of the directional
derivatives of the trapezium product quadrature propagator:

          expm(-1i*((HL+HR)/2+(1i*dt/12)*[HL,HR])*dt)

with respect to control coefficients in the evolution generators
HL and HR on the left and the right edge of the interval. The de-
rivatives are calculated using Eq 16 of Goodwin and Kuprov:

                https://doi.org/10.1063/1.4928978

Syntax:

  auxm_l, auxm_r = aux_mat(drifts, controls, cc_comm_idx,
                           cc_comm, dt, cL, cR, k, j=0)

Parameters:

    drifts - a list of two matrices containing drift
             generators at the left (first element) and the
             right (second element) edge of the interval

  controls - a list of K control generators

cc_comm_idx - a KxK boolean array indicating non-zero
              commutation of controls

   cc_comm - a KxK list of control commutation relations

        dt - interval duration, seconds

        cL - control generator coefficients at the left
             edge of the interval

        cR - control generator coefficients at the right
             edge of the interval

         k - the index of the generator inside controls
             list that the differentiation refers to (0-based)

         j - (optional) the index of the 2nd generator
             inside controls list that the differentiation
             refers to. Required for 3x3 block auxiliary
             matrices. Use -1 for none (default).

Outputs:

    auxm_l - auxiliary matrix for the derivative of the
             interval propagator with respect to cL

    auxm_r - auxiliary matrix for the derivative of the
             interval propagator with respect to cR

Translated from aux_mat.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=aux_mat.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation


@add_citation('Goodwin2015', 'Auxiliary matrix formalism')
def aux_mat(
    drifts: list,
    controls: list,
    cc_comm_idx: np.ndarray,
    cc_comm: list,
    dt: int | float | np.integer | np.floating,
    cL: np.ndarray,
    cR: np.ndarray,
    k: int,
    j: int = -1,
) -> tuple[np.ndarray | sps.spmatrix, np.ndarray | sps.spmatrix]:
    """Build auxiliary matrices for trapezium directional derivatives.

    Parameters
    ----------
    drifts : list
        List of two matrices: drift generators at left and right edges.
    controls : list
        List of K control generator matrices.
    cc_comm_idx : np.ndarray
        KxK boolean array; True where controls commute.
    cc_comm : list of list
        KxK nested list of control commutator matrices.
    dt : float
        Interval duration in seconds.
    cL : np.ndarray
        Control coefficients at the left edge.
    cR : np.ndarray
        Control coefficients at the right edge.
    k : int
        Index of the control for differentiation (0-based).
    j : int, optional
        Index of 2nd control for 3x3 block matrices. -1 means none.

    Returns
    -------
    auxm_l : np.ndarray or sparse matrix
        Auxiliary matrix for derivative w.r.t. cL.
    auxm_r : np.ndarray or sparse matrix
        Auxiliary matrix for derivative w.r.t. cR.
    """
    # Check consistency
    _grumble(drifts, controls, cc_comm_idx, cc_comm, dt, cL, cR, k, j)

    # Build left and right generators
    G_left = drifts[0].copy()
    G_right = drifts[1].copy()
    for n in range(len(controls)):
        G_left = G_left + cL[n] * controls[n]
        G_right = G_right + cR[n] * controls[n]

    # Build the overall generator and a blank matrix
    G = (G_left + G_right) / 2 + 1j * dt * (1 / 12) * (G_left @ G_right - G_right @ G_left)
    dim = G.shape[0]
    B = sps.csc_matrix((dim, dim))

    # Start right directional derivative of the generator
    Hk_dir_R = (1 / 2) * controls[k] + 1j * dt * (1 / 12) * (drifts[0] @ controls[k] - controls[k] @ drifts[0])

    # Start left directional derivative of the generator
    Hk_dir_L = (1 / 2) * controls[k] + 1j * dt * (1 / 12) * (controls[k] @ drifts[1] - drifts[1] @ controls[k])

    # Contributions from other controls
    for n in range(len(controls)):
        # If the commutator is non-zero (cc_comm_idx True means they commute)
        if not cc_comm_idx[n, k]:
            # Add right side contribution
            Hk_dir_R = Hk_dir_R + 1j * dt * (1 / 12) * cL[n] * cc_comm[n][k]

            # Add left side contribution
            Hk_dir_L = Hk_dir_L + 1j * dt * (1 / 12) * cR[n] * cc_comm[k][n]

    # For 3x3 block matrices
    if j >= 0:
        # Start right directional derivative of the generator
        Hj_dir_R = (1 / 2) * controls[j] + 1j * dt * (1 / 12) * (drifts[0] @ controls[j] - controls[j] @ drifts[0])

        # Start left directional derivative of the generator
        Hj_dir_L = (1 / 2) * controls[j] + 1j * dt * (1 / 12) * (controls[j] @ drifts[1] - drifts[1] @ controls[j])

        # Contributions from other controls
        for n in range(len(controls)):
            # If the commutator is non-zero
            if not cc_comm_idx[n, j]:
                # Add right side contribution
                Hj_dir_R = Hj_dir_R + 1j * dt * (1 / 12) * cL[n] * cc_comm[n][j]

                # Add left side contribution
                Hj_dir_L = Hj_dir_L + 1j * dt * (1 / 12) * cR[n] * cc_comm[j][n]

    # Build auxiliary matrices
    if j < 0:
        # 2x2 block matrix
        if sps.issparse(G):
            G_dense = G
            auxm_l = sps.bmat([[G_dense, Hk_dir_L], [B, G_dense]], format='csc')
            auxm_r = sps.bmat([[G_dense, Hk_dir_R], [B, G_dense]], format='csc')
        else:
            auxm_l = np.block([[G, Hk_dir_L], [np.zeros_like(G), G]])
            auxm_r = np.block([[G, Hk_dir_R], [np.zeros_like(G), G]])

    else:
        # 3x3 block matrix
        if sps.issparse(G):
            G_dense = G
            Z = B
            auxm_l = sps.bmat([[G_dense, Hk_dir_L, Z], [Z, G_dense, Hj_dir_L], [Z, Z, G_dense]], format='csc')
            auxm_r = sps.bmat([[G_dense, Hk_dir_R, Z], [Z, G_dense, Hj_dir_R], [Z, Z, G_dense]], format='csc')
        else:
            Z = np.zeros_like(G)
            auxm_l = np.block([[G, Hk_dir_L, Z], [Z, G, Hj_dir_L], [Z, Z, G]])
            auxm_r = np.block([[G, Hk_dir_R, Z], [Z, G, Hj_dir_R], [Z, Z, G]])

    return auxm_l, auxm_r


def _grumble(
    drifts: list,
    controls: list,
    cc_comm_idx: np.ndarray,
    cc_comm: list,
    dt: int | float | np.integer | np.floating,
    cL: np.ndarray,
    cR: np.ndarray,
    k: int,
    j: int,
) -> None:
    """Consistency enforcement."""
    if not isinstance(drifts, list):
        raise ValueError('drifts must be a list of matrices.')
    if len(drifts) != 2:
        raise ValueError('drifts must contain exactly two generators.')
    for n in range(len(drifts)):
        if (
            not hasattr(drifts[n], 'shape')
            or drifts[n].shape[0] != drifts[n].shape[1]
            or drifts[n].shape[0] != drifts[0].shape[0]
        ):
            raise ValueError('all elements of drifts list must be square matrices of the same size.')
    if not isinstance(controls, list):
        raise ValueError('controls must be a list of square matrices.')
    for n in range(len(controls)):
        if (
            not hasattr(controls[n], 'shape')
            or controls[n].shape[0] != controls[n].shape[1]
            or controls[n].shape[0] != drifts[0].shape[0]
        ):
            raise ValueError('control generators must have the same size as drift generators.')
    if (
        not isinstance(cc_comm_idx, np.ndarray)
        or cc_comm_idx.dtype != bool
        or cc_comm_idx.shape[0] != cc_comm_idx.shape[1]
        or cc_comm_idx.shape[0] != len(controls)
    ):
        raise ValueError('cc_comm_idx must be a square boolean array with length equal to the number of controls.')
    if not isinstance(cc_comm, list) or len(cc_comm) != len(controls):
        raise ValueError('cc_comm must be a square nested list with one row and column per control.')
    for row in cc_comm:
        if not isinstance(row, list) or len(row) != len(controls):
            raise ValueError('cc_comm must be a square nested list with one row and column per control.')
    if not np.isreal(dt) or not np.isscalar(dt) or dt <= 0:
        raise ValueError('dt must be a positive real scalar.')
    if not np.isrealobj(cL) or not np.isrealobj(cR) or np.size(cL) != len(controls) or np.size(cR) != len(controls):
        raise ValueError('cL and cR must be real arrays with one element per control operator.')
    if not isinstance(k, (int, np.integer)) or k < 0 or k >= len(controls):
        raise ValueError('k must be a non-negative integer below the number of controls.')
    if not isinstance(j, (int, np.integer)) or j < -1 or j >= len(controls):
        raise ValueError('j must be an integer between -1 and the number of controls minus one.')
