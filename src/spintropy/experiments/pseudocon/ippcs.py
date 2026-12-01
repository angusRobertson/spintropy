"""
Fits the point electron model PCS to the experimental pseudocontact
shift coordinates and values. Syntax:

    mxyz, chi, pred_pcs, s_mxyz, s_chi = ippcs(nxyz, mguess, expt_pcs)

Parameters:

    nxyz     - nuclear coordinates as Nx3 array, in Angstroms

    mguess   - initial guess for the unpaired electron coordinates
               as [x, y, z], in Angstroms

    expt_pcs - pseudocontact shift in ppm at each nucleus

Outputs:

    mxyz     - optimized paramagnetic centre coordinates as [x,y,z],
               in Angstroms

    chi      - optimized magnetic susceptibility tensor in cubic
               Angstroms

    pred_pcs - predicted pseudocontact shift at each nucleus, ppm

    s_mxyz   - standard deviations of paramagnetic centre
               coordinates as [x,y,z], in Angstroms

    s_chi    - standard deviations of magnetic susceptibility
               tensor elements in cubic Angstroms

Note: a good initial guess for the paramagnetic centre location
      is essential for a successful fit.

Translated from ippcs.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ippcs.m

"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from spintropy import ppcs, jacobianest


def ippcs(
    nxyz: np.ndarray, mguess: np.ndarray, expt_pcs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fits point electron model PCS to experimental data.

    Parameters
    ----------
    nxyz : np.ndarray
        Nuclear coordinates as Nx3 array, in Angstroms.
    mguess : np.ndarray
        Initial guess for electron coordinates as 1x3 array, in Angstroms.
    expt_pcs : np.ndarray
        Experimental PCS values in ppm, as a column vector.

    Returns
    -------
    mxyz : np.ndarray
        Optimized paramagnetic centre coordinates [x, y, z].
    chi : np.ndarray
        Optimized 3x3 susceptibility tensor in cubic Angstroms.
    pred_pcs : np.ndarray
        Predicted PCS values in ppm.
    s_mxyz : np.ndarray
        Standard deviations of centre coordinates.
    s_chi : np.ndarray
        Standard deviations of susceptibility tensor elements.
    """

    # Check consistency
    _grumble(nxyz, mguess, expt_pcs)

    mguess = np.asarray(mguess, dtype=float).ravel()
    expt_pcs = np.asarray(expt_pcs, dtype=float).ravel()

    # Vector of squared residuals
    def vec_res_sq(x: np.ndarray) -> np.ndarray:
        return (expt_pcs - ppcs(nxyz, x[:3], x[3:8])) ** 2

    # Vector of residuals
    def vec_res(x: np.ndarray) -> np.ndarray:
        return expt_pcs - ppcs(nxyz, x[:3], x[3:8])

    # Sum of squared residuals
    def sum_res_sq(x: np.ndarray) -> float:
        return float(np.sum(vec_res_sq(x)))

    # Initial guess for the parameter vector
    x0 = np.concatenate([mguess, 0.1 * np.ones(5)])

    # Gradient at the guess by central differences, which scales the optimality tolerance
    fd_step = np.finfo(float).eps ** (1 / 3) * np.maximum(np.abs(x0), 1.0)
    fd_shift = np.diag(fd_step)
    guess_grad = np.array([sum_res_sq(x0 + fd_shift[k]) - sum_res_sq(x0 - fd_shift[k]) for k in range(x0.size)])
    guess_grad = guess_grad / (2 * fd_step)

    # Set optimisation options
    options = {
        'disp': True,
        'maxiter': np.inf,
        'gtol': 1e-6 * (1 + np.linalg.norm(guess_grad, np.inf)),
        'norm': np.inf,
        'xrtol': 1e-6,
    }

    # Fit the point model
    # DIV: ffa51a27927d9a9c9969ef
    result = minimize(sum_res_sq, x0, method='BFGS', jac='3-point', options=options)
    p = result.x

    # Get the predicted PCS values
    pred_pcs = ppcs(nxyz, p[:3], p[3:8])

    # Compute the Jacobian at the optimal point
    jac, _ = jacobianest(vec_res, p)

    # Get the Studentized residual
    sdr = np.sqrt(sum_res_sq(p) / (expt_pcs.size - 8))

    # Get the standard deviations
    sp = np.sqrt(np.diag((sdr**2) * np.linalg.inv(jac.T @ jac)))

    # Return parameters and standard deviations
    mxyz = p[:3]
    s_mxyz = sp[:3]

    chi = np.array([[p[3], p[4], p[5]], [p[4], p[6], p[7]], [p[5], p[7], -p[3] - p[6]]])

    s_chi = np.array([[sp[3], sp[4], sp[5]], [sp[4], sp[6], sp[7]], [sp[5], sp[7], np.sqrt(sp[3] ** 2 + sp[6] ** 2)]])

    return mxyz, chi, pred_pcs, s_mxyz, s_chi


def _grumble(nxyz: np.ndarray, mguess: np.ndarray, expt_pcs: np.ndarray) -> None:
    """Consistency enforcement for ippcs."""
    nxyz = np.asarray(nxyz)
    expt_pcs = np.asarray(expt_pcs)
    if isinstance(nxyz, np.ndarray) and nxyz.dtype == object:
        # Cell array case (list of arrays)
        raise ValueError('nxyz as list of arrays is not supported in this version.')
    if (not np.isrealobj(nxyz)) or (nxyz.ndim != 2) or (nxyz.shape[1] != 3):
        raise ValueError('nxyz parameter should be a real matrix with three columns.')
    if nxyz.shape[0] != expt_pcs.size:
        raise ValueError('the number of rows in nxyz and expt_pcs arguments must be the same.')
    mguess = np.asarray(mguess).ravel()
    if (not np.isrealobj(mguess)) or (mguess.size != 3):
        raise ValueError('mguess parameter should be a real row vector with three elements.')
    if (not np.isrealobj(expt_pcs)) or (expt_pcs.ndim > 1 and expt_pcs.shape[1] != 1):
        raise ValueError('expt_pcs parameter should be a real column vector.')
