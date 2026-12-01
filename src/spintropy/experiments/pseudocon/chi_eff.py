"""
Finds the optimal magnetic susceptibility tensor that a user-supplied
paramagnetic centre probability density must have in order to fit the
PCS data supplied. Syntax:

    chi, pred_pcs = chi_eff(source_cube, ranges, nxyz, expt_pcs)

Parameters:

    source_cube - paramagnetic centre probability density cube

    ranges      - six-element vector giving the extents in Angstroms
                  as [xmin, xmax, ymin, ymax, zmin, zmax]

    nxyz        - nuclear coordinates as Nx3 array, in Angstroms

    expt_pcs    - pseudocontact shift in ppm at each nucleus

Outputs:

    chi         - optimised 3x3 magnetic susceptibility tensor in
                  cubic Angstroms

    pred_pcs    - predicted pseudocontact shift at each nucleus, ppm

Translated from chi_eff.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=chi_eff.m

"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from spintropy import kpcs, mat2sphten, sphten2mat


def chi_eff(
    source_cube: np.ndarray, ranges: np.ndarray, nxyz: np.ndarray, expt_pcs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fits the effective magnetic susceptibility tensor to PCS data.

    Parameters
    ----------
    source_cube : np.ndarray
        Paramagnetic centre probability density cube (3D).
    ranges : np.ndarray
        Six-element vector [xmin, xmax, ymin, ymax, zmin, zmax].
    nxyz : np.ndarray
        Nuclear coordinates as Nx3 array, in Angstroms.
    expt_pcs : np.ndarray
        Experimental pseudocontact shifts in ppm, column vector.

    Returns
    -------
    chi : np.ndarray
        Optimised 3x3 magnetic susceptibility tensor in cubic Angstroms.
    pred_pcs : np.ndarray
        Predicted PCS at each nucleus in ppm.
    """

    # Check consistency
    _grumble(source_cube, ranges, nxyz, expt_pcs)

    # Normalise the density
    normint = (
        (ranges[1] - ranges[0])
        * (ranges[3] - ranges[2])
        * (ranges[5] - ranges[4])
        * np.sum(source_cube)
        / source_cube.size
    )
    source_cube = source_cube / normint

    # Theoretical PCS from chi parameters
    def theo_pcs(x: np.ndarray) -> np.ndarray:
        chi_mat = np.array([[x[0], x[2], x[3]], [x[2], x[1], x[4]], [x[3], x[4], -x[0] - x[1]]])
        pcs_vals, _ = kpcs(source_cube, chi_mat, ranges, nxyz, 'fft')
        return pcs_vals

    # Error function
    def errfun(x: np.ndarray) -> float:
        return float(np.sum((expt_pcs.ravel() - theo_pcs(x).ravel()) ** 2))

    # Initial guess for the parameter vector
    x0 = np.array([0.10, 0.10, 0.01, 0.01, 0.01])

    # Gradient at the guess by central differences, which scales the optimality tolerance
    fd_step = np.finfo(float).eps ** (1 / 3) * np.maximum(np.abs(x0), 1.0)
    fd_shift = np.diag(fd_step)
    guess_grad = np.array([errfun(x0 + fd_shift[k]) - errfun(x0 - fd_shift[k]) for k in range(x0.size)])
    guess_grad = guess_grad / (2 * fd_step)

    # Set optimisation options
    options = {
        'disp': True,
        'maxiter': np.inf,
        'gtol': 1e-6 * (1 + np.linalg.norm(guess_grad, np.inf)),
        'norm': np.inf,
        'xrtol': 1e-6,
    }

    # Run the optimisation
    # DIV: 6d1f0c9be27a4483c15e72
    result = minimize(errfun, x0, method='BFGS', jac='3-point', options=options)
    params = result.x

    # Return parameters as a 3x3 matrix
    chi = np.array(
        [
            [params[0], params[2], params[3]],
            [params[2], params[1], params[4]],
            [params[3], params[4], -params[0] - params[1]],
        ]
    )

    # Isolate the second spherical rank component of chi
    _, _, rank2 = mat2sphten(chi)
    chi = sphten2mat(None, None, rank2)

    # Back-calculate PCS values
    pred_pcs, _ = kpcs(source_cube, chi, ranges, nxyz, 'fft')

    return chi, pred_pcs


def _grumble(source_cube: np.ndarray, ranges: np.ndarray, nxyz: np.ndarray, expt_pcs: np.ndarray) -> None:
    """Consistency enforcement for chi_eff."""
    if source_cube.ndim != 3:
        raise ValueError('source_cube must be a three-dimensional numerical array.')
    if np.any(source_cube < 0):
        raise ValueError('all elements of source_cube must be positive.')
    if np.size(ranges) != 6:
        raise ValueError('ranges must be a numeric array with six elements.')
    if (not np.isrealobj(nxyz)) or (nxyz.ndim != 2) or (nxyz.shape[1] != 3):
        raise ValueError('nxyz parameter should be a real matrix with three columns.')
    expt_flat = np.asarray(expt_pcs).ravel()
    if not np.isrealobj(expt_pcs):
        raise ValueError('expt_pcs parameter should be a real column vector.')
    if nxyz.shape[0] != expt_flat.shape[0]:
        raise ValueError('the number of rows in nxyz and expt_pcs arguments must be the same.')
