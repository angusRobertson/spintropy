"""
Fits experimental PCS data using the distributed paramagnetc centre
model described in

                 http://dx.doi.org/10.1039/c6cp05437d

Syntax:

    mxyz, chi, Ilm, pred_pcs, s_mxyz, s_chi, s_Ilm = ilpcs(nxyz, expt_pcs, ranks, mguess, compute_stats)

Parameters:

    nxyz     - nuclear coordinates as [x y z] with multiple rows,
               at which PCS is to be evaluated, in Angstroms.

    expt_pcs - a column vector of experimental pseudocontact shifts
               in ppm

    ranks    - row of multipole expansion ranks to be used in the
               fitting procedure, starting with 0; the rank 0 moment
               is fixed by normalisation and is not fitted

    mguess   - guess value for the paramagnetic centre position,
               a three-element vector in Angstrom

    compute_stats - when True, the Jacobian is estimated at the
                    optimum and the three standard deviation outputs
                    are computed; when False (the default) they are
                    None and the whole block is skipped, restoring
                    the .m's own nargout>4 gate.

Output:

    mxyz     - optimized paramagnetic centre coordinates as [x y z],
               in Angstroms.

    chi      - optimized magnetic susceptibility tensor in cubic
               Angstroms.

    Ilm      - list of arrays of numbers corresponding to the
               multipole moments defined in the paper cited above:

                 for L=0,  Ilm=N/2/sqrt(pi)

                 for L=1,  Ilm=[real(I11) I10 imag(I11)]

                 for L=2,  Ilm=[real(I22) real(I21) I20 imag(I21) imag(I22)]

               et cetera.

    pred_pcs - predicted pseudocontact shift (in ppm) at each of
               the nuclei.

    chi      - optimized magnetic susceptibility tensor in cubic
               Angstroms.

    s_mxyz   - standard deviations of paramagnetic centre
               coordinates as [x y z], in Angstroms, or None
               when compute_stats is False.

    s_chi    - standard deviations of magnetic susceptibility
               tensor elements in cubic Angstroms, or None when
               compute_stats is False.

    s_Ilm    - standard deviations of the multipole moments, arranged
               in the same order as the moments themselves, or None
               when compute_stats is False.

Note: a good initial guess for the paramagnetic centre location is
      essential for a successful fit.

Translated from ilpcs.m

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ilpcs.m

"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from spintropy import add_citation, lpcs, multipack, jacobianest


@add_citation('Suturina2016', 'Distributed model of mobile spin label PCS')
def ilpcs(
    nxyz: np.ndarray,
    expt_pcs: np.ndarray,
    ranks: np.ndarray | list,
    mguess: np.ndarray,
    compute_stats: bool = False,
) -> tuple[np.ndarray, np.ndarray, list, np.ndarray, np.ndarray | None, np.ndarray | None, list | None]:
    """Fits PCS data using distributed paramagnetic centre model.

    Parameters
    ----------
    nxyz : np.ndarray
        Nuclear coordinates as Nx3 array, in Angstroms.
    expt_pcs : np.ndarray
        Experimental PCS values in ppm, as a column vector.
    ranks : array_like
        Array of multipole expansion ranks, starting with 0.
    mguess : np.ndarray
        Initial guess for paramagnetic centre position [x,y,z].
    compute_stats : bool, optional
        Estimate the Jacobian at the optimum and compute the three
        standard deviation outputs. Default False, because five of the
        six call sites in the tree discard them. Declining it skips a
        Romberg-extrapolated numerical Jacobian that re-evaluates the
        residual vector many times per fitted parameter.

    Returns
    -------
    mxyz : np.ndarray
        Optimized paramagnetic centre coordinates.
    chi : np.ndarray
        Optimized 3x3 susceptibility tensor in cubic Angstroms.
    Ilm : list
        List of multipole moment arrays.
    pred_pcs : np.ndarray
        Predicted PCS values in ppm.
    s_mxyz : np.ndarray or None
        Standard deviations of centre coordinates. None when
        compute_stats is False.
    s_chi : np.ndarray or None
        Standard deviations of susceptibility tensor elements. None when
        compute_stats is False.
    s_Ilm : list or None
        Standard deviations of multipole moments. None when
        compute_stats is False.
    """

    # Check consistency
    _grumble(nxyz, expt_pcs, ranks, mguess)

    ranks = np.asarray(ranks, dtype=int).ravel()
    mguess = np.asarray(mguess, dtype=float).ravel()
    expt_pcs = np.asarray(expt_pcs, dtype=float).ravel()

    # Count the multipole variables
    nonzero_ranks = ranks[ranks != 0]
    n_mvars = int(np.sum(2 * nonzero_ranks + 1))

    # Vector of squared residuals
    def vec_res_sq(x: np.ndarray) -> np.ndarray:
        ilm = multipack(ranks, np.concatenate([[0.5 / np.sqrt(np.pi)], x[8:]]))
        return (expt_pcs - lpcs(nxyz, x[:3], ranks, ilm, x[3:8])) ** 2

    # Vector of residuals
    def vec_res(x: np.ndarray) -> np.ndarray:
        ilm = multipack(ranks, np.concatenate([[0.5 / np.sqrt(np.pi)], x[8:]]))
        return expt_pcs - lpcs(nxyz, x[:3], ranks, ilm, x[3:8])

    # Sum of squared residuals
    def sum_res_sq(x: np.ndarray) -> float:
        return float(np.sum(vec_res_sq(x)))

    # Initial guess for the parameter vector
    x0 = np.concatenate([mguess, 0.1 * np.ones(5), np.zeros(n_mvars)])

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

    # Run the fitting to the multipole model
    # DIV: 219f7d08af97d614a3c4ac
    result = minimize(sum_res_sq, x0, method='BFGS', jac='3-point', options=options)
    p = result.x

    # Get metal coordinates
    mxyz = p[:3]

    # Get susceptibility
    chi = np.array([[p[3], p[4], p[5]], [p[4], p[6], p[7]], [p[5], p[7], -p[3] - p[6]]])

    # Get multipoles
    Ilm = multipack(ranks, np.concatenate([[0.5 / np.sqrt(np.pi)], p[8:]]))

    # Get the predicted PCS values
    pred_pcs = lpcs(nxyz, p[:3], ranks, Ilm, p[3:8])

    # If necessary, compute the statistics
    # DIV: 5da934a465ab08398358a6
    s_mxyz: np.ndarray | None = None
    s_chi: np.ndarray | None = None
    s_Ilm: list | None = None
    if compute_stats:
        # Compute Jacobian at the optimal point
        jac, _ = jacobianest(vec_res, p)

        # Get the Studentized residual
        sdr = np.sqrt(sum_res_sq(p) / (expt_pcs.size - n_mvars - 8))

        # Get the standard deviations
        sp = np.sqrt(np.diag((sdr**2) * np.linalg.inv(jac.T @ jac)))

        # Get metal SD
        s_mxyz = sp[:3]

        # Get susceptibility SD
        s_chi = np.array(
            [[sp[3], sp[4], sp[5]], [sp[4], sp[6], sp[7]], [sp[5], sp[7], np.sqrt(sp[3] ** 2 + sp[6] ** 2)]]
        )

        # Get multipole SD
        s_Ilm = multipack(ranks, np.concatenate([[0.0], sp[8:]]))

    return mxyz, chi, Ilm, pred_pcs, s_mxyz, s_chi, s_Ilm


def _grumble(nxyz: np.ndarray, expt_pcs: np.ndarray, ranks: np.ndarray | list, mguess: np.ndarray) -> None:
    """Consistency enforcement for ilpcs."""
    nxyz = np.asarray(nxyz)
    if (not np.isrealobj(nxyz)) or (nxyz.ndim != 2) or (nxyz.shape[1] != 3):
        raise ValueError('nxyz must be an Nx3 array of atomic coordinates.')
    expt_pcs = np.asarray(expt_pcs)
    if (not np.isrealobj(expt_pcs)) or (expt_pcs.ndim > 1 and expt_pcs.shape[1] != 1):
        raise ValueError('pcs_vals parameter should be a real column vector.')
    if nxyz.shape[0] != expt_pcs.size:
        raise ValueError('the number of rows in nxyz and pcs_vals arguments must be the same.')
    mguess = np.asarray(mguess).ravel()
    if (not np.isrealobj(mguess)) or (mguess.size != 3):
        raise ValueError('mxyz parameter should be a real row vector with three elements.')
    ranks_arr = np.asarray(ranks).ravel()
    if (
        (not np.issubdtype(ranks_arr.dtype, np.number))
        or (not np.isrealobj(ranks_arr))
        or (ranks_arr.size == 0)
        or np.any(ranks_arr % 1 != 0)
        or (len(np.unique(ranks_arr)) != len(ranks_arr))
        or np.any(ranks_arr < 0)
        or (ranks_arr[0] != 0)
    ):
        raise ValueError('ranks must be a row of unique non-negative integers starting with 0.')
