"""
Runs a least squares fitting procedure on top of Equation 10 from
http://dx.doi.org/10.1039/c4cp03106g to extract the rank 2 com-
ponent of the susceptibility tensor from DFT hyperfine coupling
tensors and experimentally observed pseudocontact shifts. Syntax:

    chi, err = pcs2chi(hfcs, shifts, isotopes)

Parameters:

    hfcs     - list of 3x3 hyperfine coupling tensors
               in Gauss

    shifts   - vector of the observed pseudocontact shifts,
               excluding the diamagnetic contribution, ppm

    isotopes - list of character strings specifying
               isotopes that exhibit each of the chemical
               shifts supplied, for example ['1H', '13C']

Outputs:

    chi      - the fitted anisotropic part of the magnetic
               susceptibility tensor, cubic Angstroms

    err      - least squares error

Note: Gauss units are used for hyperfine couplings because they
      do not depend on the electron g-tensor.

Note: hyperfine tensors must be normalised per unpaired electron,
      i.e. supplied in the convention where they enter the spin
      Hamiltonian as S*A*I; this is what gparse returns

Translated from pcs2chi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pcs2chi.m

"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from spintropy import add_citation, hfc2pcs


@add_citation('Charnock2014', 'Pseudocontact shift partial differential equation')
def pcs2chi(hfcs: list[np.ndarray], shifts: np.ndarray, isotopes: list[str]) -> tuple[np.ndarray, float]:
    """Fits susceptibility tensor to PCS data using HFC tensors.

    Parameters
    ----------
    hfcs : list of np.ndarray
        List of 3x3 hyperfine coupling tensors in Gauss.
    shifts : np.ndarray
        Vector of observed pseudocontact shifts in ppm.
    isotopes : list of str
        List of isotope strings, e.g. ['1H', '13C'].

    Returns
    -------
    chi : np.ndarray
        Fitted anisotropic susceptibility tensor (3x3), cubic Angstroms.
    err : float
        Least squares error.
    """

    # Check consistency
    _grumble(hfcs, shifts, isotopes)

    shifts = np.asarray(shifts, dtype=float).ravel()

    # Least squares error function
    def lsq_err(x: np.ndarray) -> float:
        chi_trial = np.array([[x[0], x[1], x[2]], [x[1], x[3], x[4]], [x[2], x[4], -x[0] - x[3]]])
        err = 0.0
        for n in range(len(hfcs)):
            shift_theo, _ = hfc2pcs(hfcs[n], chi_trial, isotopes[n])
            err += (shifts[n] - shift_theo) ** 2
        return err

    # Set the initial guess
    guess = np.zeros(5)

    # Run the optimisation
    result = minimize(lsq_err, guess, method='BFGS', options={'disp': True, 'maxiter': 100})

    # Form the answer
    p = result.x
    chi = np.array([[p[0], p[1], p[2]], [p[1], p[3], p[4]], [p[2], p[4], -p[0] - p[3]]])
    err = float(result.fun)

    return chi, err


def _grumble(hfcs: list[np.ndarray], shifts: np.ndarray, isotopes: list[str]) -> None:
    """Consistency enforcement for pcs2chi."""
    if not isinstance(hfcs, list):
        raise ValueError('hfcs must be a list of matrices.')
    for n, h in enumerate(hfcs):
        h = np.asarray(h)
        if (not np.isrealobj(h)) or (h.shape != (3, 3)):
            raise ValueError('all elements of hfcs list must be real symmetric 3x3 matrices.')
        if not np.allclose(h, h.T):
            raise ValueError('all elements of hfcs list must be real symmetric 3x3 matrices.')
    if len(hfcs) != np.size(shifts):
        raise ValueError('hfcs and shifts arrays must have the same number of elements.')
    shifts = np.asarray(shifts)
    if not np.isrealobj(shifts):
        raise ValueError('shifts must be a vector of real numbers.')
    if not isinstance(isotopes, list):
        raise ValueError('isotopes must be a list of strings.')
    if len(hfcs) != len(isotopes):
        raise ValueError('hfcs and isotopes arrays must have the same number of elements.')
    for iso in isotopes:
        if not isinstance(iso, str):
            raise ValueError('all elements of the isotopes list must be strings.')
