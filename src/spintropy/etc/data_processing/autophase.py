"""
Chebyshev phase corrector for 1D NMR spectra. Views the
phase profile across the spectral window as a slowly va-
rying function and approximates it with a linear combi-
nation of low-order Chebyshev polynomials. Syntax:

    spec, cheb_coeffs = autophase(spec, guess)

Parameters:

     spec - 1D NMR spectrum, a complex vector

    guess - initial guess for the Chebyshev polynomi-
            al coefficients, radians. [phi, 0, 0] is a
            good start, where phi is the zero-order
            phase correction guess.

Outputs:

           spec - phased NMR spectrum, a 1D array

    cheb_coeffs - Chebyshev polynomial coefficients of the
                  phase profile across the spectrum with
                  the window treated as a [-1,1] interval

Translated from autophase.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=autophase.m

"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _grumble(spec: np.ndarray, guess: np.ndarray) -> None:
    """Consistency enforcement."""
    if (
        not isinstance(spec, np.ndarray)
        or spec.ndim != 1
        or not np.all(np.isfinite(spec))
        or spec.size < 2
        or np.std(spec, ddof=1) == 0
    ):
        raise ValueError('spec must be a finite vector with a non-zero standard deviation.')
    if (
        not isinstance(guess, np.ndarray)
        or not np.isrealobj(guess)
        or guess.ndim != 1
        or guess.size < 2
        or not np.all(np.isfinite(guess))
    ):
        raise ValueError('guess must be a finite real row vector with at least two elements.')


def _apply_phases(spec: np.ndarray, phis: np.ndarray) -> np.ndarray:
    """Chebyshev phase profile applicator."""
    n_pts = spec.size
    n_phis = phis.size

    # Get Chebyshev polynomials
    cheb = np.ones((n_phis, n_pts))
    if n_phis >= 2:
        cheb[1, :] = np.linspace(-1, 1, n_pts)
    for k in range(2, n_phis):
        cheb[k, :] = 2 * cheb[1, :] * cheb[k - 1, :] - cheb[k - 2, :]

    # Get phase multipliers
    phi_mults = np.exp(1j * (phis @ cheb))

    # Apply phase multipliers
    return phi_mults.ravel() * spec.ravel()


def _objective(spec: np.ndarray, phis: np.ndarray) -> float:
    """Objective function: move the 4-norm from imag to real."""
    spec_phased = _apply_phases(spec, phis)
    return np.linalg.norm(np.imag(spec_phased), ord=4) - np.linalg.norm(np.real(spec_phased), ord=4)


def autophase(spec: np.ndarray, guess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev phase corrector for 1D NMR spectra. Views the
    phase profile across the spectral window as a slowly varying
    function and approximates it with a linear combination of
    low-order Chebyshev polynomials.

    Parameters
    ----------
    spec : np.ndarray
        1D NMR spectrum, a complex vector.
    guess : np.ndarray
        Initial guess for the Chebyshev polynomial coefficients, radians.
        ``[phi, 0, 0]`` is a good start, where ``phi`` is the zero-order
        phase correction guess.

    Returns
    -------
    spec : np.ndarray
        Phased NMR spectrum, a column vector.
    cheb_coeffs : np.ndarray
        Chebyshev polynomial coefficients of the phase profile across
        the spectrum with the window treated as a [-1, 1] interval.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    https://spindynamics.org/wiki/index.php?title=autophase.m
    """
    # Check consistency
    _grumble(spec, guess)

    # Scale the spectrum by its standard deviation
    scaling_factor = np.std(spec, ddof=1)
    spec_scaled = spec / scaling_factor

    # Shift the 4-norm from imaginary to real as much as possible
    result = minimize(
        lambda x: _objective(spec_scaled, x),
        guess,
        method='BFGS',
        jac='3-point',
        options={'gtol': 1e-12, 'xrtol': 1e-12, 'maxiter': 100000},
    )
    cheb_coeffs = result.x

    # Apply the correction
    spec_out = _apply_phases(spec_scaled, cheb_coeffs)

    # Undo spectrum scaling
    spec_out = scaling_factor * spec_out

    return spec_out, cheb_coeffs
