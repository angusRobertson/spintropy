"""
Common basis sets for the expansion of pulse waveforms. Returns the wave-
form basis functions as columns of a matrix. Syntax:

          basis_waves = wave_basis(basis_type, n_func, n_points)

Parameters:

    basis_type     - may be set to 'sine_waves', 'cosine_waves',
                     and 'legendre'. The sine and the cosine op-
                     tions return the corresponding functions in
                     the [-pi,pi] interval, legendre option re-
                     turns legendre polynomials in the [-1,1] in-
                     terval.

    n_func         - the number of functions to return (integer
                     frequencies starting from zero in the case
                     of cosines, integer frequencies starting
                     from 1 in the case of sines, legendre poly-
                     nomial ranks in the case of legendre func-
                     tion basis set.

    n_points       - number of discretization points.

Outputs:

    basis_waves    - a matrix with the basis waves in columns

Note: because the resulting waveforms are discretised, they are not pre-
      cisely orthogonal under the standard scalar multiplication. An ex-
      tra orthogonalisation step is therefore applied to make them ortho-
      gonal as vectors. As a result, some functions may be upside-down.

Translated from wave_basis.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=wave_basis.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
from scipy.special import legendre


def wave_basis(basis_type: str, n_func: int, n_points: int) -> np.ndarray:
    """Returns common waveform basis functions as columns of a matrix."""

    # Check consistency
    _grumble(basis_type, n_func, n_points)

    # Whole-number floats pass validation and must size arrays and loops as integers
    n_func = int(n_func)
    n_points = int(n_points)

    # Preallocate the array
    basis_waves = np.zeros((n_func, n_points))

    # Generate the functions
    if basis_type == 'sine_waves':
        # Fill the array
        for n in range(n_func):
            basis_waves[n, :] = np.sin((n + 1) * np.linspace(-np.pi, np.pi, n_points))

    elif basis_type == 'cosine_waves':
        # Fill the array
        for n in range(n_func):
            basis_waves[n, :] = np.cos(n * np.linspace(-np.pi, np.pi, n_points))

    elif basis_type == 'legendre':
        # Fill the array
        x = np.linspace(-1, 1, n_points)
        for n in range(n_func):
            Pn = legendre(n)
            basis_waves[n, :] = Pn(x)
            nrm = np.linalg.norm(basis_waves[n, :], 2)
            if nrm > 0:
                basis_waves[n, :] = basis_waves[n, :] / nrm

    else:
        # Complain and bomb out
        raise ValueError('unrecognized basis function type.')

    # Orthogonalize the array
    basis_waves = sla.orth(basis_waves.T)

    # Check outgoing dimension
    if basis_waves.shape[1] != n_func:
        raise ValueError('basis is linearly dependent, reduce n_func.')

    return basis_waves


def _grumble(basis_type: str, n_func: int, n_points: int) -> None:
    """Input validation for wave_basis."""
    if not isinstance(basis_type, str):
        raise ValueError('basis_type parameter must be a character string.')
    if not np.isscalar(n_func) or not np.isreal(n_func) or n_func < 1 or n_func != int(n_func):
        raise ValueError('n_func parameter must be a positive real integer greater than 1.')
    if not np.isscalar(n_points) or not np.isreal(n_points) or n_points < 1 or n_points != int(n_points):
        raise ValueError('n_points parameter must be a positive real integer greater than 1.')


# Self-esteem is the reputation we acquire with ourselves.
#
# Nathaniel Branden
