"""
Converts directional cosine matrix into Euler angles,
ZYZ active convention (rotating the object rather than the axes).

Syntax:

    alpha, beta, gamma = dcm2euler(dcm)

                    OR

    angles = dcm2euler(dcm)

Parameters:

    dcm                - directional cosine matrix (3x3 ndarray)

Outputs:

    angles             - a 1D array of Euler angles in ZYZ active
                         convention, ordered as [alpha, beta, gamma],
                         in radians

Note: the problem of recovering Euler angles from a DCM is, in
      general, ill-posed. This function is a product of consi-
      derable work, it has passed rigorous testing: it either
      returns a correct answer or gives an informative error.

Note: the angles returned are those of the proper rotation that
      is nearest to the input in the Frobenius norm; that rota-
      tion is found in closed form through the dominant eigen-
      vector of the Davenport matrix (I.Y. Bar-Itzhack, J. Gui-
      dance Control Dyn. 23 (2000) 1085), and the angles are
      extracted from the corresponding quaternion.

Translated from dcm2euler.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dcm2euler.m

"""

from __future__ import annotations

import warnings
import numpy as np

from spintropy import add_citation, euler2dcm, isnumeric, qter2euler
from spintropy import mmod


@add_citation('BarItzhack2000', 'Nearest rotation from Davenport matrix eigenvector')
def dcm2euler(dcm: np.ndarray) -> np.ndarray:
    """Converts directional cosine matrix into Euler angles (ZYZ
    active convention). Returns a 1D array [alpha, beta, gamma]."""

    # Check consistency
    _grumble(dcm)

    # Build the Davenport matrix
    K = np.array(
        [
            [
                dcm[0, 0] + dcm[1, 1] + dcm[2, 2],
                dcm[2, 1] - dcm[1, 2],
                dcm[0, 2] - dcm[2, 0],
                dcm[1, 0] - dcm[0, 1],
            ],
            [
                dcm[2, 1] - dcm[1, 2],
                dcm[0, 0] - dcm[1, 1] - dcm[2, 2],
                dcm[0, 1] + dcm[1, 0],
                dcm[0, 2] + dcm[2, 0],
            ],
            [
                dcm[0, 2] - dcm[2, 0],
                dcm[0, 1] + dcm[1, 0],
                dcm[1, 1] - dcm[0, 0] - dcm[2, 2],
                dcm[1, 2] + dcm[2, 1],
            ],
            [
                dcm[1, 0] - dcm[0, 1],
                dcm[0, 2] + dcm[2, 0],
                dcm[1, 2] + dcm[2, 1],
                dcm[2, 2] - dcm[0, 0] - dcm[1, 1],
            ],
        ]
    )

    # Get the quaternion of the nearest rotation
    evals, evecs = np.linalg.eigh(K)
    best = int(np.argmax(evals))
    q = {
        'u': float(evecs[0, best]),
        'i': float(evecs[1, best]),
        'j': float(evecs[2, best]),
        'k': float(evecs[3, best]),
    }

    # Extract the Euler angles
    alpha, beta, gamma = qter2euler(q)

    # Wrap alpha and gamma into [0, 2*pi]
    alpha = mmod(alpha, 2 * np.pi)
    gamma = mmod(gamma, 2 * np.pi)

    # Make sure the result is good enough and bomb out if not
    if np.linalg.norm(dcm - euler2dcm(alpha, beta, gamma), ord=1) > 1e-2:
        print(dcm)
        print(euler2dcm(alpha, beta, gamma))
        raise RuntimeError('DCM to Euler conversion failed.')

    # Return as a 1D array [alpha, beta, gamma]
    angles = np.array([alpha, beta, gamma])
    return angles


def _grumble(dcm: np.ndarray) -> None:
    """Input validation for dcm2euler."""
    if not isinstance(dcm, np.ndarray) or not isnumeric(dcm) or not np.isrealobj(dcm) or dcm.shape != (3, 3):
        raise ValueError('DCM must be a real 3x3 matrix.')
    if not np.all(np.isfinite(dcm)):
        raise ValueError('DCM must not contain NaN or Inf elements.')
    if np.linalg.norm(dcm.T @ dcm - np.eye(3), ord=1) > 1e-6:
        warnings.warn('DCM is not orthogonal to 1e-6 tolerance - conversion accuracy not guaranteed.')
    if np.linalg.norm(dcm.T @ dcm - np.eye(3), ord=1) > 1e-2:
        raise ValueError('DCM is not orthogonal to 1e-2 tolerance, cannot proceed with conversion.')
    if abs(np.linalg.det(dcm) - 1) > 1e-6:
        warnings.warn('DCM determinant is not unit to 1e-6 tolerance - conversion accuracy not guaranteed.')
    if abs(np.linalg.det(dcm) - 1) > 1e-2:
        raise ValueError('DCM determinant is not unit to 1e-2 tolerance, cannot proceed with conversion.')
