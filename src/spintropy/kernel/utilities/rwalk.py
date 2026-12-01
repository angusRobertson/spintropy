"""
Random walk on SO(3), isotropic rotational diffusion. Syntax:

    eulers = rwalk(npts, tau_c, dt)

Parameters:

    npts   - number of points in the trajectory

    tau_c  - isotropic rotational correlation
             time, seconds

    dt     - inter-point spacing, seconds

Outputs:

    eulers - npts x 3 array of Euler angles for
             each trajectory point, radians

Note: the angles are NOT increments relative to the previous
      points, they are angles relative to the starting point
      of the trajectory.

Translated from rwalk.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rwalk.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from spintropy import dcm2euler, parfor


def _rwalk_algorithm(n, DCM):
    """One trajectory point, the body of the parallel loop over the points."""

    # Euler angles of this direction cosine matrix
    return dcm2euler(DCM[:, :, n])


def rwalk(
    npts: int, tau_c: int | float | np.integer | np.floating, dt: int | float | np.integer | np.floating
) -> np.ndarray:
    """Random walk on SO(3) for isotropic rotational diffusion.

    Parameters
    ----------
    npts : int
        Number of points in the trajectory.
    tau_c : float
        Isotropic rotational correlation time, seconds.
    dt : float
        Inter-point spacing, seconds.

    Returns
    -------
    numpy.ndarray
        An (npts, 3) array of Euler angles [alpha, beta, gamma]
        for each trajectory point, in radians.
    """

    # Check consistency
    _grumble(npts, tau_c, dt)

    # Random unit jump sequence
    jump_angles = np.random.randn(npts, 3) / np.sqrt(3)

    # Time step and diffusion coefficient
    jump_angles = np.sqrt(dt / tau_c) * jump_angles

    # Require jump angles to be small, refusing only when every column mean
    # (the overall mean, for a single row) is over the limit
    mean_jumps = np.mean(np.abs(jump_angles), axis=0 if npts > 1 else None)
    if np.all(mean_jumps > (np.pi / 32)):
        raise ValueError('jump angles must be small, reduce your dt.')

    # Compute DCM trajectory
    DCM = np.zeros((3, 3, npts))
    DCM[:, :, 0] = np.eye(3)
    for n in range(1, npts):
        R = (
            np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0]], dtype=float) * jump_angles[n, 0]
            + np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=float) * jump_angles[n, 1]
            + np.array([[0, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float) * jump_angles[n, 2]
        )
        DCM[:, :, n] = sla.expm(R) @ DCM[:, :, n - 1]

    # Compute Euler angle trajectory
    eulers = np.asarray(parfor(_rwalk_algorithm, range(npts), (DCM,)))

    return eulers


def _grumble(
    npts: int, tau_c: int | float | np.integer | np.floating, dt: int | float | np.integer | np.floating
) -> None:
    """Consistency enforcement for rwalk inputs."""

    if not isinstance(npts, (int, np.integer)) or npts < 1:
        raise ValueError('npts must be a positive real integer.')
    if not isinstance(tau_c, (int, float, np.integer, np.floating)) or not np.isreal(tau_c) or tau_c <= 0:
        raise ValueError('tau_c must be a positive real number.')
    if not isinstance(dt, (int, float, np.integer, np.floating)) or not np.isreal(dt) or dt <= 0:
        raise ValueError('dt must be a positive real number.')
