"""
Computes axiality and rhombicity of a symmetric 3x3 interaction
tensor from the corresponding matrix. Syntax:

    iso, ax, rh, eigvals = mat2axrh(M)

Parameters:

    M       - a real symmetric 3x3 matrix

Outputs:

    iso     - isotropic part of the interaction, defined as
              (xx+yy+zz)/3 in terms of eigenvalues

    ax      - interaction axiality, defined as 2*zz-(xx+yy)
              in terms of eigenvalues

    rh      - interaction rhombicity, defined as (yy-xx) in
              terms of eigenvalues

    eigvals - interaction tensor eigenvalues in Mehring order

Note: eigenvalues [xx yy zz] are sorted in Mehring order, that
      is xx <= yy <= zz

Note: Euler angles are not returned because the transformation
      in question is ill-defined

Note: earlier versions of this function returned ax=zz-(xx+yy)/2
      and rh=xx-yy; the present definitions (ax doubled, rh nega-
      ted) match the convention of axrh2mat, meaning that with
      iso, ax, rh, _ = mat2axrh(M), the call axrh2mat(iso, ax, rh, ...)
      reproduces the eigenvalues of M

Translated from mat2axrh.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mat2axrh.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def mat2axrh(M: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Computes axiality and rhombicity of a symmetric 3x3 interaction tensor."""

    # Check consistency
    _grumble(M)

    # Get the eigenvalues
    eigvals = np.linalg.eigvalsh(M)

    # Put eigenvalues in Mehring order (ascending)
    eigvals = np.sort(eigvals)

    # Get the interaction parameters
    ax = 2 * eigvals[2] - (eigvals[0] + eigvals[1])
    rh = eigvals[1] - eigvals[0]
    iso = np.mean(eigvals)

    return iso, ax, rh, eigvals


def _grumble(M: np.ndarray) -> None:
    """Input validation for mat2axrh."""
    if not isinstance(M, np.ndarray) or not isnumeric(M):
        raise ValueError('the input must be a real symmetric 3x3 matrix.')
    if not np.isrealobj(M):
        raise ValueError('the input must be a real symmetric 3x3 matrix.')
    if M.ndim != 2 or M.shape[0] != 3 or M.shape[1] != 3:
        raise ValueError('the input must be a real symmetric 3x3 matrix.')
    if not np.array_equal(M, M.T):
        raise ValueError('the input must be a real symmetric 3x3 matrix.')
