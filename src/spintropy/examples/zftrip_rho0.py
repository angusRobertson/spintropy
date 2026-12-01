"""
A zero-field triplet initial condition, rotated into the current powder
grid orientation, as a picklable callable.

The esr_solids examples bind the leading arguments with functools.partial
and hand the result to parameters['rho0']:

    parameters['rho0'] = partial(zftrip_rho0, spin_system, ZFS,
                                 [0.56, 0.31, 0.13], Z, sys['magnet'])

which leaves a callable of the three Euler angles -- the shape powder
calls it with. Binding one argument fewer leaves a callable of
(B, alp, bet, gam), which is the shape fieldsweep calls it with, so the
same adapter serves both.

Syntax:

    rho0 = zftrip_rho0(spin_system, ZFS, pops, Z, B, alp, bet, gam)

Parameters:

    spin_system - spin system object

    ZFS         - zero-field splitting tensor
                  in the molecular frame, 3x3
                  matrix, Hz

    pops        - populations of the three
                  triplet sublevels

    Z           - Zeeman interaction tensor
                  in the molecular frame, 3x3
                  matrix, Hz/Tesla

    B           - magnet field, Tesla

    alp,bet,    - Euler angles taking the mo-
    gam           lecular frame into the cur-
                  rent grid orientation, ra-
                  dians

Outputs:

    rho0        - initial state vector

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy.kernel.conventions.transforms.euler2dcm import euler2dcm
from spintropy.kernel.states.zftrip import zftrip


def zftrip_rho0(
    spin_system: dict,
    ZFS: np.ndarray,
    pops: np.ndarray | list,
    Z: np.ndarray,
    B: float,
    alp: float,
    bet: float,
    gam: float,
) -> np.ndarray:
    """
    zftrip with both tensors rotated into the current grid orientation.

    Parameters
    ----------
    spin_system : dict
        Spin system object.

    ZFS : np.ndarray
        Zero-field splitting tensor in the molecular frame, 3x3, Hz.

    pops : np.ndarray or list
        Populations of the three triplet sublevels.

    Z : np.ndarray
        Zeeman interaction tensor in the molecular frame, 3x3, Hz/Tesla.

    B : float
        Magnet field in Tesla.

    alp, bet, gam : float
        Euler angles taking the molecular frame into the current
        grid orientation, in radians.

    Returns
    -------
    rho0 : np.ndarray
        Initial state vector.
    """

    # Direction cosine matrix of the current orientation
    dcm = euler2dcm(alp, bet, gam)

    # Both tensors rotate with the molecule
    return zftrip(spin_system, dcm @ ZFS @ dcm.T, pops, dcm @ Z @ dcm.T, B, 0)
