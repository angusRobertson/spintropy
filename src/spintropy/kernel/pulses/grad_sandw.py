"""
Emulates the effect of a gradient sandwich on the sample average density
matrix using Edwards formalism. It is assumed that the effect of diffusi-
on is negligible, that the gradients are linear, and that they are anti-
symmetric about the middle of the sample.

Syntax:

    rho = grad_sandw(spin_system, L, rho, P, g_amps, s_len, g_durs, s_facs)

Parameters:

    rho       - spin system state vector

    L         - system Liouvillian

    P         - total propagator for all events happening
                between the two gradients

    g_amps    - array of length 2 containing the amplitudes of
                the two gradients, Gauss/cm

    s_len     - sample length, cm

    g_durs    - array of length 2 containing the durations of
                the two gradients, seconds

    s_facs    - shape factors of the two gradients, use
                [1, 1] for square gradient pulses

Outputs:

    rho - spin system state vector, integrated over
          the spatial coordinate

Note: the function integrates over sample coordinates - subsequent gra-
      dient pulses would not refocus the magnetization that it has left
      defocused. More information on the subject is available in Luke's
      paper (http://dx.doi.org/10.1016/j.jmr.2014.01.011).

Note: this function is OK for standalone gradient pairs; for more
      sophisticated gradient work, use the imaging context.

Translated from grad_sandw.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grad_sandw.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation, report, cheap_norm, carrier, evolution


@add_citation('Edwards2014a', 'Auxiliary matrix pulsed field gradients')
def grad_sandw(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    P: np.ndarray | sps.spmatrix,
    g_amps: np.ndarray,
    s_len: int | float | np.integer | np.floating,
    g_durs: np.ndarray,
    s_facs: np.ndarray,
) -> np.ndarray | sps.spmatrix:
    """Emulates a gradient sandwich effect using Edwards formalism."""

    # Check consistency
    _grumble(spin_system, L, rho, P, g_amps, s_len, g_durs, s_facs)

    # Inform the user
    report(spin_system, 'computing the effect of a gradient sandwich...')

    # Get effective gradient operators (WARNING: shifts are ignored)
    R = carrier(spin_system, 'all') / spin_system['inter']['magnet']
    G1 = 1e-4 * s_facs[0] * g_amps[0] * s_len * g_durs[0] * R
    G2 = 1e-4 * s_facs[1] * g_amps[1] * s_len * g_durs[1] * R

    # Check approximation applicability
    if cheap_norm(L @ G1 - G1 @ L) > 1e-6 or cheap_norm(L @ G2 - G2 @ L) > 1e-6:
        raise ValueError('the Liouvillian does not commute with gradient operators.')

    # Run background Liouvillian evolution during first gradient
    rho = evolution(spin_system, L, None, rho, g_durs[0], 1, 'final')

    # Account for rescaling of sample integral into [0,1]
    rho = evolution(spin_system, G1, None, rho, -0.5, 1, 'final')

    # Evolution under the gradient pulses and P
    n = G1.shape[0]
    if sps.issparse(G1):
        zero_block = sps.csc_matrix(G1.shape, dtype=complex)
        aux_mat = sps.bmat([[-G2, 1j * P], [zero_block, G1]], format='csc')
    else:
        zero_block = np.zeros_like(G1)
        aux_mat = np.block([[-G2, 1j * P], [zero_block, G1]])

    # A sparse state keeps its sparsity in the auxiliary state
    if sps.issparse(rho):
        zero_rho = sps.csc_matrix(rho.shape, dtype=rho.dtype)
        aux_rho = sps.vstack([zero_rho, rho], format='csc')
    else:
        zero_rho = np.zeros_like(rho)
        aux_rho = np.concatenate([zero_rho, rho], axis=0)
    aux_rho = evolution(spin_system, aux_mat, None, aux_rho, 1.0, 1, 'final')

    # Map back into the state vector space
    rho = aux_rho[:n, :]

    # Undo the evolution overshoot
    rho = evolution(spin_system, G2, None, rho, 0.5, 1, 'final')

    # Run background Liouvillian evolution during second gradient
    rho = evolution(spin_system, L, None, rho, g_durs[1], 1, 'final')

    return rho


def _grumble(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    P: np.ndarray | sps.spmatrix,
    g_amps: np.ndarray,
    s_len: int | float | np.integer | np.floating,
    g_durs: np.ndarray,
    s_facs: np.ndarray,
) -> None:
    """Input validation for grad_sandw."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only applicable in Liouville space.')

    for name, val in [
        ('L', L),
        ('rho', rho),
        ('P', P),
        ('g_amps', g_amps),
        ('s_len', s_len),
        ('g_durs', g_durs),
        ('s_facs', s_facs),
    ]:
        if not (np.isscalar(val) or hasattr(val, '__len__') or hasattr(val, 'shape')):
            raise ValueError('all arguments apart from spin_system must be numeric.')

    g_amps = np.asarray(g_amps)
    if not np.isrealobj(g_amps) or g_amps.size != 2:
        raise ValueError('g_amps vector must have two real elements.')

    if not np.isscalar(s_len) or not np.isreal(s_len) or s_len <= 0:
        raise ValueError('s_len must be a positive real number.')

    g_durs = np.asarray(g_durs)
    if not np.isrealobj(g_durs) or g_durs.size != 2 or np.any(g_durs < 0):
        raise ValueError('g_durs vector must have two real non-negative elements.')

    s_facs = np.asarray(s_facs)
    if not np.isrealobj(s_facs) or s_facs.size != 2 or np.any(s_facs < 0):
        raise ValueError('s_facs vector must have two real non-negative elements.')
