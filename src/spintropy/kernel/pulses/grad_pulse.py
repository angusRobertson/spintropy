"""
Emulates the effect of a gradient pulse on the sample average density
matrix using Edwards formalism. It is assumed that the effect of dif-
fusion is negligible, that the gradient is linear, and that it is an-
tisymmetric about the middle of the sample.

Syntax:

    rho = grad_pulse(spin_system, L, rho, g_amp, s_len, g_dur, s_fac)

Parameters:

    rho     - spin system state vector

    L       - system Liouvillian

    g_amp   - gradient amplitude, Gauss/cm

    s_len   - sample length, cm

    g_dur   - gradient pulse duration, seconds

    s_fac   - gradient shape factor, use 1 for
              square gradient pulses

Outputs:

    rho - spin system state vector, integrated over
          the spatial coordinate

Note: the function integrates over sample coordinates - subsequent gra-
      dient pulses would not refocus the magnetization that it has de-
      focused. To simulate a gradient sandwich, use grad_sandw func-
      tion. More information on the subject is available in Luke's pa-
      per (http://dx.doi.org/10.1016/j.jmr.2014.01.011).

Note: this function is OK for standalone crusher gradients; for more
      sophisticated gradient work, use the imaging context.

Translated from grad_pulse.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grad_pulse.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation, report, cheap_norm, carrier, evolution


@add_citation('Edwards2014a', 'Auxiliary matrix pulsed field gradients')
def grad_pulse(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    g_amp: int | float | np.integer | np.floating,
    s_len: int | float | np.integer | np.floating,
    g_dur: int | float | np.integer | np.floating,
    s_fac: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix:
    """Emulates a gradient pulse effect using Edwards formalism."""

    # Check consistency
    _grumble(spin_system, L, rho, g_amp, s_len, g_dur, s_fac)

    # Inform the user
    report(spin_system, 'computing the effect of a gradient pulse...')

    # Get effective gradient operator (WARNING: shifts are ignored)
    G = 1e-4 * s_fac * g_amp * s_len * g_dur * carrier(spin_system, 'all') / spin_system['inter']['magnet']

    # Check approximation applicability
    if cheap_norm(L @ G - G @ L) > 1e-6:
        raise ValueError('the Liouvillian does not commute with the gradient operator.')

    # Run background Liouvillian evolution
    rho = evolution(spin_system, L, None, rho, g_dur, 1, 'final')

    # Account for rescaling of sample integral into [0,1]
    rho = evolution(spin_system, G, None, rho, -0.5, 1, 'final')

    # Compute sample integral using auxiliary matrix method
    n = G.shape[0]
    if sps.issparse(G):
        zero_block = sps.csc_matrix(G.shape, dtype=G.dtype)
        eye_block = 1j * sps.eye(n, format='csc', dtype=G.dtype)
        aux_mat = sps.bmat([[zero_block, eye_block], [zero_block, G]], format='csc')
    else:
        zero_block = np.zeros_like(G)
        eye_block = 1j * np.eye(n, dtype=G.dtype)
        aux_mat = np.block([[zero_block, eye_block], [zero_block, G]])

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

    # Inform the user
    report(spin_system, 'gradient propagation done.')

    return rho


def _grumble(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    g_amp: int | float | np.integer | np.floating,
    s_len: int | float | np.integer | np.floating,
    g_dur: int | float | np.integer | np.floating,
    s_fac: int | float | np.integer | np.floating,
) -> None:
    """Input validation for grad_pulse."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only applicable in Liouville space.')

    for name, val in [('L', L), ('rho', rho), ('g_amp', g_amp), ('s_len', s_len), ('g_dur', g_dur), ('s_fac', s_fac)]:
        if not (np.isscalar(val) or hasattr(val, 'shape')):
            raise ValueError('all arguments apart from spin_system must be numeric.')

    if not np.isscalar(g_amp) or not np.isreal(g_amp):
        raise ValueError('g_amp must be a real scalar.')

    if not np.isscalar(s_len) or not np.isreal(s_len) or s_len <= 0:
        raise ValueError('s_len must be a positive real number.')

    if not np.isscalar(g_dur) or not np.isreal(g_dur) or g_dur < 0:
        raise ValueError('g_dur must be a real non-negative scalar.')

    if not np.isscalar(s_fac) or not np.isreal(s_fac) or s_fac < 0:
        raise ValueError('s_fac must be a real non-negative scalar.')
