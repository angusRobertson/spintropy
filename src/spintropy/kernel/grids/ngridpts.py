"""
Estimates the minimum number of spatial grid points necessary to
have a valid treatment of gradient driven experiments with explicit
digitization of spatial dimensions. Syntax:

    n = ngridpts(grad_amps, grad_durs, isotope, max_coh_order, sample_size)

Parameters:

    grad_amps     - a 1D array of all gradient amplitudes
                    in the sequence, T/m

    grad_durs     - a 1D array of all gradient durations
                    in the sequence, s

    isotope       - the highest magnetogyric ratio isotope in
                    the spin system, e.g. '1H'

    max_coh_order - maximum order of coherence (either positive
                    or negative) expected during the experiment
                    being simulated

    sample_size   - spatial extent of the sample, m

Outputs:

    n - the minimum recommended number of discretisation points

Note: the function returns the minimum number of points, it may
      in practice be necessary to have several times the number,
      depending on your accuracy requirements.

Translated from ngridpts.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ngridpts.m

"""

from __future__ import annotations

import numpy as np

from spintropy import spin


def ngridpts(
    grad_amps: np.ndarray,
    grad_durs: np.ndarray,
    isotope: str,
    max_coh_order: int,
    sample_size: int | float | np.integer | np.floating,
) -> int:
    """Estimates minimum number of spatial grid points for gradient experiments.

    Parameters
    ----------
    grad_amps : numpy.ndarray
        1D array of gradient amplitudes, T/m.
    grad_durs : numpy.ndarray
        1D array of gradient durations, s.
    isotope : str
        Isotope name, e.g. '1H'.
    max_coh_order : int
        Maximum coherence order expected.
    sample_size : float
        Spatial extent of the sample, m.

    Returns
    -------
    int
        Minimum recommended number of discretisation points.
    """

    # Check consistency
    _grumble(grad_amps, grad_durs, isotope, max_coh_order, sample_size)

    # Compute the worst-case total effective gradient
    worst_case_grad = np.sum(np.abs(np.asarray(grad_amps) * np.asarray(grad_durs)))

    # Compute the spatial frequency of the worst-case spiral
    _, gamma, _ = spin(isotope)
    worst_case_freq = abs(max_coh_order * gamma * worst_case_grad)

    # Determine the minimum number of points required
    n = int(np.ceil(worst_case_freq * sample_size / np.pi))

    return n


def _grumble(
    grad_amps: np.ndarray,
    grad_durs: np.ndarray,
    isotope: str,
    max_coh_order: int,
    sample_size: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for ngridpts inputs."""

    grad_amps = np.asarray(grad_amps)
    if not np.isrealobj(grad_amps) or grad_amps.ndim != 1:
        raise ValueError('grad_amps must be a 1D array of real numbers.')

    grad_durs = np.asarray(grad_durs)
    if not np.isrealobj(grad_durs) or grad_durs.ndim != 1 or np.any(grad_durs <= 0):
        raise ValueError('grad_durs must be a 1D array of positive real numbers.')

    if grad_amps.size != grad_durs.size:
        raise ValueError('grad_amps and grad_durs must have the same number of elements.')

    if not isinstance(isotope, str):
        raise ValueError('isotope must be a character string.')

    if not (np.isscalar(max_coh_order) and np.isreal(max_coh_order) and max_coh_order == int(max_coh_order)):
        raise ValueError('max_coh_order must be a real integer.')

    if not (np.isscalar(sample_size) and np.isreal(sample_size) and sample_size > 0):
        raise ValueError('sample_size must be a positive real number.')


# "At the start of every disaster movie there's a
#  scientist being ignored."
#
# A poster brandished by an angry-looking
# scientist in Oxford's Cornmarket Street
