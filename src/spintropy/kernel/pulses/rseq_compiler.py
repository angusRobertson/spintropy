"""
R sequence compiler. Uses the fact that R-sequences are very
repetitive to pre-compile the minimal number of pulse propa-
gators.

Syntax:

    P, T = rseq_compiler(spin_system, L, Sx, Sy, pulse_phi,
                          pulse_amp, pulse_dur, element_type)

Parameters:

    L         - background Liouvillian

    Sx, Sy    - Cartesian spin operators pertaining to
                the spins affected by the pulses

    pulse_phi - the sequence of pulse phases, radians

    pulse_amp - RF nutation frequency in rad/s, a scalar
                because R-sequences are phase-modulated

    pulse_dur - duration of the pulses in the sequence
                element, a vector with the length mat-
                ching the number of pulses in the sequ-
                ence element (seconds)

    element_type - R element needs to be an inversion
                   pulse; common ones are:

                    '180_pulse'   : simple inversion pulse

                    '90270_pulse' : composite inversion pulse

Outputs:

    P - unique propagators, a list of matrices

    T - an index array of the same dimension as pulse_phi,
        specifying which propagator is to be used at which
        slice of the phase sequence (0-based indices)

Translated from rseq_compiler.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rseq_compiler.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import propagator


def rseq_compiler(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    Sx: np.ndarray | sps.spmatrix,
    Sy: np.ndarray | sps.spmatrix,
    pulse_phi: np.ndarray,
    pulse_amp: int | float | np.integer | np.floating,
    pulse_dur: int | float | np.integer | np.floating | np.ndarray | list,
    element_type: str,
) -> tuple[list, np.ndarray]:
    """Pre-compiles propagators for R-sequence phase sequences.

    Returns
    -------
    P : list
        List of unique propagator matrices.
    T : np.ndarray
        One-dimensional index array mapping each phase in pulse_phi,
        read down its columns, to an element of P (0-based indices).
    """

    # Check consistency
    _grumble(L, Sx, Sy, pulse_phi, pulse_amp, pulse_dur, element_type)

    # Compute propagators
    if element_type == '180_pulse':
        # Sequence of pi pulses

        # Find unique phases, reading the array down its columns
        phi, T = np.unique(np.ravel(pulse_phi, order='F'), return_inverse=True)

        # The one duration, whatever shape it arrives in
        element_dur = np.asarray(pulse_dur).item()

        # Preallocate propagators
        P = [None] * phi.size

        # Run matrix exponentials
        for n in range(phi.size):
            LP = L + pulse_amp * (Sx * np.cos(phi[n]) + Sy * np.sin(phi[n]))
            P[n] = propagator(spin_system, LP, element_dur)

    elif element_type == '90270_pulse':
        # Sequence of composite pulses

        # Alternating segment durations
        phi_flat = np.ravel(pulse_phi, order='F')
        seg_durs = np.tile(np.ravel(pulse_dur), phi_flat.size // 2)

        # Find unique phase-duration pairs
        phi_dur, T = np.unique(np.column_stack([phi_flat, seg_durs]), axis=0, return_inverse=True)

        # Preallocate propagators
        P = [None] * phi_dur.shape[0]

        # Run matrix exponentials
        for n in range(phi_dur.shape[0]):
            LP = L + pulse_amp * (Sx * np.cos(phi_dur[n, 0]) + Sy * np.sin(phi_dur[n, 0]))
            P[n] = propagator(spin_system, LP, phi_dur[n, 1])

    else:
        # Complain and bomb out
        raise ValueError('Unknown pulse element type.')

    return P, T


def _grumble(
    L: np.ndarray | sps.spmatrix,
    Sx: np.ndarray | sps.spmatrix,
    Sy: np.ndarray | sps.spmatrix,
    pulse_phi: np.ndarray,
    pulse_amp: int | float | np.integer | np.floating,
    pulse_dur: int | float | np.integer | np.floating | np.ndarray | list,
    element_type: str,
) -> None:
    """Input validation for rseq_compiler."""

    if not isinstance(element_type, str):
        raise ValueError('element_type must be a character string.')

    if not hasattr(L, 'shape') or not hasattr(Sx, 'shape') or not hasattr(Sy, 'shape'):
        raise ValueError('L, Sx, Sy must be matrices.')

    # Sx and Sy must be square and exactly equal to their conjugate transposes
    # DIV: e78e024154d40f3ddc0a0d
    for cartesian_operator in (Sx, Sy):
        if np.ndim(cartesian_operator) != 2 or cartesian_operator.shape[0] != cartesian_operator.shape[1]:
            is_hermitian = False
        elif sps.issparse(cartesian_operator):
            is_hermitian = (cartesian_operator != cartesian_operator.conj().T).nnz == 0
        else:
            is_hermitian = np.array_equal(cartesian_operator, cartesian_operator.conj().T)
        if not is_hermitian:
            raise ValueError('Sx and Sy matrices must be Hermitian.')

    if not np.isscalar(pulse_amp) or not np.isreal(pulse_amp) or pulse_amp < 0:
        raise ValueError('pulse_amp must be a non-negative real scalar.')

    pulse_phi = np.asarray(pulse_phi)
    if not np.isrealobj(pulse_phi):
        raise ValueError('pulse_phi must be a real numeric array.')

    pulse_dur = np.asarray(pulse_dur)
    if not np.isrealobj(pulse_dur) or not np.all(np.isfinite(pulse_dur)) or np.any(pulse_dur <= 0):
        raise ValueError('pulse_dur must be a finite positive real numeric array.')

    if element_type not in ('180_pulse', '90270_pulse'):
        raise ValueError('element_type is not supported.')

    if element_type == '180_pulse':
        if pulse_dur.size != 1:
            raise ValueError('pulse_dur must be scalar for 180_pulse elements.')
    elif element_type == '90270_pulse':
        if pulse_dur.size != 2 or pulse_phi.size % 2 != 0:
            raise ValueError('90270_pulse elements require two durations and an even number of phases.')
