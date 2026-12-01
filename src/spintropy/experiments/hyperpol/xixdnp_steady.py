"""
TPPM DNP and its special case X-inverse-X (XiX) DNP experiment
from (https://doi.org/10.1021/jacs.1c09900), steady state ver-
sion.

Call from powder context. Syntax:

    dnp = xixdnp_steady(spin_system, parameters, H, R, K)

Parameters:

    H - Hamiltonian matrix, received from context function
    R - relaxation superoperator, received from context function,
        must be thermalised to some finite temperature
    K - kinetics superoperator, received from context function

    parameters['irr_powers']    - microwave amplitude (aka electron
                                  nutation frequency), Hz
    parameters['coil']          - detection state vector
    parameters['pulse_dur']     - pulse duration, seconds
    parameters['phase']         - phase of each second pulse in radians
    parameters['nloops']        - number of XiX/TPPM DNP blocks, the
                                  calculation is faster when this is
                                  an integer power of 2
    parameters['shot_spacing']  - delay between microwave irradiation
                                  periods, seconds
    parameters['addshift']      - shift of the centre of the field
                                  profile, Hz
    parameters['el_offs']       - microwave resonance offsets, a vector
                                  of frequencies in Hz

Output:

    dnp - steady state observable on the detection state vector
          as a function of microwave resonance offset

Translated from xixdnp_steady.m

MATLAB implementation author(s):

    shebha-anandhi.jegadeesan@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=xixdnp_steady.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, propagator, clean_up, ppower, steady
from spintropy.kernel.backend import to_gpu, to_cpu, is_gpu, issparse_any


@add_citation('Redrouthu2022', 'X-inverse-X pulsed DNP sequence')
def xixdnp_steady(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """XiX/TPPM DNP steady-state experiment."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Build electron control operators
    Ex = operator(spin_system, 'Lx', 'E')
    Ey = operator(spin_system, 'Ly', 'E')
    Ez = operator(spin_system, 'Lz', 'E')

    # Assemble the Liouvillian
    L = H + 1j * R + 1j * K

    el_offs = np.asarray(parameters['el_offs']).ravel()

    # Loop over offsets
    dnp = np.zeros(len(el_offs), dtype=complex)
    for n in range(len(el_offs)):
        # Add rotating frame offset terms to the Liouvillian
        L_curr = L + 2 * np.pi * (el_offs[n] + parameters['addshift']) * Ez

        # Add microwave irradiation along +X
        L1 = L_curr + 2 * np.pi * parameters['irr_powers'] * Ex

        # Add microwave irradiation with user-specified phase
        L2 = L_curr + 2 * np.pi * parameters['irr_powers'] * (
            Ex * np.cos(parameters['phase']) + Ey * np.sin(parameters['phase'])
        )

        # Compute the contact time block propagator
        P = propagator(spin_system, L2, parameters['pulse_dur']) @ propagator(spin_system, L1, parameters['pulse_dur'])
        P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

        # Send the problem to GPU if necessary
        if 'gpu' in spin_system['sys']['enable']:
            P = to_gpu(P)

        # Multiply up to the loop count
        P = ppower(spin_system, P, parameters['nloops'])

        # Get the problem from GPU if necessary
        P = to_cpu(P)

        # Add the delay after the contact time
        P = propagator(spin_system, L_curr, parameters['shot_spacing']) @ P
        P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

        # Compute the stroboscopic steady state
        rho = steady(spin_system, P, None, 'newton')

        # Get the observable at the steady state
        result = parameters['coil'].conj().T @ rho
        if sps.issparse(result):
            result = result.toarray()
        dnp[n] = np.asarray(result).item()

    # Return a scalar when a single offset was given
    if dnp.size == 1:
        return dnp.item()

    return dnp


def _is_real_scalar(x: object) -> bool:
    """True for a numeric, real, one-element value."""
    arr = np.asarray(x)
    return bool(np.issubdtype(arr.dtype, np.number) and np.isrealobj(arr) and arr.size == 1)


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Consistency enforcement."""

    for mat in [H, R, K]:
        if not (isinstance(mat, np.ndarray) or issparse_any(mat) or is_gpu(mat)):
            raise ValueError('H, R and K arguments must be matrices.')

    if 'irr_powers' not in parameters:
        raise ValueError("electron Rabi frequency must be specified in parameters['irr_powers'] variable.")
    if not _is_real_scalar(parameters['irr_powers']) or np.any(np.asarray(parameters['irr_powers']) < 0):
        raise ValueError("parameters['irr_powers'] must be a non-negative real scalar.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse duration must be specified in parameters['pulse_dur'] variable.")
    if not _is_real_scalar(parameters['pulse_dur']) or np.any(np.asarray(parameters['pulse_dur']) <= 0):
        raise ValueError("parameters['pulse_dur'] must be a positive real scalar.")
    if 'phase' not in parameters:
        raise ValueError("second pulse phase must be specified in parameters['phase'] variable.")
    if not _is_real_scalar(parameters['phase']):
        raise ValueError("parameters['phase'] must be a real scalar.")
    if 'nloops' not in parameters:
        raise ValueError("number of XiX/TPPM blocks must be specified in parameters['nloops'] variable.")
    if (
        not _is_real_scalar(parameters['nloops'])
        or np.any(np.asarray(parameters['nloops']) < 1)
        or np.any(np.mod(parameters['nloops'], 1) != 0)
    ):
        raise ValueError("parameters['nloops'] must be a positive integer.")
    if 'shot_spacing' not in parameters:
        raise ValueError(
            "delay between MW irradiation periods must be specified in parameters['shot_spacing'] variable."
        )
    if not _is_real_scalar(parameters['shot_spacing']) or np.any(np.asarray(parameters['shot_spacing']) < 0):
        raise ValueError("parameters['shot_spacing'] must be a non-negative real scalar.")
    if 'addshift' not in parameters:
        raise ValueError("field profile centre shift must be specified in parameters['addshift'] variable.")
    if not _is_real_scalar(parameters['addshift']):
        raise ValueError("parameters['addshift'] must be a real scalar.")
    if 'el_offs' not in parameters:
        raise ValueError("microwave resonance offsets must be specified in parameters['el_offs'] variable.")
    if not np.issubdtype(np.asarray(parameters['el_offs']).dtype, np.number) or not np.isrealobj(parameters['el_offs']):
        raise ValueError("parameters['el_offs'] must be an array of real numbers.")
