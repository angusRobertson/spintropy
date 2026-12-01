"""
Nuclear spin Orientation via Electron spin Locking (NOVEL) and pulsed
solid effect (SE), steady-state version. For futher information see:

    https://doi.org/10.1016/0022-2364(88)90190-4
    https://doi.org/10.1063/1.5000528

Syntax (call from powder context):

    dnp = noveldnp_steady(spin_system, parameters, H, R, K)

Parameters:

    H - Hamiltonian matrix, received from context function
    R - relaxation superoperator, received from context function,
        must be thermalised to some finite temperature
    K - kinetics superoperator, received from context function

    parameters['irr_powers']    - microwave amplitude (aka electron
                                  nutation frequency), Hz
    parameters['coil']          - detection state, a column vector
    parameters['contact_dur']   - contact time, seconds
    parameters['shot_spacing']  - delay between microwave irradiation periods
    parameters['flippulse']     - 0: Solid Effect (no flip pulse)
                                  1: NOVEL (90-degree flip pulse)
    parameters['flipback']      - 0: NOVEL without flipback pulse
                                  1: NOVEL with flipback pulse
    parameters['addshift']      - shift to center the field profile
    parameters['el_offs']       - microwave resonance offsets
    parameters['pulse_dur']     - duration of the 90-degree flip pulse, s
                                  (required when flippulse=1)

Output:

    dnp - steady state observable on the detection state vector
          as a function of microwave resonance offset

Translated from noveldnp_steady.m

MATLAB implementation author(s):

    shebha-anandhi.jegadeesan@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=noveldnp_steady.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, clean_up, isnumeric, operator, propagator, steady


@add_citation('Henstra1988', 'NOVEL electron spin locking DNP')
@add_citation('Jain2017', 'Off-resonance NOVEL DNP')
def noveldnp_steady(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """NOVEL/SE DNP steady-state experiment."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Build electron operators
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

        # NOVEL with the flip pulse, solid effect without it
        if parameters['flippulse']:
            # Add microwave irradiation along X during the 90-degree flip pulse
            L_pulse = L_curr + 2 * np.pi * parameters['irr_powers'] * Ex

            # Add microwave irradiation along -Y during the contact pulse
            L_contact = L_curr + 2 * np.pi * parameters['irr_powers'] * (-Ey)

            # Compute and clean up NOVEL propagator
            P = propagator(spin_system, L_contact, parameters['contact_dur']) @ propagator(
                spin_system, L_pulse, parameters['pulse_dur']
            )
            P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

            if parameters['flipback']:
                # Add microwave irradiation along -X during the 90-degree flipback pulse
                L_flipback = L_curr + 2 * np.pi * parameters['irr_powers'] * (-Ex)

                # Compute and clean up NOVEL w flipback propagator
                P = propagator(spin_system, L_flipback, parameters['pulse_dur']) @ P
                P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

        else:
            # Add microwave irradiation during the contact pulse along -Y
            L_contact = L_curr + 2 * np.pi * parameters['irr_powers'] * (-Ey)

            # Compute and clean up SE propagator
            P = propagator(spin_system, L_contact, parameters['contact_dur'])
            P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

        # Shot spacing delay
        P = propagator(spin_system, L_curr, parameters['shot_spacing']) @ P
        P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

        # Compute the steady state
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


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Consistency enforcement."""

    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')

    if 'irr_powers' not in parameters:
        raise ValueError("electron Rabi frequency must be specified in parameters['irr_powers'] variable.")
    # The irradiation power is a non-negative real scalar
    if not _is_real_scalar(parameters['irr_powers']) or np.any(np.asarray(parameters['irr_powers']) < 0):
        raise ValueError("parameters['irr_powers'] must be a non-negative real scalar.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    coil = parameters['coil']
    if not ((isinstance(coil, np.ndarray) and np.issubdtype(coil.dtype, np.number)) or sps.issparse(coil)) or not (
        np.ndim(coil) == 1 or (np.ndim(coil) == 2 and np.shape(coil)[1] == 1)
    ):
        raise ValueError("parameters['coil'] must be a column vector.")
    if 'contact_dur' not in parameters:
        raise ValueError("the contact time must be specified in parameters['contact_dur'] variable.")
    # The contact time is a non-negative real scalar
    if not _is_real_scalar(parameters['contact_dur']) or np.any(np.asarray(parameters['contact_dur']) < 0):
        raise ValueError("parameters['contact_dur'] must be a non-negative real scalar.")
    if 'shot_spacing' not in parameters:
        raise ValueError(
            "the delay between microwave irradiation periods must be specified in parameters['shot_spacing'] variable."
        )
    # The shot spacing is a non-negative real scalar
    if not _is_real_scalar(parameters['shot_spacing']) or np.any(np.asarray(parameters['shot_spacing']) < 0):
        raise ValueError("parameters['shot_spacing'] must be a non-negative real scalar.")

    if 'flippulse' not in parameters:
        raise ValueError("flip pulse switch must be specified in parameters['flippulse'] variable.")
    fp = parameters['flippulse']
    if fp not in (0, 1):
        raise ValueError("parameters['flippulse'] can only be 0 or 1.")

    if 'flipback' not in parameters:
        raise ValueError("flipback pulse switch must be specified in parameters['flipback'] variable.")
    fb = parameters['flipback']
    if fb not in (0, 1):
        raise ValueError("parameters['flipback'] can only be 0 or 1.")

    # A flip pulse needs its duration
    if fp and 'pulse_dur' not in parameters:
        raise ValueError("pulse duration should be specified in parameters['pulse_dur'] variable.")
    # A pulse duration, when given, is a positive real scalar
    if 'pulse_dur' in parameters:
        if not _is_real_scalar(parameters['pulse_dur']) or np.any(np.asarray(parameters['pulse_dur']) <= 0):
            raise ValueError("parameters['pulse_dur'] must be a positive real scalar.")

    if 'addshift' not in parameters:
        raise ValueError("a shift to center the field profile must be specified in parameters['addshift'] variable.")
    # The field profile shift is a real scalar
    if not _is_real_scalar(parameters['addshift']):
        raise ValueError("parameters['addshift'] must be a real scalar.")
    if 'el_offs' not in parameters:
        raise ValueError("the microwave resonance offsets must be specified in parameters['el_offs'] variable.")
    # The resonance offsets are an array of real numbers
    if not isnumeric(parameters['el_offs']) or not _is_real(parameters['el_offs']):
        raise ValueError("parameters['el_offs'] must be an array of real numbers.")


def _is_real(x: object) -> bool:
    """True when no element has a non-zero imaginary part."""
    return not np.any(np.imag(np.asarray(x)) != 0)


def _is_real_scalar(x: object) -> bool:
    """True for a numeric, real, one-element value."""
    return bool(isnumeric(x) and _is_real(x) and np.size(x) == 1)
