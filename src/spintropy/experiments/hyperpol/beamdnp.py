"""
Beam DNP experiment from:

    https://doi.org/10.1126/sciadv.abq0536

Syntax (call from powder context):

    contact_curve = beamdnp(spin_system, parameters, H, R, K)

Parameters:

    H - Hamiltonian matrix, received from context function
    R - relaxation superoperator, received from context function
    K - kinetics superoperator, received from context function

    parameters['irr_powers']  - microwave amplitude (aka electron
                                nutation frequency), Hz
    parameters['rho0']        - initial state
    parameters['coil']        - detection state
    parameters['pulse_dur']   - two pulse durations, seconds (list)
    parameters['nloops']      - number of BEAM DNP blocks

Output:

    contact_curve - time dependence of the coil state

Translated from beamdnp.m

MATLAB implementation author(s):

    venkata-subbarao.redrouthu@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=beamdnp.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, hdot, propagator, evolution


@add_citation('Wili2022', 'Broadband pulsed DNP sequences')
def beamdnp(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Beam DNP experiment."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Build electron control operators
    Ep = operator(spin_system, 'L+', 'E')
    Ex = (Ep + Ep.conj().T) / 2
    Ey = (Ep - Ep.conj().T) / 2j

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # Microwave irradiation along Y during the 90-degree flip pulse
    L_pulse = L + 2 * np.pi * parameters['irr_powers'] * Ey

    # Calculate the length of the 90-degree flip pulse
    pulse_dur = 1 / (4 * parameters['irr_powers'])

    # Apply the 90-degree flip pulse
    rho = evolution(spin_system, L_pulse, None, parameters['rho0'], pulse_dur, 1, 'final')

    # Make repeated pulse Liouvillians
    L1 = L + 2 * np.pi * parameters['irr_powers'] * Ex
    L2 = L - 2 * np.pi * parameters['irr_powers'] * Ex

    # Preallocate contact curve
    nloops = parameters['nloops']
    contact_curve = np.zeros(nloops + 1, dtype=complex)
    contact_curve[0] = hdot(parameters['coil'], parameters['rho0'])

    # Adapt to the formalism
    formalism = spin_system['bas']['formalism']

    if formalism == 'zeeman-hilb':
        # Hilbert space: precompute the complete loop propagator
        P = propagator(spin_system, L2, parameters['pulse_dur'][1]) @ propagator(
            spin_system, L1, parameters['pulse_dur'][0]
        )

        # Run the sequence
        for k in range(nloops):
            rho = P @ rho @ P.conj().T
            contact_curve[k + 1] = hdot(parameters['coil'], rho)

    elif formalism in ('zeeman-liouv', 'sphten-liouv'):
        # Liouville space: precompute individual event propagators
        P1 = propagator(spin_system, L1, parameters['pulse_dur'][0])
        P2 = propagator(spin_system, L2, parameters['pulse_dur'][1])

        # Run the sequence
        for k in range(nloops):
            rho = P2 @ (P1 @ rho)
            contact_curve[k + 1] = hdot(parameters['coil'], rho)

    else:
        raise ValueError('unknown formalism.')

    return contact_curve


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Consistency enforcement."""
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
    ):
        raise ValueError('H, R and K arguments must be matrices.')
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'irr_powers' not in parameters:
        raise ValueError("microwave amplitude must be specified in parameters['irr_powers'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['irr_powers']).dtype, np.number)
        or not np.isrealobj(parameters['irr_powers'])
        or not (np.size(parameters['irr_powers']) == 1)
        or np.asarray(parameters['irr_powers']) <= 0
    ):
        raise ValueError("parameters['irr_powers'] should be a positive real number.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse duration should be specified in parameters['pulse_dur'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_dur'])
        or not (np.ndim(parameters['pulse_dur']) <= 1)
        or np.size(parameters['pulse_dur']) != 2
        or np.any(np.asarray(parameters['pulse_dur']) <= 0)
    ):
        raise ValueError("parameters['pulse_dur'] should be a row vector with two positive elements.")
    if 'nloops' not in parameters:
        raise ValueError("the number of loops must be specified in parameters['nloops'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['nloops']).dtype, np.number)
        or np.size(parameters['nloops']) != 1
        or not np.isrealobj(parameters['nloops'])
        or np.asarray(parameters['nloops']) < 1
        or np.mod(parameters['nloops'], 1) != 0
    ):
        raise ValueError("parameters['nloops'] should be a positive integer.")
