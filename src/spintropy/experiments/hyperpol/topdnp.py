"""
Time-optimised pulsed DNP experiment from:

    https://doi.org/10.1126/sciadv.aav6909

Syntax (call from powder context):

    contact_curve = topdnp(spin_system, parameters, H, R, K)

Parameters:

    H - Hamiltonian matrix, received from context function
    R - relaxation superoperator, received from context function
    K - kinetics superoperator, received from context function

    parameters['irr_powers']  - microwave amplitude (aka electron
                                nutation frequency), Hz
    parameters['rho0']        - initial state
    parameters['coil']        - detection state
    parameters['pulse_dur']   - pulse duration, seconds
    parameters['delay_dur']   - delay duration, seconds
    parameters['nloops']      - number of TOP DNP loops

Output:

    contact_curve - time dependence of the coil state

Translated from topdnp.m

MATLAB implementation author(s):

    venkata-subbarao.redrouthu@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=topdnp.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, hdot, propagator, step
from spintropy.kernel.backend import to_cpu


@add_citation('Tan2019', 'Time-optimized pulsed DNP sequences')
def topdnp(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Time-optimised pulsed DNP experiment."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Build electron control operators
    Ep = operator(spin_system, 'L+', 'E')
    Ex = (Ep + Ep.conj().T) / 2

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # Add microwave irradiation along X
    L_pulse = L + 2 * np.pi * parameters['irr_powers'] * Ex

    # Preallocate contact curve, taking the loop count as an integer, which a whole-number float passes the check as
    nloops = int(parameters['nloops'])
    contact_curve = np.zeros(nloops + 1, dtype=complex)
    contact_curve[0] = hdot(parameters['coil'], parameters['rho0'])

    # Adapt to the formalism
    formalism = spin_system['bas']['formalism']

    if formalism == 'zeeman-hilb':
        # Hilbert space: precompute TOP DNP loop propagator
        P = propagator(spin_system, L, parameters['delay_dur']) @ propagator(
            spin_system, L_pulse, parameters['pulse_dur']
        )

        # Run TOP DNP sequence
        rho = parameters['rho0']
        for k in range(nloops):
            rho = P @ rho @ P.conj().T
            contact_curve[k + 1] = hdot(parameters['coil'], rho)

    elif formalism in ('zeeman-liouv', 'sphten-liouv'):
        # Liouville space: run TOP DNP sequence
        rho = parameters['rho0']
        for k in range(nloops):
            rho = step(spin_system, L_pulse, rho, parameters['pulse_dur'])
            rho = step(spin_system, L, rho, parameters['delay_dur'])

            # The observable is gathered as it is stored into the host curve
            # DIV: c310165134bcfa9eb9be87
            contact_curve[k + 1] = to_cpu(hdot(parameters['coil'], rho))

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
    if 'irr_powers' not in parameters:
        raise ValueError("microwave amplitude must be specified in parameters['irr_powers'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['irr_powers']).dtype, np.number)
        or not np.isrealobj(parameters['irr_powers'])
        or not (np.size(parameters['irr_powers']) == 1)
        or np.asarray(parameters['irr_powers']) < 0
    ):
        raise ValueError("parameters['irr_powers'] should be a non-negative real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse duration should be specified in parameters['pulse_dur'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_dur'])
        or not (np.size(parameters['pulse_dur']) == 1)
        or np.asarray(parameters['pulse_dur']) <= 0
    ):
        raise ValueError("parameters['pulse_dur'] should be a positive real scalar.")
    if 'delay_dur' not in parameters:
        raise ValueError("delay duration should be specified in parameters['delay_dur'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['delay_dur']).dtype, np.number)
        or not np.isrealobj(parameters['delay_dur'])
        or not (np.size(parameters['delay_dur']) == 1)
        or np.asarray(parameters['delay_dur']) < 0
    ):
        raise ValueError("parameters['delay_dur'] should be a non-negative real scalar.")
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
