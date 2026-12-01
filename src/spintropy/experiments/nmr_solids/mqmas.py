"""
Rotor-synchronous MQMAS pulse sequence. Syntax:

    fid = mqmas(spin_system, parameters, H, R, K)

This function should normally be called using singlerot context
that would provide H, R, and K.

Parameters:

    parameters['pulse_dur'] - duration of each pulse, a two-
                              element list, seconds

    parameters['pulse_amp'] - amplitude of each pulse, a two-
                              element list, rad/s

    parameters['mq_order']  - MQMAS coherence order

    parameters['rho0']      - initial condition, usually Lz

    parameters['coil']      - detection state, usually L+

    + the parameters required by the singlerot context function
      that will provide H, R, and K

Outputs:

    fid - 2D amplitude mode free induction decay

Notes:

    parameters['sweep'] should be a positive real scalar
    equal to abs(parameters['rate']), this is because
    this pulse sequence is stroboscopic with respect
    to the rotor period; both dimensions are sampled
    at that sweep width

Translated from mqmas.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mqmas.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import operator, coherence, step, evolution, decouple


def mqmas(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> np.ndarray:
    """Rotor-synchronous MQMAS pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Lx = (Lp + Lp.conj().T) / 2
    Lx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Lx)

    # Apply the decoupling
    L, rho0 = decouple(spin_system, L, parameters['rho0'], parameters['decouple'])

    # Run the first pulse
    rho = step(spin_system, L + parameters['pulse_amp'][0] * Lx, rho0, parameters['pulse_dur'][0])

    # Do the coherence selection
    rho = coherence(spin_system, rho, [[parameters['spins'][0], parameters['mq_order']]])

    # Run the indirect dimension evolution
    rho_stack = evolution(
        spin_system, L, None, rho, 1.0 / abs(parameters['rate']), parameters['npoints'][0] - 1, 'trajectory'
    )

    # Run the second pulse
    rho_stack = step(spin_system, L + parameters['pulse_amp'][1] * Lx, rho_stack, parameters['pulse_dur'][1])

    # Do the coherence selection
    rho_stack = coherence(spin_system, rho_stack, [[parameters['spins'][0], +1]])

    # Run the direct dimension evolution
    fid = evolution(
        spin_system,
        L,
        parameters['coil'],
        rho_stack,
        1.0 / abs(parameters['rate']),
        parameters['npoints'][1] - 1,
        'observable',
    )

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> None:
    """Input validation for mqmas."""
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
        or not (np.shape(H) == np.shape(R) and np.shape(H) == np.shape(K))
        or np.shape(H)[0] != np.shape(H)[1]
    ):
        raise ValueError('H, R and K arguments must be square matrices of equal size.')
    if 'spins' not in parameters:
        raise ValueError("active spin must be specified in parameters['spins'] variable.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not np.all([isinstance(x, str) for x in parameters['spins']])
    ):
        raise ValueError("parameters['spins'] must be a list containing a single isotope string.")
    if parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError("the isotope specified in parameters['spins'] is not present in the system.")
    if 'pulse_dur' not in parameters:
        raise ValueError("pulse durations must be specified in parameters['pulse_dur'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_dur'])
        or np.size(parameters['pulse_dur']) != 2
        or np.any(np.asarray(parameters['pulse_dur']) < 0)
    ):
        raise ValueError("parameters['pulse_dur'] must be a two-element vector of non-negative real numbers.")
    if 'pulse_amp' not in parameters:
        raise ValueError("pulse amplitudes must be specified in parameters['pulse_amp'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['pulse_amp']).dtype, np.number)
        or not np.isrealobj(parameters['pulse_amp'])
        or np.size(parameters['pulse_amp']) != 2
    ):
        raise ValueError("parameters['pulse_amp'] must be a two-element vector of real numbers.")
    if 'mq_order' not in parameters:
        raise ValueError("multiple quantum order must be specified in parameters['mq_order'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['mq_order']).dtype, np.number)
        or not np.isrealobj(parameters['mq_order'])
        or not (np.size(parameters['mq_order']) == 1)
        or np.mod(parameters['mq_order'], 1) != 0
    ):
        raise ValueError("parameters['mq_order'] must be an integer.")
    if 'spc_dim' not in parameters:
        raise ValueError("spatial problem dimension must be specified in parameters['spc_dim'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['spc_dim']).dtype, np.number)
        or not np.isrealobj(parameters['spc_dim'])
        or not (np.size(parameters['spc_dim']) == 1)
        or np.asarray(parameters['spc_dim']) < 1
        or np.mod(parameters['spc_dim'], 1) != 0
    ):
        raise ValueError("parameters['spc_dim'] must be a positive integer.")
    if 'npoints' not in parameters:
        raise ValueError("number of points must be specified in parameters['npoints'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.size(parameters['npoints']) != 2
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError("parameters['npoints'] must be a two-element vector of positive integers.")
    if 'rate' not in parameters:
        raise ValueError("MAS rate must be specified in parameters['rate'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['rate']).dtype, np.number)
        or not np.isrealobj(parameters['rate'])
        or not (np.size(parameters['rate']) == 1)
        or np.asarray(parameters['rate']) == 0
    ):
        raise ValueError("parameters['rate'] must be a non-zero real scalar.")
    if 'sweep' not in parameters:
        raise ValueError("sweep width must be specified in parameters['sweep'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not (np.size(parameters['sweep']) == 1)
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] must be a positive real scalar.")
    if parameters['sweep'] != abs(parameters['rate']):
        raise ValueError("parameters['sweep'] must be equal to abs(parameters['rate']) in MQMAS.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'decouple' not in parameters:
        raise ValueError(
            "list of decoupled spins (or an empty list) should be supplied in parameters['decouple'] variable."
        )
    if not isinstance(parameters['decouple'], list):
        raise ValueError("parameters['decouple'] must be a list of strings.")
    if len(parameters['decouple']) > 0:
        if np.any(np.logical_not([isinstance(x, str) for x in parameters['decouple']])):
            raise ValueError("elements of parameters['decouple'] list must be strings.")
        if np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['decouple']])):
            raise ValueError("parameters['decouple'] contains isotopes that are not present in the system.")
        if spin_system['bas']['formalism'] not in ('sphten-liouv',):
            raise ValueError('analytical decoupling is only available for sphten-liouv formalism.')


# Trust not the telly, trust the fridge.
#
# A Russian saying
