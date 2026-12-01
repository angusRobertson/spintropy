"""
Rotational-echo double-resonance (REDOR) experiment with ideal
hard pi pulses on the dephasing channel. The sequence reports the
full rotational echo, the dephased echo, and their difference as a
function of the number of rotor cycles. To be called from singlerot
context. Further information in:

    https://doi.org/10.1016/0022-2364(89)90280-1
    https://doi.org/10.1006/jmre.2000.2128

Syntax:

    redor_curve = redor(spin_system, parameters, H, R, K)

Parameters:

    parameters['spc_dim']        - Fokker-Planck spatial dimension,
                                   received from the context function

    parameters['spins']          - observed and dephasing spins,
                                   e.g. ['13C', '15N'] for 13C{15N}
                                   REDOR

    parameters['ncycles']        - row vector with numbers of rotor
                                   cycles in the REDOR evolution time

    parameters['rate']           - MAS rate in Hz

    parameters['rho0']           - initial state vector, usually
                                   transverse magnetisation on the
                                   observed spin

    parameters['coil']           - detection state vector, usually on
                                   the observed spin

    parameters['decouple']       - nuclei to decouple analytically
                                   during REDOR evolution, supplied as
                                   a list of isotope strings

    parameters['pulse_phase']    - phases of the dephasing-channel pi
                                   pulses, radians; the vector is cycled
                                   through the pulse train, and defaults
                                   to [0, pi/2]

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    redor_curve[0, :]            - full echo S0, without dephasing
                                   pulses

    redor_curve[1, :]            - dephased echo S, with pi pulses every
                                   half rotor period on the dephasing
                                   channel

    redor_curve[2, :]            - REDOR difference, S0-S

Translated from redor.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=redor.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, decouple, operator, step
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


@add_citation('Gullion1989', 'REDOR experiment')
@add_citation('Jaroniec2000', 'REDOR dipolar recoupling at fast MAS')
def redor(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """REDOR experiment with ideal hard pi pulses."""

    # Localise the parameters structure before writing into it
    parameters = dict(parameters)

    # Set default decoupling
    if 'decouple' not in parameters:
        parameters['decouple'] = []

    # Set default pulse phases
    if 'pulse_phase' not in parameters:
        parameters['pulse_phase'] = [0, np.pi / 2]

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # Apply analytical decoupling if requested
    L, rho0 = decouple(spin_system, L, parameters['rho0'], parameters['decouple'])

    # Get dephasing-channel pulse operators
    Ip = operator(spin_system, 'L+', parameters['spins'][1])
    Ix = (Ip + Ip.conj().T) / 2
    Iy = (Ip - Ip.conj().T) / 2j
    Ix = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Ix, format='csc')
    Iy = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Iy, format='csc')

    # Precompute phased dephasing-channel pulse operators
    pulse_phase = np.atleast_1d(np.asarray(parameters['pulse_phase'], dtype=float))
    deph_opers = [None] * pulse_phase.size
    for n in range(pulse_phase.size):
        deph_opers[n] = np.cos(pulse_phase[n]) * Ix + np.sin(pulse_phase[n]) * Iy

    # Get rotor-synchronised timing
    rotor_period = 1 / abs(parameters['rate'])
    half_period = rotor_period / 2

    # Get requested rotor-cycle counts as integers
    ncycles = np.atleast_1d(np.asarray(parameters['ncycles'], dtype=int))

    # Preallocate echo arrays
    s0_echo = np.zeros(int(np.max(ncycles)) + 1, dtype=complex)
    s_echo = np.zeros(int(np.max(ncycles)) + 1, dtype=complex)

    # Store the zero-time point
    s0_echo[0] = _observe(parameters['coil'], rho0)
    s_echo[0] = _observe(parameters['coil'], rho0)

    # Initialise reference and dephased trajectories
    rho_s0 = rho0
    rho_s = rho0
    pulse_count = 0

    # Get the coil for the echo detections
    coil = parameters['coil']

    # Step through the requested REDOR evolution window
    for n in range(1, int(np.max(ncycles)) + 1):
        # Propagate the full rotational echo over one rotor period
        rho_s0 = step(spin_system, L, rho_s0, rotor_period)

        # Propagate the dephased echo over the first half-period
        rho_s = step(spin_system, L, rho_s, half_period)

        # Apply the first dephasing-channel pi pulse
        pulse_count = pulse_count + 1
        # DIV: c7ffb7646b4b451bd3545b
        pulse_idx = (pulse_count - 1) % len(deph_opers)
        rho_s = step(spin_system, deph_opers[pulse_idx], rho_s, np.pi)

        # Propagate the dephased echo over the second half-period
        rho_s = step(spin_system, L, rho_s, half_period)

        # Apply the second dephasing-channel pi pulse
        pulse_count = pulse_count + 1
        # DIV: 3b81ef07c4a95d2610ba7f
        pulse_idx = (pulse_count - 1) % len(deph_opers)
        rho_s = step(spin_system, deph_opers[pulse_idx], rho_s, np.pi)

        # The coil follows the states onto the device once
        # DIV: 025a54bc8473d232ec2482
        if is_gpu(rho_s0):
            coil = to_gpu(coil)

        # Store the rotor-synchronised echo intensities
        s0_echo[n] = _observe(coil, rho_s0)
        s_echo[n] = _observe(coil, rho_s)

    # Pick out the requested rotor-cycle counts
    # DIV: d6a04256030bcc42532b1a
    s0_echo = s0_echo[ncycles]
    s_echo = s_echo[ncycles]

    # Assemble the REDOR curve
    redor_curve = np.vstack([s0_echo, s_echo, s0_echo - s_echo])

    return redor_curve


def _observe(coil: np.ndarray | sps.spmatrix, rho: np.ndarray | sps.spmatrix) -> complex:
    """Detection-state projection: the scalar product of the coil and the state."""

    # Project out the observable where the state is, and gather it
    # DIV: 025a54bc8473d232ec2482
    obs = to_cpu(coil.conj().T @ rho)

    # Extract the scalar from whatever container came back
    if sps.issparse(obs):
        obs = obs.toarray()
    return complex(np.asarray(obs).ravel()[0])


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Input validation for redor."""
    if spin_system['bas']['formalism'] not in ['sphten-liouv']:
        raise ValueError('this function is only available for sphten-liouv formalism.')
    for mat in (H, R, K):
        if (
            not ((isinstance(mat, np.ndarray) and np.issubdtype(mat.dtype, np.number)) or sps.issparse(mat))
            or np.ndim(mat) > 2
        ):
            raise ValueError('H, R and K arguments must be matrices.')
    if np.shape(H) != np.shape(R) or np.shape(R) != np.shape(K):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    if not isinstance(parameters['spins'], list) or len(parameters['spins']) != 2:
        raise ValueError("parameters['spins'] cell array should have exactly two elements.")
    if any(not isinstance(s, str) for s in parameters['spins']):
        raise ValueError("elements of parameters['spins'] cell array must be strings.")
    if any(s not in spin_system['comp']['isotopes'] for s in parameters['spins']):
        raise ValueError("parameters['spins'] contains isotopes that are not present in the system.")
    if 'ncycles' not in parameters:
        raise ValueError("numbers of rotor cycles should be specified in parameters['ncycles'] variable.")
    ncycles = np.atleast_1d(np.asarray(parameters['ncycles']))
    if (
        not np.issubdtype(ncycles.dtype, np.number)
        or not np.isrealobj(ncycles)
        or ncycles.ndim != 1
        or ncycles.size == 0
        or np.any(ncycles < 0)
        or np.any(np.mod(ncycles, 1) != 0)
    ):
        raise ValueError("parameters['ncycles'] must be a row vector of non-negative integers.")
    if 'rate' not in parameters:
        raise ValueError("MAS rate should be specified in parameters['rate'] variable.")
    if not isinstance(parameters['rate'], (int, float, np.integer, np.floating)) or parameters['rate'] == 0:
        raise ValueError("parameters['rate'] must be a non-zero real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    rho0 = parameters['rho0']
    if (
        not ((isinstance(rho0, np.ndarray) and np.issubdtype(rho0.dtype, np.number)) or sps.issparse(rho0))
        or np.ndim(rho0) > 2
        or (np.ndim(rho0) == 2 and np.shape(rho0)[1] != 1)
    ):
        raise ValueError("parameters['rho0'] must be a state vector.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    coil = parameters['coil']
    if (
        not ((isinstance(coil, np.ndarray) and np.issubdtype(coil.dtype, np.number)) or sps.issparse(coil))
        or np.ndim(coil) > 2
        or (np.ndim(coil) == 2 and np.shape(coil)[1] != 1)
    ):
        raise ValueError("parameters['coil'] must be a state vector.")
    if int(np.prod(np.shape(rho0))) != int(np.prod(np.shape(coil))):
        raise ValueError("parameters['rho0'] and parameters['coil'] must have the same dimension.")
    if 'spc_dim' not in parameters:
        raise ValueError("spatial problem dimension must be specified in parameters['spc_dim'] variable.")
    spc_dim = parameters['spc_dim']
    if not isinstance(spc_dim, (int, float, np.integer, np.floating)) or spc_dim < 1 or spc_dim % 1 != 0:
        raise ValueError("parameters['spc_dim'] must be a positive integer.")
    if not isinstance(parameters['decouple'], list):
        raise ValueError("parameters['decouple'] must be a cell array of strings.")
    if any(not isinstance(s, str) for s in parameters['decouple']):
        raise ValueError("elements of parameters['decouple'] cell array must be strings.")
    if any(s not in spin_system['comp']['isotopes'] for s in parameters['decouple']):
        raise ValueError("parameters['decouple'] contains isotopes that are not present in the system.")
    if any(s in parameters['decouple'] for s in parameters['spins']):
        raise ValueError("parameters['decouple'] must not include REDOR working spins.")
    pulse_phase = np.atleast_1d(np.asarray(parameters['pulse_phase']))
    if (
        not np.issubdtype(pulse_phase.dtype, np.number)
        or not np.isrealobj(pulse_phase)
        or pulse_phase.ndim != 1
        or pulse_phase.size == 0
    ):
        raise ValueError("parameters['pulse_phase'] must be a non-empty row vector of real numbers.")


# The empires of the future are the empires of the mind.
#
# Winston Churchill
