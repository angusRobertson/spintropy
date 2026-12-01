"""
RIDME pulse sequence. Idealized hard pulses are used, the pulses only
affect the user-specified electron. Syntax:

    answer = ridme(spin_system, parameters, H, R, K)

where H is the Hamiltonian commutation superoperator, R is the relaxa-
tion superoperator and K is the chemical kinetics superoperator.

Parameters:

    H                         Hamiltonian (received from the context
                              function)

    R                         relaxation superoperator (received from
                              the context function)

    K                         kinetics superoperator (received from
                              the context function)

    parameters['rho0']        initial state

    parameters['probe_spin']  number of the spin on which the
                              sequence operates (0-based index)

    parameters['stepsize']    step size for the increment of
                              the relaxation period, seconds

    parameters['nsteps'][0]   number of steps for tau 1

    parameters['nsteps'][1]   number of steps for tau 2

    parameters['tmix']        mixing time, seconds

Outputs:

    answer - dict with keys 'pxpxpx', 'pypypx', 'mxmxpx', 'mymypx',
             each containing a dict with 'real' and 'imag' keys for
             the quadrature components of the signal corresponding
             to the phase cycle instances on third, fourth, and fifth
             pulse in the RIDME sequence

Notes: for this experiment to work, relaxation must be present.

Translated from ridme.m

MATLAB implementation author(s):

    alice.bowen@chem.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ridme.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state, operator, step, evolution
from spintropy.kernel.backend import is_gpu, to_gpu


def ridme(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """RIDME pulse sequence with idealized hard pulses."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Get operators and states
    probe = parameters['probe_spin']
    coil_imag = (state(spin_system, ['L+'], [probe]) + state(spin_system, ['L-'], [probe])) / 2
    coil_real = (state(spin_system, ['L+'], [probe]) - state(spin_system, ['L-'], [probe])) / 2j
    Sx = (operator(spin_system, ['L+'], [probe]) + operator(spin_system, ['L-'], [probe])) / 2
    Sy = (operator(spin_system, ['L+'], [probe]) - operator(spin_system, ['L-'], [probe])) / 2j

    nsteps = parameters['nsteps']

    # First pulse
    rho = step(spin_system, Sx, parameters['rho0'], +np.pi / 2)

    # Evolution (tau 1)
    rho_stack = evolution(spin_system, L, None, rho, parameters['stepsize'] * nsteps[0], 1, 'final')

    # Second pulse
    rho_stack = step(spin_system, Sx, rho_stack, +np.pi)

    # Evolution (initial tau 1 and tau 2)
    rho_stack = evolution(spin_system, L, None, rho_stack, parameters['stepsize'], nsteps[0] + nsteps[1], 'trajectory')

    # Third pulse and a phase cycle
    rho_stack_px = step(spin_system, Sx, rho_stack, +np.pi / 2)
    rho_stack_py = step(spin_system, Sy, rho_stack, +np.pi / 2)
    rho_stack_mx = step(spin_system, Sx, rho_stack, -np.pi / 2)
    rho_stack_my = step(spin_system, Sy, rho_stack, -np.pi / 2)

    # Evolution (mixing time)
    rho_stack_px = evolution(spin_system, L, None, rho_stack_px, parameters['tmix'], 1, 'final')
    rho_stack_py = evolution(spin_system, L, None, rho_stack_py, parameters['tmix'], 1, 'final')
    rho_stack_mx = evolution(spin_system, L, None, rho_stack_mx, parameters['tmix'], 1, 'final')
    rho_stack_my = evolution(spin_system, L, None, rho_stack_my, parameters['tmix'], 1, 'final')

    # Fourth pulse and a phase cycle
    rho_stack_pxpx = step(spin_system, Sx, rho_stack_px, +np.pi / 2)
    rho_stack_pypy = step(spin_system, Sy, rho_stack_py, +np.pi / 2)
    rho_stack_mxmx = step(spin_system, Sx, rho_stack_mx, -np.pi / 2)
    rho_stack_mymy = step(spin_system, Sy, rho_stack_my, -np.pi / 2)

    # Evolution (remaining tau 1 + tau 2, refocus) of the first phase-cycle term
    n_total = nsteps[0] + nsteps[1]
    rho_refocus = evolution(
        spin_system,
        L,
        None,
        rho_stack_pxpx[:, ::-1],
        parameters['stepsize'],
        n_total,
        'refocus',
    )

    # A sparse answer is made full, and follows its stack onto the device
    # DIV: 4f9f81d41b768abb7afce1
    rho_refocus = rho_refocus.toarray() if sps.issparse(rho_refocus) else rho_refocus
    if is_gpu(rho_stack_pxpx):
        rho_refocus = to_gpu(rho_refocus)
    rho_stack_pxpx[:, ::-1] = rho_refocus

    # Evolution (remaining tau 1 + tau 2, refocus) of the second phase-cycle term
    rho_refocus = evolution(
        spin_system,
        L,
        None,
        rho_stack_pypy[:, ::-1],
        parameters['stepsize'],
        n_total,
        'refocus',
    )

    # A sparse answer is made full, and follows its stack onto the device
    # DIV: 4f9f81d41b768abb7afce1
    rho_refocus = rho_refocus.toarray() if sps.issparse(rho_refocus) else rho_refocus
    if is_gpu(rho_stack_pypy):
        rho_refocus = to_gpu(rho_refocus)
    rho_stack_pypy[:, ::-1] = rho_refocus

    # Evolution (remaining tau 1 + tau 2, refocus) of the third phase-cycle term
    rho_refocus = evolution(
        spin_system,
        L,
        None,
        rho_stack_mxmx[:, ::-1],
        parameters['stepsize'],
        n_total,
        'refocus',
    )

    # A sparse answer is made full, and follows its stack onto the device
    # DIV: 4f9f81d41b768abb7afce1
    rho_refocus = rho_refocus.toarray() if sps.issparse(rho_refocus) else rho_refocus
    if is_gpu(rho_stack_mxmx):
        rho_refocus = to_gpu(rho_refocus)
    rho_stack_mxmx[:, ::-1] = rho_refocus

    # Evolution (remaining tau 1 + tau 2, refocus) of the fourth phase-cycle term
    rho_refocus = evolution(
        spin_system,
        L,
        None,
        rho_stack_mymy[:, ::-1],
        parameters['stepsize'],
        n_total,
        'refocus',
    )

    # A sparse answer is made full, and follows its stack onto the device
    # DIV: 4f9f81d41b768abb7afce1
    rho_refocus = rho_refocus.toarray() if sps.issparse(rho_refocus) else rho_refocus
    if is_gpu(rho_stack_mymy):
        rho_refocus = to_gpu(rho_refocus)
    rho_stack_mymy[:, ::-1] = rho_refocus

    # Fifth pulse
    rho_stack_pxpxpx = step(spin_system, Sx, rho_stack_pxpx, +np.pi)
    rho_stack_pypypx = step(spin_system, Sx, rho_stack_pypy, +np.pi)
    rho_stack_mxmxpx = step(spin_system, Sx, rho_stack_mxmx, +np.pi)
    rho_stack_mymypx = step(spin_system, Sx, rho_stack_mymy, +np.pi)

    # Evolution (tau 2)
    rho_stack_pxpxpx = evolution(spin_system, L, None, rho_stack_pxpxpx, parameters['stepsize'] * nsteps[1], 1, 'final')
    rho_stack_pypypx = evolution(spin_system, L, None, rho_stack_pypypx, parameters['stepsize'] * nsteps[1], 1, 'final')
    rho_stack_mxmxpx = evolution(spin_system, L, None, rho_stack_mxmxpx, parameters['stepsize'] * nsteps[1], 1, 'final')
    rho_stack_mymypx = evolution(spin_system, L, None, rho_stack_mymypx, parameters['stepsize'] * nsteps[1], 1, 'final')

    # Densify state stacks for observation
    def _densify(x):
        if sps.issparse(x):
            return np.asarray(x.toarray(), dtype=complex)
        return np.asarray(x, dtype=complex)

    rho_stack_pxpxpx = _densify(rho_stack_pxpxpx)
    rho_stack_pypypx = _densify(rho_stack_pypypx)
    rho_stack_mxmxpx = _densify(rho_stack_mxmxpx)
    rho_stack_mymypx = _densify(rho_stack_mymypx)

    # Norms for observation
    norm_real = np.linalg.norm(
        coil_real.toarray().ravel() if sps.issparse(coil_real) else np.asarray(coil_real).ravel(), 2
    )
    norm_imag = np.linalg.norm(
        coil_imag.toarray().ravel() if sps.issparse(coil_imag) else np.asarray(coil_imag).ravel(), 2
    )

    # Observation
    answer = {
        'pxpxpx': {
            'real': coil_real.conj().T @ rho_stack_pxpxpx / norm_real,
            'imag': coil_imag.conj().T @ rho_stack_pxpxpx / norm_imag,
        },
        'pypypx': {
            'real': coil_real.conj().T @ rho_stack_pypypx / norm_real,
            'imag': coil_imag.conj().T @ rho_stack_pypypx / norm_imag,
        },
        'mxmxpx': {
            'real': coil_real.conj().T @ rho_stack_mxmxpx / norm_real,
            'imag': coil_imag.conj().T @ rho_stack_mxmxpx / norm_imag,
        },
        'mymypx': {
            'real': coil_real.conj().T @ rho_stack_mymypx / norm_real,
            'imag': coil_imag.conj().T @ rho_stack_mymypx / norm_imag,
        },
    }

    return answer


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
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'rho0' not in parameters:
        raise ValueError("the initial state must be provided in parameters['rho0'] variable.")
    if 'probe_spin' not in parameters:
        raise ValueError("the probe spin number must be provided in parameters['probe_spin'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['probe_spin']).dtype, np.number)
        or not np.isrealobj(parameters['probe_spin'])
        or not (np.size(parameters['probe_spin']) == 1)
        or np.mod(parameters['probe_spin'], 1) != 0
        or np.asarray(parameters['probe_spin']) < 0
    ):
        raise ValueError("parameters['probe_spin'] must be a non-negative real integer.")
    if 'stepsize' not in parameters:
        raise ValueError("the relaxation period increment must be provided in parameters['stepsize'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['stepsize']).dtype, np.number)
        or not np.isrealobj(parameters['stepsize'])
        or not (np.size(parameters['stepsize']) == 1)
        or np.asarray(parameters['stepsize']) <= 0
    ):
        raise ValueError("parameters['stepsize'] must be a positive real scalar.")
    if 'nsteps' not in parameters:
        raise ValueError("the numbers of steps must be provided in parameters['nsteps'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['nsteps']).dtype, np.number)
        or not np.isrealobj(parameters['nsteps'])
        or not (np.ndim(parameters['nsteps']) <= 1)
        or np.size(parameters['nsteps']) != 2
        or np.any(np.asarray(parameters['nsteps']) < 1)
        or np.any(np.mod(parameters['nsteps'], 1) != 0)
    ):
        raise ValueError("parameters['nsteps'] must be a row vector with two positive integers.")
    if 'tmix' not in parameters:
        raise ValueError("the mixing time must be provided in parameters['tmix'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['tmix']).dtype, np.number)
        or not np.isrealobj(parameters['tmix'])
        or not (np.size(parameters['tmix']) == 1)
        or np.asarray(parameters['tmix']) <= 0
    ):
        raise ValueError("parameters['tmix'] must be a positive real scalar.")
