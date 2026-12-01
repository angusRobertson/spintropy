"""
Three-pulse DEER pulse sequence. Idealized hard pulses are used,
each pulse only affects its specific electron or transition, depending
on the pulse operators supplied.

Syntax:

    deer = deer_3p_hard_deer(spin_system, parameters, H, R, K)

Parameters:

    parameters['rho0']            initial state

    parameters['coil_prob']       detection state on probe spin

    parameters['stepsize']        increment time for the pump pulse
                                  sandwich

    parameters['nsteps']          number of steps for the pump pulse
                                  sandwich

    parameters['ex_prob']         excitation operators to be used for
    parameters['ex_pump']         the probe and pump electron respec-
                                  tively.

    parameters['output']          'brief' returns just the DEER trace,
                                  'detailed' also returns excitation
                                   profiles and the EPR spectrum.

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

If 'detailed' is selected as the output option, the following para-
meters are also required:

    parameters['ex_hard']          hard pulse excitation operator

    parameters['spectrum_sweep']   sweep width of the EPR spectrum, Hz

    parameters['spectrum_nsteps']  number of time steps in the FID

    parameters['coil_pump']        detection state on pump spin

Outputs:

    deer['hard_pulse_fid']  - ('detailed') free induction decay
                              after a non-selective ideal pulse

    deer['prob_pulse_fid']  - ('detailed') free induction decay
                              after just the probe pulse

    deer['pump_pulse_fid']  - ('detailed') free induction decay
                              after just the pump pulse

    deer['deer_trace']      - DEER signal

Note: hard pulses are only appropriate for spin-1/2 systems; for
      higher spin systems transition selective pulse operators
      must be supplied.

Translated from deer_3p_hard_deer.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il
    nurit.manukovsky@weizmann.ac.il
    daniella.goldfarb@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deer_3p_hard_deer.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import step, evolution
from spintropy.kernel.backend import is_gpu, to_gpu


def deer_3p_hard_deer(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Three-pulse DEER pulse sequence with idealized hard pulses.

    Returns a dict with key 'deer_trace' (always), and optionally
    'hard_pulse_fid', 'prob_pulse_fid', 'pump_pulse_fid' when
    parameters['output'] == 'detailed'.
    """

    # Check consistency
    _grumble(parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Output dict
    deer: dict = {}

    # Compute detailed output if required
    if parameters['output'] == 'detailed':
        # Apply a hard 90-degree pulse
        rho_hard = step(spin_system, parameters['ex_hard'], parameters['rho0'], np.pi / 2)

        # Return the free induction decay
        deer['hard_pulse_fid'] = evolution(
            spin_system,
            L,
            parameters['coil_pump'] + parameters['coil_prob'],
            rho_hard,
            1.0 / parameters['spectrum_sweep'],
            parameters['spectrum_nsteps'],
            'observable',
        )

        # Apply a selective 90-degree pulse on the probe spin
        rho = step(spin_system, parameters['ex_prob'], parameters['rho0'], np.pi / 2)

        # Return the free induction decay on the probe spin
        deer['prob_pulse_fid'] = evolution(
            spin_system,
            L,
            parameters['coil_prob'],
            rho,
            1.0 / parameters['spectrum_sweep'],
            parameters['spectrum_nsteps'],
            'observable',
        )

        # Apply a selective 180-degree pulse on the pump spin
        rho = step(spin_system, parameters['ex_pump'], parameters['rho0'], np.pi / 2)

        # Return the free induction decay on the pump spin
        deer['pump_pulse_fid'] = evolution(
            spin_system,
            L,
            parameters['coil_pump'],
            rho,
            1.0 / parameters['spectrum_sweep'],
            parameters['spectrum_nsteps'],
            'observable',
        )

    # First pulse
    rho = step(spin_system, parameters['ex_prob'], parameters['rho0'], np.pi / 2)

    # Evolution
    rho_stack = evolution(spin_system, L, None, rho, parameters['stepsize'], parameters['nsteps'], 'trajectory')

    # Second pulse
    rho_stack = step(spin_system, parameters['ex_pump'], rho_stack, np.pi)

    # Evolution (refocus: reverse element order, evolve, reverse back)
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        # Hilbert space: rho_stack is a list or 3D array of density matrices,
        # so the order of the matrices is reversed, not their contents
        rho_list = list(rho_stack)
        rho_list.reverse()
        rho_list = evolution(
            spin_system,
            L,
            None,
            rho_list,
            parameters['stepsize'],
            parameters['nsteps'],
            'refocus',
        )
        rho_list.reverse()
        rho_stack = rho_list
    else:
        # Liouville space: rho_stack is 2D, reverse column order
        rho_refocus = evolution(
            spin_system,
            L,
            None,
            rho_stack[:, ::-1],
            parameters['stepsize'],
            parameters['nsteps'],
            'refocus',
        )

        # A sparse answer assigns into the full stack
        rho_refocus = rho_refocus.toarray() if sps.issparse(rho_refocus) else rho_refocus

        # The answer follows the stack onto the device
        # DIV: 0f9207eb7b1d86244abd98
        if is_gpu(rho_stack):
            rho_refocus = to_gpu(rho_refocus)
        rho_stack[:, ::-1] = rho_refocus

    # Third pulse
    rho_stack = step(spin_system, parameters['ex_prob'], rho_stack, np.pi)

    # Evolution
    rho_stack = evolution(spin_system, L, None, rho_stack, parameters['stepsize'], parameters['nsteps'], 'final')

    # Observation
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        coil_prob = parameters['coil_prob']

        # Sparse-safe trace: A.diagonal().sum() works for both sparse and dense
        def _trace_product(A, B):
            """Trace of A' @ B, sparse-safe."""
            prod = A.conj().T @ B
            if sps.issparse(prod):
                return prod.diagonal().sum()
            return np.trace(prod)

        # Sparse-safe Frobenius norm
        if sps.issparse(coil_prob):
            coil_norm = sps.linalg.norm(coil_prob, 'fro')
        else:
            coil_norm = np.linalg.norm(coil_prob, 'fro')
        deer['deer_trace'] = np.array([_trace_product(coil_prob, x) for x in rho_stack]) / coil_norm
    else:
        coil_prob = parameters['coil_prob']
        # Densify state stack for observation
        if sps.issparse(rho_stack):
            rho_stack = rho_stack.toarray()
        rho_stack = np.asarray(rho_stack, dtype=complex)
        deer['deer_trace'] = (
            coil_prob.conj().T
            @ rho_stack
            / np.linalg.norm(coil_prob.toarray().ravel() if sps.issparse(coil_prob) else coil_prob.ravel(), 2)
        )

    return deer


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Consistency enforcement."""

    # Validate H, R, K
    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not (isinstance(mat, (np.ndarray, sps.spmatrix))):
            raise ValueError('H, R and K arguments must be matrices.')
    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')

    # Required fields
    if 'rho0' not in parameters:
        raise ValueError("the initial state must be provided in parameters['rho0'].")
    if 'coil_prob' not in parameters:
        raise ValueError("the detection state on the probe spin must be provided in parameters['coil_prob'].")
    if 'stepsize' not in parameters:
        raise ValueError("increment time for the pump pulse sandwich must be provided in parameters['stepsize'].")
    stepsize = parameters['stepsize']
    if not np.isreal(stepsize) or not np.isscalar(stepsize) or stepsize <= 0:
        raise ValueError("parameters['stepsize'] must be a positive real number.")
    if 'nsteps' not in parameters:
        raise ValueError("number of steps for the pump pulse sandwich must be provided in parameters['nsteps'].")
    nsteps = parameters['nsteps']
    if not np.isreal(nsteps) or not np.isscalar(nsteps) or nsteps % 1 != 0 or nsteps < 1:
        raise ValueError("parameters['nsteps'] must be a positive real integer.")
    if 'ex_prob' not in parameters:
        raise ValueError("probe pulse operator must be provided in parameters['ex_prob'].")
    if 'ex_pump' not in parameters:
        raise ValueError("pump pulse operator must be provided in parameters['ex_pump'].")
    if 'output' not in parameters:
        raise ValueError("output type must be provided in parameters['output'].")
    if not isinstance(parameters['output'], str):
        raise ValueError("parameters['output'] must be a character string.")
    if parameters['output'] not in ('brief', 'detailed'):
        raise ValueError("the available values for parameters['output'] are 'brief' and 'detailed'.")

    if parameters['output'] == 'detailed':
        if 'ex_hard' not in parameters:
            raise ValueError(
                "hard pulse excitation operator must be provided in parameters['ex_hard'] for detailed output."
            )
        if 'spectrum_sweep' not in parameters:
            raise ValueError(
                "sweep width of the EPR spectrum must be provided in parameters['spectrum_sweep'] for detailed output."
            )
        ss = parameters['spectrum_sweep']
        if not np.isreal(ss) or not np.isscalar(ss) or ss <= 0:
            raise ValueError("parameters['spectrum_sweep'] must be a positive real number.")
        if 'spectrum_nsteps' not in parameters:
            raise ValueError(
                "number of time steps in the fid must be provided in parameters['spectrum_nsteps'] for detailed output."
            )
        sns = parameters['spectrum_nsteps']
        if not np.isreal(sns) or not np.isscalar(sns) or sns % 1 != 0 or sns < 1:
            raise ValueError("parameters['spectrum_nsteps'] must be a positive real integer.")
        if 'coil_pump' not in parameters:
            raise ValueError(
                "detection state on pump spin must be provided in parameters['coil_pump'] for detailed output."
            )
