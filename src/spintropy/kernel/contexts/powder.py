"""
Static powder interface to pulse sequences. Generates a Liouvillian
superoperator, the initial state, the coil state, then passes them
on to the pulse sequence function. Syntax:

    answer = powder(spin_system, pulse_sequence,
                    parameters, assumptions)

Parameters:

    pulse_sequence        - pulse sequence function handle. See the
                            experiments directory for the list of
                            pulse sequences that ship with Spinach.

    parameters['spins']   - a list giving the spins that the
                            pulse sequence works on, in the order
                            of channels, e.g. ['1H', '13C']

    parameters['offset']  - a list giving transmitter offsets
                            in Hz on each of the spins listed in
                            parameters['spins']

    parameters['grid']    - name of the spherical averaging grid
                            file (see the grids directory in the
                            kernel).

    parameters['rframes'] - rotating frame specification, e.g.
                            [['13C', 2], ['14N', 3]] requests second
                            order rotating frame transformation
                            with respect to carbon-13 and third
                            order rotating frame transformation
                            with respect to nitrogen-14. When
                            this option is used, the assumptions
                            on the respective spins should be
                            laboratory frame.

    parameters['needs']   - a list of strings specifying ad-
                            ditional information required by the
                            sequence:

                            'zeeman_op' - Zeeman part of the Hami-
                            ltonian in the laboratory frame, to be
                            placed into parameters['hzeeman'] and sent
                            to the pulse sequence

                            'iso_eq' - thermal equilibrium is com-
                            puted using the isotropic part of
                            the Hamiltonian, and sent to the pulse
                            sequence via parameters['rho0']

                            'aniso_eq' - thermal equilibrium is re-
                            computed using the full anisotropic Ha-
                            miltonian at each orientation, and sent
                            to pulse sequence via parameters['rho0']

    parameters['rho0']    - initial state; may be a callable
                            that depends on the three Euler angles
                            in ZYZ active convention

    parameters['serial']  - if set to True, disables automatic pa-
                            rallelisation

    parameters['sum_up']  - if set to False, causes the pulse sequ-
                            ence output at each orientation to be
                            returned instead of the powder average

    parameters['*']       - additional keys may be required by
                            the pulse sequence - check its documen-
                            tation page

    assumptions           - context-specific assumptions ('nmr', 'epr',
                            'labframe', etc.) - see the pulse sequence
                            header for information on this setting.

Outputs:

    answer    - powder average of whatever it is that the pulse
                sequence returns; if parameters['sum_up'] is set to
                False, a list of outputs at each orienta-
                tion is returned

    sph_grid  - powder averaging grid data structure with three
                Euler angles and weights for each point; stored in
                the caller's parameters['sph_grid'] rather than
                returned

Note: THIS IS FOR STATIC POWDERS - use singlerot for MAS simulations.

Note: arbitrary order rotating frame transformation is supported, inc-
      luding infinite order. See the header of rotframe for further
      information.

Note: the function supports parallel processing via parfor() - different
      system orientations are evaluated on different workers.

Translated from powder.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=powder.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import os
import time
import copy
import numpy as np

from spintropy import (
    report,
    banner,
    assume,
    hamiltonian,
    frqoffset,
    equilibrium,
    carrier,
    relaxation,
    kinetics,
    rotframe,
    orientation,
    parfor,
    matload,
    num2str,
    isworkernode,
)


def _powder_algorithm(n, alphas, betas, gammas, spin_system, parameters, I, Q, ZI, ZQ, HL, QL, C, K, pulse_sequence):
    """One orientation of the powder average."""

    # Localise parameter array
    localpar = copy.copy(parameters)

    # Pass the current orientation to the pulse sequence
    localpar['current_angles'] = [alphas[n], betas[n], gammas[n]]

    # Assemble the full Hamiltonian at the current orientation
    H = I + orientation(Q, [alphas[n], betas[n], gammas[n]])
    H = (H + H.conj().T) / 2

    # Get the lab frame Zeeman operator at the current orientation
    if 'zeeman_op' in parameters.get('needs', []):
        Z = ZI + orientation(ZQ, [alphas[n], betas[n], gammas[n]])
        localpar['hzeeman'] = (Z + Z.conj().T) / 2

    # Compute initial state at the current orientation
    if 'aniso_eq' in parameters.get('needs', []):
        # Anisotropic thermal equilibrium state
        localpar['rho0'] = equilibrium(spin_system, HL, QL, [alphas[n], betas[n], gammas[n]])

    elif 'rho0' in parameters and callable(parameters['rho0']):
        # Anisotropic initial condition specified by the user
        rho_init = parameters['rho0']
        localpar['rho0'] = rho_init(alphas[n], betas[n], gammas[n])

    # Apply rotating frames
    for k in range(len(localpar.get('rframes', []))):
        H = rotframe(spin_system, C[k], H, localpar['rframes'][k][0], localpar['rframes'][k][1])

    # Get the relaxation superoperator at the current orientation
    R = relaxation(spin_system, [alphas[n], betas[n], gammas[n]])

    # Report to the user
    report(spin_system, 'running the pulse sequence...')

    # Run the simulation (it might return a structure)
    return pulse_sequence(spin_system, localpar, H, R, K)


def powder(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> object:
    """
    Static powder interface to pulse sequences.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object.

    pulse_sequence : callable
        Pulse sequence function handle.

    parameters : dict
        Simulation parameters (see module docstring).

    assumptions : str
        Assumption string passed to assume().

    Returns
    -------
    answer : array or list
        Powder-averaged result or list of per-orientation results.

    sph_grid : dict
        Spherical grid data used in the calculation.
    """

    # Show the banner
    banner(spin_system, 'sequence_banner')

    # Keep the caller's dict, which receives the grid
    # DIV: 0105cc9af9f59f79ddf159
    caller_parameters = parameters

    # Shallow copy, so that the work below does not write into the caller's dict
    parameters = dict(parameters)

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, pulse_sequence, parameters, assumptions)

    # Report to the user
    report(spin_system, 'building the Liouvillian...')

    # Get the lab frame Zeeman operator if needed
    if 'zeeman_op' in parameters.get('needs', []):
        # Isotropic + anisotropic basis, for assembly later
        report(spin_system, 'building the lab frame Zeeman operator...')
        ZI, ZQ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'), compute_aniso=True)

    else:
        # Work around variables not being defined
        ZI = None
        ZQ = None

    # Get the lab frame Hamiltonian if needed
    if 'iso_eq' in parameters.get('needs', []):
        # Isotropic part of the lab frame Hamiltonian
        report(spin_system, 'building the lab frame Hamiltonian...')
        HL, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')

        # Compute thermal equilibrium here
        parameters['rho0'] = equilibrium(spin_system, HL)
        QL = None

    elif 'aniso_eq' in parameters.get('needs', []):
        # Isotropic + anisotropic part, for thermal eq later
        report(spin_system, 'building the lab frame Hamiltonian...')
        HL, QL = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)

    else:
        # Work around variables not being defined
        HL = None
        QL = None

    # Set the assumptions specified by the user
    spin_system = assume(spin_system, assumptions)

    # The silencing below stays in this call, whatever the loop raises
    spin_system['sys'] = dict(spin_system['sys'])

    # Get Hamiltonian building blocks
    I, Q = hamiltonian(spin_system, compute_aniso=True)

    # Get kinetics superoperator
    K = kinetics(spin_system)

    # Add offsets to the isotropic part
    I = frqoffset(spin_system, I, parameters)

    # Get carrier operators
    C = [None] * len(parameters.get('rframes', []))
    for n in range(len(parameters.get('rframes', []))):
        C[n] = carrier(spin_system, parameters['rframes'][n][0])

    # Get problem dimensions
    parameters['spc_dim'] = 1
    parameters['spn_dim'] = I.shape[0]

    # Get the averaging grid
    grid_path = os.path.join(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'])
    sph_grid = matload(grid_path)

    # Store the grid in both the local and caller's parameters dicts
    parameters['sph_grid'] = sph_grid
    caller_parameters['sph_grid'] = sph_grid

    # Assign local variables
    alphas = sph_grid['alphas'].ravel()
    betas = sph_grid['betas'].ravel()
    gammas = sph_grid['gammas'].ravel()
    weights = sph_grid['weights'].ravel()
    n_orients = len(weights)

    # Inform the user and silence the output
    prev_setting = spin_system['sys']['output']
    ss_prev = {'sys': {'output': spin_system['sys']['output']}}
    report(spin_system, 'powder simulation with ' + num2str(n_orients) + ' orientations.')
    if not parameters.get('verbose', 0):
        report(spin_system, 'pulse sequence silenced to avoid excessive output.')
        spin_system['sys']['output'] = 'hush'

    # Start timing
    t_start = time.time()

    # Parfor progress updater
    progress_state = {'done': 0, 'last_toc': 0.0}

    def parfor_progr():
        progress_state['done'] += 1
        elapsed = time.time() - t_start
        if (elapsed - progress_state['last_toc'] > 5) or (progress_state['done'] == n_orients):
            report(
                ss_prev,
                num2str(progress_state['done'])
                + '/'
                + num2str(n_orients)
                + ' orientations done, '
                + num2str(progress_state['done'] / elapsed)
                + ' orientations per second.',
            )
            progress_state['last_toc'] = elapsed

    # Parallel powder averaging loop
    ans_array = parfor(
        _powder_algorithm,
        range(n_orients),
        (alphas, betas, gammas, spin_system, parameters, I, Q, ZI, ZQ, HL, QL, C, K, pulse_sequence),
        serial=parameters.get('serial', False),
        progress=parfor_progr,
    )

    # Unsilence the output
    spin_system['sys']['output'] = prev_setting

    # Decide the return array
    if parameters.get('sum_up', True):
        # Helper: recursively scale a (possibly nested) dict/array by a weight
        def _scale(obj, w):
            if isinstance(obj, dict):
                return {k: _scale(v, w) for k, v in obj.items()}
            return w * obj

        # Helper: recursively add two (possibly nested) dict/array structures
        def _add(a, b):
            if isinstance(a, dict) and isinstance(b, dict):
                return {k: _add(a[k], b[k]) for k in a}
            return a + b

        # Return weighted sum (handle dict results from pulse sequences)
        if isinstance(ans_array[0], dict):
            answer = _scale(ans_array[0], weights[0])
            for n in range(1, len(ans_array)):
                answer = _add(answer, _scale(ans_array[n], weights[n]))
        elif isinstance(ans_array[0], list) and len(ans_array) == 1 and weights[0] == 1:
            # One orientation of unit weight changes no number of a list answer
            # DIV: b90b6b95ccedceb280bed7
            answer = ans_array[0]
        else:
            answer = weights[0] * ans_array[0]
            for n in range(1, len(ans_array)):
                answer = answer + weights[n] * ans_array[n]

        # Inform the user
        report(spin_system, 'returning powder averaged pulse sequence output...')

    else:
        # Return components
        answer = ans_array

        # Inform the user
        report(spin_system, 'returning pulse sequence outputs at each orientation...')

    # Parfor performance
    if not isworkernode():
        walltime = time.time() - t_start
        report(spin_system, 'powder average run time: ' + num2str(walltime) + ' seconds')

    return answer


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for powder."""
    if 'decouple' not in parameters:
        report(spin_system, 'parameters.decouple field not set, assuming no decoupling.')
        parameters['decouple'] = []
    if 'rframes' not in parameters:
        report(spin_system, 'parameters.rframes field not set, assuming no additional rotating frames.')
        parameters['rframes'] = []
    if 'offset' not in parameters:
        report(spin_system, 'parameters.offset field not set, assuming zero offsets.')
        parameters['offset'] = np.zeros(len(parameters['spins']))
    if 'verbose' not in parameters:
        report(spin_system, 'parameters.verbose field not set, silencing array operations.')
        parameters['verbose'] = 0
    if 'sum_up' not in parameters:
        report(spin_system, 'parameters.sum_up field not set, returning grid integral.')
        parameters['sum_up'] = True
    if 'needs' not in parameters:
        report(spin_system, 'parameters.needs field not set, assuming empty.')
        parameters['needs'] = []
    return parameters


def _grumble(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> None:
    """Consistency enforcement for powder inputs."""

    # Spherical grid
    if 'grid' not in parameters:
        raise ValueError('spherical averaging grid must be specified in parameters.grid variable.')
    if not parameters['grid']:
        raise ValueError('parameters.grid variable cannot be empty.')
    if not isinstance(parameters['grid'], str):
        raise ValueError('parameters.grid variable must be a character string.')

    # Pulse sequence
    if not callable(pulse_sequence):
        raise ValueError('pulse_sequence argument must be a function handle.')

    # Assumptions
    if not isinstance(assumptions, str):
        raise ValueError('assumptions argument must be a character string.')

    # Active spins
    if 'spins' not in parameters:
        raise ValueError('working spins must be specified in parameters.spins field.')
    if not parameters['spins']:
        raise ValueError('parameters.spins variable cannot be empty.')
    if not isinstance(parameters['spins'], list):
        raise ValueError('parameters.spins variable must be a list.')
    if not all(isinstance(s, str) for s in parameters['spins']):
        raise ValueError('all elements of parameters.spins must be strings.')
    if any(s not in spin_system['comp']['isotopes'] for s in parameters['spins']):
        raise ValueError('parameters.spins refers to a spin that is not present in the system.')

    # Offsets
    offset = np.atleast_1d(np.asarray(parameters.get('offset', [])))
    if offset.size == 0:
        raise ValueError('parameters.offset variable cannot be empty.')
    if not np.isrealobj(offset):
        raise ValueError('parameters.offset variable must be an array of real numbers.')
    if 'spins' not in parameters:
        raise ValueError('parameters.spins variable must be specified alongside parameters.offset variable.')
    if offset.size != len(parameters['spins']):
        raise ValueError('parameters.offset variable must have the same number of elements as parameters.spins.')

    # Rotating frame transformations
    if 'rframes' not in parameters:
        raise ValueError('parameters.rframes variable must be specified.')
    if not isinstance(parameters['rframes'], list):
        raise ValueError('parameters.rframes must be a list.')
    for n in range(len(parameters['rframes'])):
        rf = parameters['rframes'][n]
        if not isinstance(rf, (list, tuple)):
            raise ValueError('elements of parameters.rframes must be lists.')
        if len(rf) != 2:
            raise ValueError('elements of parameters.rframes must have exactly two sub-elements each.')
        if not isinstance(rf[0], str):
            raise ValueError('the first part of each element of parameters.rframes must be a character string.')
        if rf[0] not in spin_system['comp']['isotopes']:
            raise ValueError('parameters.rframes refers to a spin that is not present in the system.')
        if not isinstance(rf[1], (int, float, np.integer, np.floating)):
            raise ValueError('the second part of each element of parameters.rframes must be a number.')

    # Additional needs
    if 'needs' in parameters:
        needs = parameters['needs']
        if not isinstance(needs, list) or any(not isinstance(n, str) for n in needs):
            raise ValueError('parameters.needs must be a list of character strings.')
        if any(n not in ('zeeman_op', 'iso_eq', 'aniso_eq') for n in needs):
            raise ValueError("parameters.needs may only contain 'zeeman_op', 'iso_eq', and 'aniso_eq' in this context.")
        if 'iso_eq' in needs and 'aniso_eq' in needs:
            raise ValueError('iso_eq and aniso_eq needs cannot be specified simultaneously.')
        if 'rho0' in parameters:
            if 'iso_eq' in needs or 'aniso_eq' in needs:
                raise ValueError('parameters.needs cannot request initial condition when parameters.rho0 is specified.')
