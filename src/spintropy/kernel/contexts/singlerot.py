"""
Single angle spinning context. In Liouville space, this wrapper builds
the Fokker-Planck evolution generator that includes the spin Hamiltoni-
an commutation superoperator, applicable dissipators (relaxation, kine-
tics), and the rotor turning generator. In Hilbert space, this wrapper
builds the stack of spin Hamiltonians, one for each rotor phase. Those
are handed over to the pulse sequence, which the user must supply as a
function handle. Syntax:

    answer = singlerot(spin_system, pulse_sequence,
                       parameters, assumptions)

Parameters:

    pulse_sequence         - pulse sequence function handle. See the
                             experiments directory for the list of
                             pulse sequences that ship with Spinach.

    parameters['rate']     - spinning rate in Hz. Positive numbers
                             for JEOL, negative for Varian and Bruker
                             due to different rotation directions.

    parameters['axis']     - spinning axis, given as a normalized
                             3-element vector; this is the direction
                             around which the rotor is turning

    parameters['spins']    - a list giving the spins that
                             the pulse sequence involves, e.g.
                             ['1H', '13C']

    parameters['offset']   - a list giving transmitter off-
                             sets in Hz on each of the spins listed
                             in parameters['spins'] list

    parameters['max_rank'] - maximum rotor harmonic rank to retain
                             in the solution (increase till conver-
                             gence is achieved, a good guess value
                             is the number of spinning sidebands
                             expected in the spectrum)

    parameters['rframes']  - rotating frame specification, e.g.
                             [['13C', 2], ['14N', 3]] requests second
                             order rotating frame transformation
                             with respect to carbon-13 and third
                             order rotating frame transformation
                             with respect to nitrogen-14. When
                             this option is used, the assumptions
                             on the respective spins should be
                             laboratory frame.

    parameters['grid']     - spherical grid file name; see grids
                             directory in the kernel. Two-angle
                             grids should be used in Liouville
                             space and three-angle grids in Hil-
                             bert space.

    parameters['needs']    - a list of character strings spe-
                             cifying additional requirements that
                             the sequence has:

                              'iso_eq' - thermal equilibrium state
                              of the isotropic Hamiltonian will be
                              placed into parameters['rho0']

    parameters['sum_up']   - when set to True (default), returns the
                             powder average. When set to False, returns
                             individual answers for each point in
                             the powder as a list.

    parameters['*']        - additional keys may be required
                             by the pulse sequence - check its do-
                             cumentation page

    assumptions            - context-specific assumptions ('nmr', 'epr',
                             'labframe', etc.) - see the pulse sequence
                             header for information on this setting.

The parameters dictionary is passed to the pulse sequence with the follo-
wing additional parameters set:

    parameters['spc_dim']  - matrix dimension for the spatial
                             dynamics subspace

    parameters['spn_dim']  - matrix dimension for the spin
                             dynamics subspace

Outputs:

    answer   - the powder average or a list of whatever it is
               that the pulse sequence returns

    sph_grid - spherical grid used in the calculation; stored in
               the caller's parameters['sph_grid'] rather than
               returned

Note: arbitrary order rotating frame transformation is supported, inc-
      luding infinite order. See the header of rotframe for further
      information.

With sys['enable'] = ['polyadic'], the Liouville rotor derivative is applied
by FFT without forming its matrix. The callback must accept a polyadic
generator; use step or evolution exponential-action propagation.

Translated from singlerot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=singlerot.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import os
import time
import numpy as np
import scipy.sparse as sps

from spintropy import (
    Opium,
    Polyadic,
    report,
    banner,
    assume,
    hamiltonian,
    frqoffset,
    equilibrium,
    fourdif,
    wigner,
    carrier,
    relaxation,
    kinetics,
    rotframe,
    clean_up,
    parfor,
    matload,
    num2str,
)
from spintropy.kernel.overloads.polyadic.gpuArray import gpu_array


def _singlerot_algorithm(
    q,
    alphas,
    betas,
    gammas,
    spin_system,
    parameters,
    I,
    Q,
    C,
    R,
    K,
    rotor_phi,
    rotor_theta,
    rotor_phases,
    spc_dim,
    formalism,
    M,
    pulse_sequence,
):
    """One crystallite orientation, whole rotor stack."""

    # Preallocate Hamiltonian blocks
    H_stack = [I.copy() for _ in range(spc_dim)]

    # Build Hamiltonian rotor stack
    for n in range(spc_dim):
        # Loop over spherical ranks
        for r in range(len(Q)):
            # Compute crystallite orientation
            D_mol2rot = wigner(r + 1, alphas[q], betas[q], gammas[q])

            # Compute rotor axis tilt
            D_lab2rot = wigner(r + 1, rotor_phi, rotor_theta, 0)

            # Compute rotor rotation
            D_rotor = wigner(r + 1, 0, 0, rotor_phases[n])

            # Compose rotations
            D_comp = D_lab2rot @ D_rotor @ D_mol2rot

            # Build the block
            for k in range(2 * (r + 1) + 1):
                for m in range(2 * (r + 1) + 1):
                    H_stack[n] = H_stack[n] + D_comp[k, m] * Q[r][k][m]

        # Apply rotating frames
        for k in range(len(parameters.get('rframes', []))):
            # Arithmetic clean-up
            H_stack[n] = (H_stack[n] + H_stack[n].conj().T) / 2

            # Rotating frame transformation
            H_stack[n] = rotframe(
                spin_system, C[k], H_stack[n], parameters['rframes'][k][0], parameters['rframes'][k][1]
            )

        # H must be sparse
        if not sps.issparse(H_stack[n]):
            H_stack[n] = sps.csc_matrix(H_stack[n])

    # Localise the parameter array, so that each orientation works on its own copy
    localpar = dict(parameters)

    # Formalism-dependent stage
    if formalism in ('sphten-liouv', 'zeeman-liouv'):
        # Assemble the Fokker-Planck evolution generator
        G = clean_up(spin_system, sps.block_diag(H_stack, format='csc') + 1j * M, spin_system['tols']['liouv_zero'])

        # Upload the polyadic once on this worker and reuse its GPU factors
        if isinstance(G, Polyadic) and 'gpu' in spin_system['sys']['enable']:
            G = gpu_array(G)

        # Run the pulse sequence
        return pulse_sequence(spin_system, localpar, G, R, K)

    elif formalism in ('zeeman-hilb', 'zeeman-wavef'):
        # Run the pulse sequence with a Hamiltonian stack
        return pulse_sequence(spin_system, localpar, H_stack, R, K)

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')


def singlerot(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> object:
    """
    Single angle spinning context (MAS and other angles).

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
        Spherical grid data used in the calculation, stored in the
        caller's parameters['sph_grid'] rather than returned.
    """

    # Show the banner
    banner(spin_system, 'sequence_banner')

    # Keep the caller's dict, which receives the grid
    # DIV: 577d828a67656ac9265205
    caller_parameters = parameters

    # Shallow copy, so that the work below does not write into the caller's dict
    parameters = dict(parameters)

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, pulse_sequence, parameters, assumptions)

    # The rank sizes arrays from here on, and may have arrived as an integral float
    parameters['max_rank'] = int(parameters['max_rank'])

    # Set the interaction assumptions
    spin_system = assume(spin_system, assumptions)

    # The silencing below stays in this call, whatever the loop raises
    spin_system['sys'] = dict(spin_system['sys'])

    # Get isotropic Hamiltonian and rotations basis
    I, Q = hamiltonian(assume(spin_system, assumptions), compute_aniso=True)

    # Apply channel frequency offsets
    I = frqoffset(spin_system, I, parameters)

    # Compute isotropic thermal equilibrium
    if 'iso_eq' in parameters.get('needs', []):
        report(spin_system, 'WARNING - equilibrium state uses the isotropic Hamiltonian.')
        I_labframe, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
        parameters['rho0'] = equilibrium(spin_system, I_labframe)

    # Get carrier operators for numerical rotating frame transformations
    C = [None] * len(parameters.get('rframes', []))
    for n in range(len(parameters.get('rframes', []))):
        C[n] = carrier(spin_system, parameters['rframes'][n][0])

    # Get relaxation and kinetics generators
    R = relaxation(spin_system)
    K = kinetics(spin_system)

    # Load the spherical integration grid
    grid_path = os.path.join(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'])
    sph_grid = matload(grid_path)

    # Store the grid in both the local and caller's parameters dicts
    parameters['sph_grid'] = sph_grid
    caller_parameters['sph_grid'] = sph_grid

    alphas = sph_grid['alphas'].ravel()
    betas = sph_grid['betas'].ravel()
    gammas = sph_grid['gammas'].ravel()
    weights = sph_grid['weights'].ravel()

    # Get and report rotor axis orientation angles
    rotor_phi = np.arctan2(parameters['axis'][1], parameters['axis'][0])
    rotor_theta = np.pi / 2 - np.arctan2(
        parameters['axis'][2], np.sqrt(parameters['axis'][0] ** 2 + parameters['axis'][1] ** 2)
    )
    report(spin_system, 'lab frame rotor direction, theta: ' + num2str(180 * rotor_theta / np.pi) + ' degrees.')
    report(spin_system, 'lab frame rotor direction, phi:   ' + num2str(180 * rotor_phi / np.pi) + ' degrees.')

    # Report problem dimensions to the user
    spn_dim = I.shape[0]
    spc_dim = 2 * parameters['max_rank'] + 1
    n_orients = len(weights)
    report(spin_system, 'spin space problem dimension:     ' + num2str(spn_dim))
    report(spin_system, 'number of rotor grid points:      ' + num2str(spc_dim))
    report(spin_system, 'number of powder grid points:     ' + num2str(n_orients))

    # Forward dimension information to the pulse sequence
    parameters['spc_dim'] = spc_dim
    parameters['spn_dim'] = spn_dim

    # Formalism-dependent stage
    formalism = spin_system['bas']['formalism']

    if formalism in ('sphten-liouv', 'zeeman-liouv'):
        # Liouville space
        report(spin_system, 'Fokker-Planck problem dimension:  ' + num2str(spc_dim * spn_dim))

        # Make the rotor turning generator
        rotor_phases, d_dphi = fourdif(spin_system, spc_dim, 1)
        if 'polyadic' in spin_system['sys']['enable']:
            M = (2 * np.pi * parameters['rate']) * Polyadic([[d_dphi, Opium(spn_dim, 1)]])
        else:
            M = 2 * np.pi * parameters['rate'] * sps.kron(d_dphi, sps.eye(spn_dim, format='csc'))

        # Project relaxation and kinetics into the FP space
        R = sps.kron(sps.eye(spc_dim, format='csc'), R)
        K = sps.kron(sps.eye(spc_dim, format='csc'), K)

        # Project the initial state into the FP space
        if 'rho0' in parameters and parameters['grid'] == 'single_crystal':
            # Single crystal simulations start at 12 o'clock
            space_part = sps.csc_matrix(([1.0], ([0], [0])), shape=(parameters['spc_dim'], 1))
            rho0 = parameters['rho0']
            if not sps.issparse(rho0):
                rho0 = np.asarray(rho0)
                rho0 = sps.csc_matrix(rho0 if rho0.ndim == 2 and min(rho0.shape) > 1 else rho0.reshape(-1, 1))
            parameters['rho0'] = sps.kron(space_part, rho0, format='csc')
            report(spin_system, 'single crystal simulation, rotor phase averaging switched off.')

        elif 'rho0' in parameters:
            # Powder simulations start equally distributed
            n_spc = parameters['spc_dim']
            vals = np.ones(n_spc) / n_spc
            space_part = sps.csc_matrix((vals, (np.arange(n_spc), np.zeros(n_spc, dtype=int))), shape=(n_spc, 1))
            rho0 = parameters['rho0']
            if not sps.issparse(rho0):
                rho0 = np.asarray(rho0)
                rho0 = sps.csc_matrix(rho0 if rho0.ndim == 2 and min(rho0.shape) > 1 else rho0.reshape(-1, 1))
            parameters['rho0'] = sps.kron(space_part, rho0, format='csc')
            report(spin_system, 'powder simulation, rotor phase averaging switched on.')

        # Project the coil state
        if 'coil' in parameters:
            n_spc = parameters['spc_dim']
            space_part = sps.csc_matrix(
                (np.ones(n_spc), (np.arange(n_spc), np.zeros(n_spc, dtype=int))), shape=(n_spc, 1)
            )
            coil = parameters['coil']
            if not sps.issparse(coil):
                coil = np.asarray(coil)
                coil = sps.csc_matrix(coil if coil.ndim == 2 and min(coil.shape) > 1 else coil.reshape(-1, 1))
            parameters['coil'] = sps.kron(space_part, coil, format='csc')

    elif formalism in ('zeeman-hilb', 'zeeman-wavef'):
        # Hilbert space - get rotor phases
        rotor_phases = fourdif(spin_system, spc_dim, 1, compute_dm=False)[0]
        M = None

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')

    # Inform the user and silence the output
    prev_setting = spin_system['sys']['output']
    ss_prev = {'sys': {'output': spin_system['sys']['output']}}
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
        _singlerot_algorithm,
        range(n_orients),
        (
            alphas,
            betas,
            gammas,
            spin_system,
            parameters,
            I,
            Q,
            C,
            R,
            K,
            rotor_phi,
            rotor_theta,
            rotor_phases,
            spc_dim,
            formalism,
            M,
            pulse_sequence,
        ),
        serial=parameters.get('serial', False),
        progress=parfor_progr,
    )

    # Unsilence the output
    spin_system['sys']['output'] = prev_setting

    # Decide the return array
    if parameters.get('sum_up', True):
        # Return weighted sum (handle dict results from pulse sequences)
        if isinstance(ans_array[0], dict):
            answer = {k: weights[0] * v for k, v in ans_array[0].items()}
            for n in range(1, len(ans_array)):
                for k, v in ans_array[n].items():
                    answer[k] = answer[k] + weights[n] * v
        elif isinstance(ans_array[0], list) and len(ans_array) == 1 and weights[0] == 1:
            # One orientation of unit weight changes no number of a list answer
            # DIV: 163702edaba8ff911ee54c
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

    # Report the run time
    report(spin_system, 'powder average run time: ' + num2str(time.time() - t_start) + ' seconds')

    return answer


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for singlerot."""
    if 'decouple' not in parameters:
        report(spin_system, 'parameters.decouple field not set, assuming no decoupling.')
        parameters['decouple'] = []
    if 'rframes' not in parameters:
        report(spin_system, 'parameters.rframes field not set, assuming no additional rotating frame transformations.')
        parameters['rframes'] = []
    if 'offset' not in parameters:
        report(spin_system, 'parameters.offset field not set, assuming zero offsets.')
        parameters['offset'] = np.zeros(len(parameters['spins']))
    if 'verbose' not in parameters:
        report(spin_system, 'parameters.verbose field not set, silencing array operations.')
        parameters['verbose'] = 0
    if 'sum_up' not in parameters:
        parameters['sum_up'] = True
    if 'needs' not in parameters:
        parameters['needs'] = []
    return parameters


def _grumble(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> None:
    """Consistency enforcement for singlerot inputs."""

    # Needs
    if not isinstance(parameters['needs'], list) or not all(isinstance(n, str) for n in parameters['needs']):
        raise ValueError('parameters.needs must be a list of character strings.')
    if any(n not in ('iso_eq',) for n in parameters['needs']):
        raise ValueError("parameters.needs may only contain 'iso_eq' in this context.")

    # Option combination restrictions
    if 'rho0' in parameters and 'needs' in parameters and 'iso_eq' in parameters['needs']:
        raise ValueError('thermal equilibrium request conflicts with user-specified initial condition.')
    if spin_system['bas']['formalism'] == 'zeeman-wavef' and 'needs' in parameters and 'iso_eq' in parameters['needs']:
        raise ValueError('thermal equilibrium state cannot be represented by a wavefunction.')

    # Rotor rank
    if 'max_rank' not in parameters:
        raise ValueError('parameters.max_rank subfield must be present.')
    if (
        not isinstance(parameters['max_rank'], (int, float, np.integer, np.floating))
        or not np.isreal(parameters['max_rank'])
        or parameters['max_rank'] % 1 != 0
        or parameters['max_rank'] < 0
    ):
        raise ValueError('parameters.max_rank must be a positive real integer.')

    # Spinning rate
    if 'rate' not in parameters:
        raise ValueError('parameters.rate subfield must be present.')
    if not isinstance(parameters['rate'], (int, float, np.integer, np.floating)) or not np.isreal(parameters['rate']):
        raise ValueError('parameters.rate must be a real number.')

    # Spinning axis
    if 'axis' not in parameters:
        raise ValueError('parameters.axis subfield must be present.')
    axis = np.asarray(parameters['axis'])
    if not np.isrealobj(axis) or axis.size != 3:
        raise ValueError('parameters.axis must be a vector of three real numbers.')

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
