"""
Floquet magic angle spinning context. Generates a Liouvillian super-
operator and passes it on to the pulse sequence function, which sho-
uld be supplied as a handle. Syntax:

    answer = floquet(spin_system, pulse_sequence,
                     parameters, assumptions)

where pulse_sequence is a callable (function handle) to one of the pulse
sequences located in the experiments directory, assumptions is a string
that would be passed to assume() when the Hamiltonian is built and
parameters is a dict with the following keys:

    parameters['rate']     - spinning rate in Hz. Positive numbers
                             for JEOL, negative for Varian and Bruker
                             due to different rotation directions.

    parameters['axis']     - spinning axis, given as a normalized
                             3-element vector

    parameters['spins']    - a list giving the spins that
                             the pulse sequence involves, e.g.
                             ['1H', '13C']

    parameters['offset']   - a list giving transmitter off-
                             sets in Hz on each of the spins listed
                             in the parameters['spins'] list

    parameters['max_rank'] - maximum harmonic rank to retain in
                             the solution (increase till conver-
                             gence is achieved, approximately
                             equal to the number of spinning si-
                             debands in the spectrum)

    parameters['grid']     - spherical grid file name. See grids
                             directory in the kernel.

    parameters['sum_up']   - when set to True (default), returns the
                             powder average. When set to False, returns
                             individual answers for each point in
                             the powder as a list.

    parameters['*']        - additional keys may be required by your
                             pulse sequence - check its documentation page

The parameters dict is passed to the pulse sequence with the following
additional keys set:

    parameters['spc_dim']  - matrix dimension for the spatial
                             dynamics subspace

    parameters['spn_dim']  - matrix dimension for the spin
                             dynamics subspace

Outputs:

    answer   - the powder average or a list of whatever it is
               that the pulse sequence returns

    sph_grid - spherical grid used in the calculation, placed into
               the caller's parameters['sph_grid'] rather than
               returned

Note: the choice of the rank depends on the spinning rate (the slower
      the spinning, the greater ranks are required). The rank is appro-
      ximately equal to the number of spinning sidebands.

Note: the state projector assumes a powder -- single crystal MAS is not
      currently supported.

Note: perturbative corrections to the rotating frame transformation are
      not supported - use singlerot instead.

Note: the spinning sense matches singlerot - the same parameters['rate']
      produces the same powder result in both contexts.

Note: the function supports parallel processing via parfor() - different
      system orientations are evaluated on different workers.

Translated from floquet.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=floquet.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import os
import time
import numpy as np
import scipy.sparse as sps

from spintropy import (
    report,
    banner,
    assume,
    hamiltonian,
    frqoffset,
    equilibrium,
    wigner,
    relaxation,
    kinetics,
    clean_up,
    parfor,
    matload,
    num2str,
)


def _floquet_algorithm(
    q,
    alphas,
    betas,
    gammas,
    spin_system,
    parameters,
    H,
    Q,
    R,
    K,
    spc_dim,
    spn_dim,
    M,
    int_ranks,
    max_int,
    D_lab2rot,
    D_rot2lab,
    pulse_sequence,
):
    """One orientation of the Floquet powder average."""

    # Preallocate Fourier terms
    fourier_terms = [None] * (2 * max_int + 1)
    for h in range(2 * max_int + 1):
        fourier_terms[h] = sps.csc_matrix(H.shape, dtype=complex)

    # Loop over the non-empty spherical ranks
    for r in int_ranks:
        # Set the crystal reference frame
        D_mol2rot = wigner(r, alphas[q], betas[q], gammas[q])

        # Move into rotor frame
        D_mol2rot = D_lab2rot[r - 1] @ D_mol2rot @ D_rot2lab[r - 1]

        # Get Fourier terms of the Hamiltonian
        for n in range(2 * r + 1):
            D_rotor = np.zeros((2 * r + 1, 2 * r + 1), dtype=complex)
            D_rotor[n, n] = 1.0
            D = D_lab2rot[r - 1] @ D_rotor @ D_rot2lab[r - 1] @ D_mol2rot
            for m in range(2 * r + 1):
                for k in range(2 * r + 1):
                    fourier_terms[n - r + max_int] = fourier_terms[n - r + max_int] + Q[r - 1][k][m] * D[k, m]

    # Add the isotropic part
    fourier_terms[max_int] = fourier_terms[max_int] + H

    # Kron up into the Floquet space
    F = sps.csc_matrix((spc_dim * spn_dim, spc_dim * spn_dim), dtype=complex)
    for h in range(2 * max_int + 1):
        F = F + sps.kron(sps.diags(np.ones(spc_dim), h - max_int, shape=(spc_dim, spc_dim)), fourier_terms[h])

    # Add the MAS part and clean up
    F = clean_up(spin_system, F + M, spin_system['tols']['liouv_zero'])

    # Localise the parameter array, so that each orientation works on its own copy
    localpar = dict(parameters)

    # Report to the user
    report(spin_system, 'running the pulse sequence...')

    # Run the pulse sequence
    return pulse_sequence(spin_system, localpar, F, R, K)


def floquet(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> object:
    """
    Floquet magic angle spinning context.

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
    # DIV: 198bee303082151bf4cce7
    caller_parameters = parameters

    # Shallow copy, so that the work below does not write into the caller's dict
    parameters = dict(parameters)

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, pulse_sequence, parameters, assumptions)

    # The rank sizes and indexes arrays from here on, and may have arrived as an integral float
    parameters['max_rank'] = int(parameters['max_rank'])

    # Report to the user
    report(spin_system, 'building the Liouvillian...')

    # Set the assumptions
    spin_system = assume(spin_system, assumptions)

    # The silencing below stays in this call, whatever the loop raises
    spin_system['sys'] = dict(spin_system['sys'])

    # Get the Hamiltonian
    H, Q = hamiltonian(spin_system, compute_aniso=True)

    # Detect non-empty spherical ranks
    int_ranks = []
    for r in range(1, len(Q) + 1):
        blocks = [block for row in Q[r - 1] for block in row]
        if any((block.nnz if sps.issparse(block) else np.count_nonzero(block)) for block in blocks):
            int_ranks.append(r)
    report(spin_system, 'non-empty spherical ranks in Q: ' + num2str(int_ranks))

    # Fourier block extent covers every non-empty rank
    max_int = max(int_ranks + [2])

    # Warn about truncated rotor harmonics
    if any(r > parameters['max_rank'] for r in int_ranks):
        report(spin_system, 'WARNING - max_rank is below an interaction rank, its harmonics are truncated.')

    # Apply frequency offsets
    H = frqoffset(spin_system, H, parameters)

    # Compute the thermal equilibrium
    if 'iso_eq' in parameters.get('needs', []):
        report(spin_system, 'WARNING - thermal equilibrium uses the isotropic Hamiltonian.')
        if 'rho0' in parameters:
            report(spin_system, 'WARNING - user-specified initial condition has been ignored.')
        H_temp, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
        parameters['rho0'] = equilibrium(spin_system, H_temp)

    # Get problem dimensions
    spc_dim = 2 * parameters['max_rank'] + 1
    spn_dim = H.shape[0]
    report(spin_system, 'lab space problem dimension  ' + num2str(spc_dim))
    report(spin_system, 'spin space problem dimension ' + num2str(spn_dim))
    report(spin_system, 'Floquet problem dimension    ' + num2str(spc_dim * spn_dim))
    parameters['spc_dim'] = spc_dim
    parameters['spn_dim'] = spn_dim

    # Get relaxation and kinetics
    R = relaxation(spin_system)
    K = kinetics(spin_system)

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

    # Rotor turning generator, spinning sense matched to singlerot
    mas_diag = np.arange(-parameters['max_rank'], parameters['max_rank'] + 1, dtype=float)
    M = (
        2
        * np.pi
        * parameters['rate']
        * sps.kron(sps.diags(mas_diag, 0, shape=(spc_dim, spc_dim)), sps.eye(spn_dim, format='csc'))
    )

    # Kron up relaxation and kinetics
    R = sps.kron(sps.eye(spc_dim, format='csc'), R)
    K = sps.kron(sps.eye(spc_dim, format='csc'), K)

    # Get the rotor orientation
    phi = np.arctan2(parameters['axis'][1], parameters['axis'][0])
    theta = np.pi / 2 - np.arctan2(
        parameters['axis'][2], np.sqrt(parameters['axis'][0] ** 2 + parameters['axis'][1] ** 2)
    )
    # Rotor axis tilt rotations for every non-empty rank
    D_lab2rot = [None] * max_int
    D_rot2lab = [None] * max_int
    for r in int_ranks:
        D_lab2rot[r - 1] = wigner(r, phi, theta, 0)
        D_rot2lab[r - 1] = D_lab2rot[r - 1].conj().T

    # Project states
    mid = (spc_dim - 1) // 2
    P = sps.csc_matrix(([1.0], ([mid], [0])), shape=(spc_dim, 1))
    if 'rho0' in parameters:
        rho0 = parameters['rho0']
        if not sps.issparse(rho0):
            rho0 = np.asarray(rho0)
            rho0 = sps.csc_matrix(rho0 if rho0.ndim == 2 and min(rho0.shape) > 1 else rho0.reshape(-1, 1))
        parameters['rho0'] = sps.kron(P, rho0, format='csc')
    if 'coil' in parameters:
        coil = parameters['coil']
        if not sps.issparse(coil):
            coil = np.asarray(coil)
            coil = sps.csc_matrix(coil if coil.ndim == 2 and min(coil.shape) > 1 else coil.reshape(-1, 1))
        parameters['coil'] = sps.kron(P, coil, format='csc')

    # Store problem dimension information
    parameters['spc_dim'] = spc_dim
    parameters['spn_dim'] = spn_dim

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
                + '{:.2f}'.format(progress_state['done'] / elapsed)
                + ' orientations per second.',
            )
            progress_state['last_toc'] = elapsed

    # Powder averaged spectrum
    ans_array = parfor(
        _floquet_algorithm,
        range(n_orients),
        (
            alphas,
            betas,
            gammas,
            spin_system,
            parameters,
            H,
            Q,
            R,
            K,
            spc_dim,
            spn_dim,
            M,
            int_ranks,
            max_int,
            D_lab2rot,
            D_rot2lab,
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

    return answer


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for floquet."""
    if 'decouple' not in parameters:
        report(spin_system, 'parameters.decouple field not set, assuming no decoupling.')
        parameters['decouple'] = []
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
    """Consistency enforcement for floquet inputs."""

    # Rotating frames
    if 'rframes' in parameters:
        raise ValueError('numerical rotating frame transformation is not supported by Floquet theory.')

    # Formalism
    if spin_system['bas']['formalism'] not in ('zeeman-liouv', 'sphten-liouv'):
        raise ValueError('this function is only available in Liouville space.')

    # Assumptions
    if not isinstance(assumptions, str):
        raise ValueError('assumptions argument must be a character string.')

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
    if parameters['grid'] == 'single_crystal':
        raise ValueError('this module does not support single crystal simulations, use singlerot() instead.')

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

    # Pulse sequence
    if not callable(pulse_sequence):
        raise ValueError('pulse_sequence argument must be a function handle.')

    # Additional needs
    if not isinstance(parameters['needs'], list) or any(not isinstance(n, str) for n in parameters['needs']):
        raise ValueError('parameters.needs must be a list of character strings.')
    if any(n not in ('iso_eq',) for n in parameters['needs']):
        raise ValueError("parameters.needs may only contain 'iso_eq' in this context.")
