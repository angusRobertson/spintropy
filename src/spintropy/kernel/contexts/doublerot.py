"""
Double angle spinning context. In Liouville space, this wrapper builds
the Fokker-Planck evolution generator and passes it on to the pulse se-
quence function, which should be supplied as a handle. In Hilbert space,
this wrapper builds the stack of spin Hamiltonians, one for each pair of
rotor phases on the two-rotor phase grid, and hands that stack to the
pulse sequence. Syntax:

    answer = doublerot(spin_system, pulse_sequence,
                       parameters, assumptions)

where pulse_sequence is a callable (function handle) to one of the pulse
sequences located in the experiments directory, assumptions is a string
that would be passed to assume() when the Hamiltonian is built and
parameters is a dict with the following keys:

    parameters['rate_outer'] - outer rotor spinning rate in Hz

    parameters['rate_inner'] - inner rotor spinning rate in Hz

    parameters['axis_outer'] - spinning axis of the outer rotor,
                               given as a normalized 3-element
                               vector

    parameters['axis_inner'] - spinning axis of the inner rotor,
                               given as a normalized 3-element
                               vector

    parameters['rank_outer'] - maximum harmonic rank to retain in
                               the solution (increase till conver-
                               gence is achieved, approximately
                               equal to the number of spinning si-
                               debands in the spectrum) for the
                               outer rotor

    parameters['rank_inner'] - maximum harmonic rank to retain in
                               the solution (increase till conver-
                               gence is achieved, approximately
                               equal to the number of spinning si-
                               debands in the spectrum) for the
                               inner rotor

    parameters['rframes']    - rotating frame specification, e.g.
                               [['13C', 2], ['14N', 3]] requests second
                               order rotating frame transformation
                               with respect to carbon-13 and third
                               order rotating frame transformation
                               with respect to nitrogen-14. When
                               this option is used, the assumptions
                               on the respective spins should be
                               laboratory frame.

    parameters['grid']       - spherical grid file name. See grids
                               directory in the kernel. Two-angle
                               grids should be used in Liouville
                               space and three-angle grids in Hil-
                               bert space.

    parameters['needs']      - a list of character strings spe-
                               cifying additional requirements that
                               the sequence has:

                                'iso_eq' - thermal equilibrium state
                                of the isotropic Hamiltonian will be
                                placed into parameters['rho0']

    parameters['serial']     - if set to True, disables automatic pa-
                               rallelisation

    parameters['sum_up']     - when set to True (default), returns the
                               powder average. When set to False, returns
                               individual answers for each point in
                               the powder as a list.

    parameters['*']          - additional keys may be required by your
                               pulse sequence - check its documentation page

The parameters dict is passed to the pulse sequence with the following
additional keys set:

    parameters['spc_dim']    - matrix dimension for the spatial
                               dynamics subspace

    parameters['spn_dim']    - matrix dimension for the spin
                               dynamics subspace

Outputs:

    answer   - the powder average or a list of whatever it is
               that the pulse sequence returns

    sph_grid - spherical grid used in the calculation, placed into
               the caller's parameters['sph_grid'] rather than
               returned

Note: arbitrary order rotating frame transformation is supported, inc-
      luding infinite order. See the header of rotframe for further
      information.

Note: the state projector assumes a powder -- single crystal DOR is not
      currently supported.

Note: the function supports parallel processing via parfor() - different
      system orientations are evaluated on different workers.

Note: enabling polyadics uses FFT derivatives in Liouville space
      and retains Hamiltonian, relaxation, and kinetics factors.
      The sequence must support implicit exponential actions.

Translated from doublerot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=doublerot.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import os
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
    clean_up,
    rotframe,
    parfor,
    matload,
    num2str,
    isnumeric,
)
from spintropy.kernel.overloads.polyadic.gpuArray import gpu_array


def _doublerot_algorithm(
    q,
    alphas,
    betas,
    gammas,
    spin_system,
    parameters,
    H,
    Q,
    C,
    R,
    K,
    npoints_total,
    phases_outer,
    phases_inner,
    phi_outer,
    theta_outer,
    phi_inner,
    theta_inner,
    M,
    use_poly,
    pulse_sequence,
):
    """One crystallite orientation of the powder average."""

    # Preallocate Liouvillian blocks
    L = [H.copy() for _ in range(npoints_total)]

    # Build Liouvillian blocks
    for n in range(npoints_total):
        # Loop over spherical ranks
        for r in range(len(Q)):
            # Compute outer rotor axis tilt
            D_lab2out = wigner(r + 1, phi_outer, theta_outer, 0)

            # Compute inner rotor axis tilt
            D_out2inn = wigner(r + 1, phi_inner, theta_inner, 0)

            # Compute crystallite orientation
            D_mol2inn = wigner(r + 1, alphas[q], betas[q], gammas[q])

            # Compute outer rotor rotation
            D_outer = wigner(r + 1, 0, 0, phases_outer[n])

            # Compute inner rotor rotation
            D_inner = wigner(r + 1, 0, 0, phases_inner[n])

            # Compose rotations
            D = D_lab2out @ D_outer @ D_out2inn @ D_inner @ D_mol2inn

            # Build the block
            for kk in range(2 * (r + 1) + 1):
                for mm in range(2 * (r + 1) + 1):
                    L[n] = L[n] + D[kk, mm] * Q[r][kk][mm]

        # Apply rotating frames
        for k in range(len(parameters.get('rframes', []))):
            L[n] = rotframe(
                spin_system,
                C[k],
                (L[n] + L[n].conj().T) / 2,
                parameters['rframes'][k][0],
                parameters['rframes'][k][1],
            )

    # Localise the parameter array, so that each orientation works on its own copy
    localpar = dict(parameters)

    # Report to the user
    report(spin_system, 'running the pulse sequence...')

    # Formalism-dependent stage
    if spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv'):
        # Assemble the Liouvillian
        spc_dim = npoints_total
        if use_poly:
            terms = []
            for n in range(npoints_total):
                # A block that is not sparse is a plain array, which a polyadic core must be
                # DIV: c5893cf0e65424d95fb61c
                block = L[n] if sps.issparse(L[n]) else np.asarray(L[n])
                terms.append(
                    [
                        sps.csc_matrix(([1.0], ([n], [n])), shape=(spc_dim, spc_dim)),
                        clean_up(spin_system, block, spin_system['tols']['liouv_zero']),
                    ]
                )
            L_assembled = Polyadic(terms) + 1j * M
        else:
            blocks = [sps.csc_matrix(block) for block in L]
            L_assembled = (
                clean_up(spin_system, sps.block_diag(blocks, format='csc'), spin_system['tols']['liouv_zero']) + 1j * M
            )

        # Upload implicit factors once on the executing orientation worker
        R_loc = R
        K_loc = K
        if use_poly and 'gpu' in spin_system['sys']['enable']:
            L_assembled = gpu_array(L_assembled)
            R_loc = gpu_array(R_loc)
            K_loc = gpu_array(K_loc)

        # Run the pulse sequence
        return pulse_sequence(spin_system, localpar, L_assembled, R_loc, K_loc)

    elif spin_system['bas']['formalism'] in ('zeeman-hilb', 'zeeman-wavef'):
        # Extract the Hamiltonian rotor stack
        ham_stack = [sps.csc_matrix(L[n]) for n in range(npoints_total)]

        # Run the pulse sequence with a Hamiltonian stack
        return pulse_sequence(spin_system, localpar, ham_stack, R, K)

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')


def doublerot(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> object:
    """
    Fokker-Planck double angle spinning context.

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
    # DIV: 6e544a7c3fe5e51f38e9d3
    caller_parameters = parameters

    # Shallow copy, so that the work below does not write into the caller's dict
    parameters = dict(parameters)

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, pulse_sequence, parameters, assumptions)

    # The ranks size arrays from here on, and may have arrived as integral floats
    parameters['rank_inner'] = int(parameters['rank_inner'])
    parameters['rank_outer'] = int(parameters['rank_outer'])

    # Report to the user
    report(spin_system, 'building the evolution generator...')

    # Set the assumptions
    spin_system = assume(spin_system, assumptions)

    # The silencing below stays in this call, whatever the loop raises
    spin_system['sys'] = dict(spin_system['sys'])

    # Get the Hamiltonian
    H, Q = hamiltonian(spin_system, compute_aniso=True)

    # Apply offsets
    H = frqoffset(spin_system, H, parameters)

    # Compute the thermal equilibrium
    if 'iso_eq' in parameters.get('needs', []):
        report(spin_system, 'WARNING - thermal equilibrium uses the isotropic Hamiltonian.')
        if 'rho0' in parameters:
            report(spin_system, 'WARNING - user-specified initial condition has been ignored.')
        H_temp, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
        parameters['rho0'] = equilibrium(spin_system, H_temp)

    # Count rotor trajectory points
    npoints_inner = 2 * parameters['rank_inner'] + 1
    npoints_outer = 2 * parameters['rank_outer'] + 1
    npoints_total = npoints_outer * npoints_inner

    # Get problem dimensions
    spc_dim = npoints_total
    spn_dim = H.shape[0]
    report(spin_system, 'lab space problem dimension     ' + num2str(spc_dim))
    report(spin_system, 'spin space problem dimension    ' + num2str(spn_dim))
    parameters['spc_dim'] = spc_dim
    parameters['spn_dim'] = spn_dim

    # Select implicit Fourier derivatives only in the Liouville polyadic route
    use_poly = 'polyadic' in spin_system['sys']['enable'] and spin_system['bas']['formalism'] in (
        'sphten-liouv',
        'zeeman-liouv',
    )
    deriv_system = spin_system
    if not use_poly:
        deriv_system = dict(spin_system)
        deriv_system['sys'] = dict(spin_system['sys'])
        deriv_system['sys']['enable'] = [option for option in spin_system['sys']['enable'] if option != 'polyadic']
    traj_inner, d_dphi_inner = fourdif(deriv_system, npoints_inner, 1)
    traj_outer, d_dphi_outer = fourdif(deriv_system, npoints_outer, 1)

    # Compute rotor phase tracks
    phases_outer = np.kron(traj_outer, np.ones(npoints_inner))
    phases_inner = np.kron(np.ones(npoints_outer), traj_inner)

    # Formalism-dependent stage
    if spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv'):
        # Report the composite dimension of the Fokker-Planck problem
        report(spin_system, 'Fokker-Planck problem dimension ' + num2str(spc_dim * spn_dim))

        # Compute double spinning operator
        if use_poly:
            M = (
                2
                * np.pi
                * (
                    parameters['rate_outer'] * Polyadic([[d_dphi_outer, Opium(npoints_inner, 1), Opium(spn_dim, 1)]])
                    + parameters['rate_inner'] * Polyadic([[Opium(npoints_outer, 1), d_dphi_inner, Opium(spn_dim, 1)]])
                )
            )
        else:
            M = (
                2
                * np.pi
                * sps.kron(
                    parameters['rate_outer'] * sps.kron(d_dphi_outer, sps.eye(d_dphi_inner.shape[0], format='csc'))
                    + parameters['rate_inner'] * sps.kron(sps.eye(d_dphi_outer.shape[0], format='csc'), d_dphi_inner),
                    sps.eye(H.shape[0], format='csc'),
                )
            )

    elif spin_system['bas']['formalism'] in ('zeeman-hilb', 'zeeman-wavef'):
        # No spinning operator in the rotor stack route
        M = None

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')

    # Read each rotor axis by linear index, so that a (1, 3) row reads as a flat one
    axis_inner = np.ravel(parameters['axis_inner'])
    axis_outer = np.ravel(parameters['axis_outer'])

    # Get rotor axis orientations
    phi_inner = np.arctan2(axis_inner[1], axis_inner[0])
    theta_inner = np.pi / 2 - np.arctan2(axis_inner[2], np.sqrt(axis_inner[0] ** 2 + axis_inner[1] ** 2))
    phi_outer = np.arctan2(axis_outer[1], axis_outer[0])
    theta_outer = np.pi / 2 - np.arctan2(axis_outer[2], np.sqrt(axis_outer[0] ** 2 + axis_outer[1] ** 2))

    # Get carrier operators
    C = [None] * len(parameters.get('rframes', []))
    for n in range(len(parameters.get('rframes', []))):
        C[n] = carrier(spin_system, parameters['rframes'][n][0])

    # Get relaxation and kinetics
    R = relaxation(spin_system)
    K = kinetics(spin_system)

    # Get the averaging grid
    grid_path = os.path.join(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'] + '.mat')
    sph_grid = matload(grid_path)

    # Store the grid in both the local and caller's parameters dicts
    parameters['sph_grid'] = sph_grid
    caller_parameters['sph_grid'] = sph_grid

    # Assign local variables
    alphas = sph_grid['alphas'].ravel()
    betas = sph_grid['betas'].ravel()
    gammas = sph_grid['gammas'].ravel()
    weights = sph_grid['weights'].ravel()

    # Reject two-angle powder grids in the Hilbert space route
    if spin_system['bas']['formalism'] in ('zeeman-hilb', 'zeeman-wavef') and weights.size > 1 and np.all(alphas == 0):
        raise ValueError('Hilbert space rotor stacks require a three-angle spherical grid.')

    # Project into the Fokker-Planck space in Liouville formalisms
    if spin_system['bas']['formalism'] in ('sphten-liouv', 'zeeman-liouv'):
        # Project relaxation and kinetics
        if use_poly:
            R = Polyadic([[Opium(spc_dim, 1), R]])
            K = Polyadic([[Opium(spc_dim, 1), K]])
        else:
            R = sps.kron(sps.eye(spc_dim, format='csc'), R)
            K = sps.kron(sps.eye(spc_dim, format='csc'), K)

        # Project the initial state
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

        # Project the coil state: same coil everywhere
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

    # Inform the user and silence the output
    prev_setting = spin_system['sys']['output']
    report(spin_system, 'powder simulation with ' + num2str(len(weights)) + ' orientations.')
    if not parameters.get('verbose', 0):
        report(spin_system, 'pulse sequence silenced to avoid excessive output.')
        spin_system['sys']['output'] = 'hush'

    # Powder averaged spectrum
    ans_array = parfor(
        _doublerot_algorithm,
        range(len(weights)),
        (
            alphas,
            betas,
            gammas,
            spin_system,
            parameters,
            H,
            Q,
            C,
            R,
            K,
            npoints_total,
            phases_outer,
            phases_inner,
            phi_outer,
            theta_outer,
            phi_inner,
            theta_inner,
            M,
            use_poly,
            pulse_sequence,
        ),
        serial=parameters.get('serial', False),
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
            # DIV: 0d70b82946c019decc00f5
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

    return answer


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for doublerot."""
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
    """Consistency enforcement for doublerot inputs."""

    # Wavefunctions cannot represent thermal equilibria
    if spin_system['bas']['formalism'] == 'zeeman-wavef' and 'iso_eq' in parameters.get('needs', []):
        raise ValueError('thermal equilibrium state cannot be represented by a wavefunction.')

    # Rotor ranks
    if 'rank_outer' not in parameters:
        raise ValueError('parameters.rank_outer subfield must be present.')
    if (
        not isinstance(parameters['rank_outer'], (int, float, np.integer, np.floating))
        or not np.isreal(parameters['rank_outer'])
        or parameters['rank_outer'] % 1 != 0
        or parameters['rank_outer'] < 0
    ):
        raise ValueError('parameters.rank_outer must be a positive real integer.')

    if 'rank_inner' not in parameters:
        raise ValueError('parameters.rank_inner subfield must be present.')
    if (
        not isinstance(parameters['rank_inner'], (int, float, np.integer, np.floating))
        or not np.isreal(parameters['rank_inner'])
        or parameters['rank_inner'] % 1 != 0
        or parameters['rank_inner'] < 0
    ):
        raise ValueError('parameters.rank_inner must be a positive real integer.')

    # Spinning rates
    if 'rate_outer' not in parameters:
        raise ValueError('parameters.rate_outer subfield must be present.')
    if not isinstance(parameters['rate_outer'], (int, float, np.integer, np.floating)) or not np.isreal(
        parameters['rate_outer']
    ):
        raise ValueError('parameters.rate_outer must be a real number.')

    if 'rate_inner' not in parameters:
        raise ValueError('parameters.rate_inner subfield must be present.')
    if not isinstance(parameters['rate_inner'], (int, float, np.integer, np.floating)) or not np.isreal(
        parameters['rate_inner']
    ):
        raise ValueError('parameters.rate_inner must be a real number.')

    # Spinning axes: a row of three is a flat sequence of three or a (1, 3) array
    if 'axis_outer' not in parameters:
        raise ValueError('parameters.axis_outer subfield must be present.')
    axis = parameters['axis_outer']
    if not isnumeric(axis) or not np.isrealobj(axis) or np.asarray(axis).shape not in ((3,), (1, 3)):
        raise ValueError('parameters.axis_outer must be a row vector of three real numbers.')

    if 'axis_inner' not in parameters:
        raise ValueError('parameters.axis_inner subfield must be present.')
    axis = parameters['axis_inner']
    if not isnumeric(axis) or not np.isrealobj(axis) or np.asarray(axis).shape not in ((3,), (1, 3)):
        raise ValueError('parameters.axis_inner must be a row vector of three real numbers.')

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
    if not isinstance(parameters['needs'], list) or any(not isinstance(n, str) for n in parameters['needs']):
        raise ValueError('parameters.needs must be a list of character strings.')
    if any(n not in ('iso_eq',) for n in parameters['needs']):
        raise ValueError("parameters.needs may only contain 'iso_eq' in this context.")
