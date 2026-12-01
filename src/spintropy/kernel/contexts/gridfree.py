"""
Fokker-Planck magic angle spinning and SLE context. Generates a Liouvil-
lian superoperator and passes it on to the pulse sequence function, which
should be supplied as a handle. Syntax:

    answer = gridfree(spin_system, pulse_sequence, parameters, assumptions)

Parameters:

    pulse_sequence - a callable (function handle) to one of the pulse
                     sequences located in the experiments directory

    assumptions    - is a string that would be passed to assume()
                     when the Hamiltonian is built

    parameters     - a dictionary with the following keys:

         ['rate']      - spinning rate in Hz. Positive numbers
                         for JEOL, negative for Varian and Bruker
                         due to different rotation directions.

         ['axis']      - spinning axis, given as a normalized
                         3-element vector

         ['spins']     - a list giving the spins that
                         the pulse sequence involves, e.g.
                         ['1H', '13C']

         ['offset']    - a list giving transmitter off-
                         sets in Hz on each of the spins listed
                         in parameters['spins'] list

         ['max_rank']  - maximum D-function rank to retain in
                         the solution (increase till conver-
                         gence is achieved, approximately
                         equal to the number of spinning si-
                         debands in the spectrum)

         ['tau_c']     - correlation times (in seconds) for rotational
                         diffusion. Single number for isotropic rotati-
                         onal diffusion, and a symmetric positive defi-
                         nite 3x3 correlation time tensor for anisotro-
                         pic rotational diffusion; the rotational dif-
                         fusion tensor is inv(6*tau_c).

         ['add_terms'] - optional list of two-element lists
                         [c, A]; each term c*A is added to the iso-
                         tropic spin Hamiltonian after the frequency
                         offsets have been applied

         ['*']         - additional keys may be required by your
                         pulse sequence - check its documentation page

The parameters dictionary is passed to the pulse sequence with the follo-
wing additional parameters set:

    parameters['spc_dim'] - matrix dimension for the spatial
                            dynamics subspace

    parameters['spn_dim'] - matrix dimension for the spin
                            dynamics subspace

Outputs:

    this context function returns the powder average of whatever it
    is that the pulse sequence returns

Note: the choice of the Wigner D function rank truncation level depends
      on the spinning rate (the slower the spinning, the greater ranks are
      required).

Note: rotational correlation times for SLE go into parameters['tau_c'], not
      inter['tau_c'] (the latter is only used by the Redfield theory module).

Note: the state projector assumes a powder -- single crystal MAS is not
      currently supported.

Note: perturbative corrections to the rotating frame transformation are
      not supported - use singlerot if you need them.

Translated from gridfree.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gridfree.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy import (
    report,
    banner,
    assume,
    hamiltonian,
    frqoffset,
    equilibrium,
    relaxation,
    kinetics,
    sle_operators,
    Polyadic,
    clean_up,
    num2str,
)


def gridfree(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> object:
    """
    Fokker-Planck MAS and SLE context.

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
    answer : varies
        Whatever the pulse sequence returns.
    """

    # Show the banner
    banner(spin_system, 'sequence_banner')

    # Shallow copy, so that the work below does not write into the caller's dict
    parameters = dict(parameters)

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, pulse_sequence, parameters, assumptions)

    # Report to the user
    report(spin_system, 'building the Liouvillian...')

    # Set the assumptions
    spin_system = assume(spin_system, assumptions)

    # Get the Hamiltonian
    H, Q = hamiltonian(spin_system, compute_aniso=True)

    # Detect non-empty spherical ranks
    int_ranks = []
    for r in range(1, len(Q) + 1):
        blocks = [block for row in Q[r - 1] for block in row]
        if any((block.nnz if sps.issparse(block) else np.count_nonzero(block)) for block in blocks):
            int_ranks.append(r)
    report(spin_system, 'non-empty spherical ranks in Q: ' + num2str(int_ranks))

    # Warn about spatially truncated interaction ranks
    if any(r > parameters['max_rank'] for r in int_ranks):
        report(spin_system, 'WARNING - max_rank is below an interaction rank, its anisotropy is truncated.')

    # Get spatial operators
    Lx, Ly, Lz, D, _ = sle_operators(parameters['max_rank'], int_ranks)

    # Apply offsets
    H = frqoffset(spin_system, H, parameters)

    # Add user-specified operators
    if 'add_terms' in parameters:
        for term in parameters['add_terms']:
            # DIV: 95a02893e98c2c2ec23b1c
            coeff, term_op = term[0], term[1]
            H = H + np.asarray(coeff).reshape(-1)[0] * term_op

    # Compute isotropic thermal equilibrium
    if 'iso_eq' in parameters.get('needs', []):
        report(spin_system, 'WARNING - thermal equilibrium uses the isotropic Hamiltonian.')
        if 'rho0' in parameters:
            report(spin_system, 'WARNING - user-specified initial condition has been ignored.')
        H_temp, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
        parameters['rho0'] = equilibrium(spin_system, H_temp)

    # Get relaxation and kinetics
    R = relaxation(spin_system)
    K = kinetics(spin_system)

    # Get problem dimensions
    spc_dim = Lx.shape[0]
    parameters['spc_dim'] = spc_dim
    spn_dim = H.shape[0]
    parameters['spn_dim'] = spn_dim

    # Inform the user
    report(spin_system, 'spin space problem dimension    ' + num2str(spn_dim))
    report(spin_system, 'lab space space dimension       ' + num2str(spc_dim))
    report(spin_system, 'Fokker-Planck problem dimension ' + num2str(spn_dim * spc_dim))

    # Project isotropic parts
    H_poly = Polyadic([[sps.eye(spc_dim, format='csc'), H]])
    R_poly = Polyadic([[sps.eye(spc_dim, format='csc'), R]])
    K_poly = Polyadic([[sps.eye(spc_dim, format='csc'), K]])

    # Add anisotropic parts of every non-empty rank
    for r in int_ranks:
        for k in range(2 * r + 1):
            for m in range(2 * r + 1):
                H_poly = H_poly + Polyadic([[D[r - 1][k][m], Q[r - 1][k][m]]])

    # Rotation operator
    if 'rate' in parameters and abs(parameters['rate']) > 0:
        # Normalize axis vector
        spinning_axis = np.asarray(parameters['axis'], dtype=float)
        spinning_axis = spinning_axis / np.linalg.norm(spinning_axis)

        # Report to the user
        report(spin_system, 'spinning axis ort: ' + np.array2string(spinning_axis))
        report(spin_system, 'spinning rate: ' + num2str(parameters['rate']) + ' Hz')

        # Build rotation operator
        Hr = 2 * np.pi * parameters['rate'] * (spinning_axis[0] * Lx + spinning_axis[1] * Ly + spinning_axis[2] * Lz)

        # Add rotation operator
        H_poly = H_poly + Polyadic([[Hr, sps.eye(spn_dim, format='csc')]])

    # Diffusion operator
    if 'tau_c' in parameters:
        # Build diffusion operator
        tau_c = parameters['tau_c']
        if np.asarray(tau_c).size == 1:
            # Isotropic rotational diffusion
            diff_iso = 1.0 / (6.0 * np.asarray(tau_c).reshape(-1)[0])
            Rd = diff_iso * (Lx @ Lx + Ly @ Ly + Lz @ Lz)

        elif np.asarray(tau_c).shape == (3, 3):
            # Anisotropic rotational diffusion
            dten = np.linalg.inv(6.0 * np.asarray(tau_c))
            Rd = (
                dten[0, 0] * Lx @ Lx
                + dten[0, 1] * Lx @ Ly
                + dten[0, 2] * Lx @ Lz
                + dten[1, 0] * Ly @ Lx
                + dten[1, 1] * Ly @ Ly
                + dten[1, 2] * Ly @ Lz
                + dten[2, 0] * Lz @ Lx
                + dten[2, 1] * Lz @ Ly
                + dten[2, 2] * Lz @ Lz
            )

        else:
            # Complain and bomb out
            raise ValueError('invalid correlation time specification.')

        # Add diffusion operator
        R_poly = R_poly - Polyadic([[Rd, sps.eye(spn_dim, format='csc')]])

    # Inflate polyadics if necessary
    if 'polyadic' not in spin_system['sys'].get('enable', []):
        H_poly = clean_up(
            spin_system,
            H_poly.inflate(),
            spin_system['tols']['liouv_zero'],
        )
        R_poly = clean_up(
            spin_system,
            R_poly.inflate(),
            spin_system['tols']['liouv_zero'],
        )
        K_poly = clean_up(
            spin_system,
            K_poly.inflate(),
            spin_system['tols']['liouv_zero'],
        )

    # Inform the user
    report(spin_system, 'Liouvillian assembly complete.')

    # Project initial and detection states into D[0,0,0]
    P = sps.csc_matrix(([1.0], ([0], [0])), shape=(spc_dim, 1))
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

    # Report to the user
    report(spin_system, 'running the pulse sequence...')

    # Call the pulse sequence
    answer = pulse_sequence(
        spin_system,
        parameters,
        H_poly,
        R_poly,
        K_poly,
    )

    return answer


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for gridfree."""
    if 'offset' not in parameters:
        report(spin_system, 'parameters.offset field not set, assuming zero offsets.')
        parameters['offset'] = np.zeros(len(parameters['spins']))
    if 'verbose' not in parameters:
        report(spin_system, 'parameters.verbose field not set, silencing array operations.')
        parameters['verbose'] = 0
    if 'needs' not in parameters:
        parameters['needs'] = []
    return parameters


def _grumble(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> None:
    """Consistency enforcement for gridfree inputs."""

    # Rotating frames
    if 'rframes' in parameters:
        raise ValueError('numerical rotating frame transformation is not supported by SLE formalism.')

    # Spherical grid
    if 'grid' in parameters:
        raise ValueError('spherical integration is a part of the SLE formalism, this parameter is unnecessary.')

    # Formalism
    if spin_system['bas']['formalism'] not in ('zeeman-liouv', 'sphten-liouv'):
        raise ValueError('this function is only available in Liouville space.')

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
    if 'rate' in parameters:
        if (
            not isinstance(parameters['rate'], (int, float, np.integer, np.floating))
            or not np.isreal(parameters['rate'])
            or not np.isfinite(parameters['rate'])
        ):
            raise ValueError('parameters.rate must be a finite real number.')

    # Spinning axis
    if 'axis' in parameters:
        axis = np.asarray(parameters['axis'])
        if (
            not np.issubdtype(axis.dtype, np.number)
            or not np.isrealobj(axis)
            or axis.size != 3
            or not np.all(np.isfinite(axis))
            or np.linalg.norm(axis.astype(float).ravel(), 2) == 0
        ):
            raise ValueError('parameters.axis must be a row vector of three finite real numbers with a non-zero norm.')
    elif 'rate' in parameters and abs(parameters['rate']) > 0:
        raise ValueError('a non-zero parameters.rate requires parameters.axis to be specified.')

    # Check rotational correlation time
    if 'tau_c' in parameters:
        tau_c = np.asarray(parameters['tau_c'])
        if not np.isrealobj(tau_c):
            raise ValueError('parameters.tau_c must have real elements.')
        if tau_c.size != 1 and tau_c.size != 9:
            raise ValueError('parameters.tau_c must be a scalar or a 3x3 matrix.')
        if tau_c.size == 1 and tau_c.reshape(-1)[0] <= 0:
            raise ValueError('parameters.tau_c must be positive.')
        if tau_c.shape == (3, 3):
            tau_c_asym = np.linalg.norm(tau_c - tau_c.T, 'fro')
            if tau_c_asym > 1e-12 * np.linalg.norm(tau_c, 'fro') or np.any(
                np.linalg.eigvalsh((tau_c + tau_c.T) / 2) <= 0
            ):
                raise ValueError('3x3 parameters.tau_c must be symmetric positive definite.')

    # Check user-specified Hamiltonian terms
    if 'add_terms' in parameters:
        if not isinstance(parameters['add_terms'], list):
            raise ValueError('parameters.add_terms must be a cell array of two-element cell arrays.')
        spn_dim = spin_system['bas']['basis'].shape[0]
        for term in parameters['add_terms']:
            if not isinstance(term, list) or len(term) != 2:
                raise ValueError('each element of parameters.add_terms must be a two-element cell array.')
            coeff = np.asarray(term[0])
            if not np.issubdtype(coeff.dtype, np.number) or coeff.size != 1 or not np.all(np.isfinite(coeff)):
                raise ValueError('the first element of each parameters.add_terms cell must be a finite numeric scalar.')
            term_op = term[1] if sps.issparse(term[1]) else np.atleast_2d(np.asarray(term[1]))
            if (
                not np.issubdtype(term_op.dtype, np.number)
                or term_op.shape[0] != spn_dim
                or term_op.shape[1] != spn_dim
            ):
                raise ValueError(
                    'the second element of each parameters.add_terms cell must be '
                    'a numeric matrix with the dimension of the spin state space.'
                )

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

    # Needs
    if not isinstance(parameters['needs'], list) or not all(isinstance(n, str) for n in parameters['needs']):
        raise ValueError('parameters.needs must be a list of character strings.')
    if any(n not in ('iso_eq',) for n in parameters['needs']):
        raise ValueError("parameters.needs may only contain 'iso_eq' in this context.")
