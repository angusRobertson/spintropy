"""
Returns a rotor stack of Liouvillians or Hamiltonians. The stack is
needed for the traditional style calculation of MAS dynamics. Syntax:

    L, rotor_phases = rotor_stack(spin_system, parameters, assumptions)

Parameters:

    parameters['axis']        - spinning axis, given as a normalized
                                3-element vector

    parameters['offset']      - a list giving transmitter offsets in Hz
                                on each of the spins listed in
                                parameters['spins']

    parameters['spins']       - a list giving the spins that the offsets
                                refer to, e.g. ['1H', '13C']

    parameters['max_rank']    - maximum harmonic rank to retain in the
                                solution (increase till convergence is
                                achieved, approximately equal to the
                                number of spinning sidebands)

    parameters['rframes']     - rotating frame specification, e.g.
                                [['13C', 2], ['14N', 3]] requests second
                                order rotating frame transformation with
                                respect to carbon-13 and third order with
                                respect to nitrogen-14

    parameters['orientation'] - the orientation of the spin system at
                                rotor phase zero, a list of three Euler
                                angles in radians

    parameters['masframe']    - the frame in which the rotations are
                                applied:
                                  'magnet' - initial orientation in the
                                             lab frame
                                  'rotor'  - initial orientation in the
                                             rotor frame

    assumptions               - assumption set string to be used in
                                generating the Hamiltonian and validating
                                numerical rotating frames, regardless of
                                prior assumptions on the input object. The
                                spins in parameters['rframes'] must remain
                                in the laboratory frame under this set;
                                already-rotating spins are rejected by
                                rotframe.py. Numerical frames for
                                carrier-free se_dnp_h+, se_dnp_h-, and
                                se_dnp_h0 components are not implemented.
                                See assume.py

Outputs:

    L             - a list of Hamiltonian or Liouvillian matrices,
                    one for each tick of the rotor

    rotor_phases  - rotor phases at each tick, radians

Note: relaxation and chemical kinetics are not included.

Translated from rotor_stack.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rotor_stack.m

"""

from __future__ import annotations

import numpy as np

from spintropy import hamiltonian, assume, frqoffset, carrier, wigner, fourdif, clean_up, rotframe, parfor, isnumeric


def _rotor_stack_algorithm(n, H, Q, C, spin_system, parameters, rotor_phi, rotor_theta, rotor_phases):
    """One rotor phase, the body of the parallel loop over the rotor phases."""

    # Get the block started
    L_n = H

    # Loop over spherical ranks
    for r in range(len(Q)):
        # Actual spherical rank, the list Q starting at rank 1
        rank = r + 1

        # Compute rotor axis tilt
        D_rot2lab = wigner(rank, +rotor_phi, +rotor_theta, 0)
        D_lab2rot = wigner(rank, 0, -rotor_theta, -rotor_phi)

        # Compute the initial crystallite orientation
        D_initial = wigner(
            rank, parameters['orientation'][0], parameters['orientation'][1], parameters['orientation'][2]
        )

        # Compute rotor rotation
        D_rotor = wigner(rank, 0, 0, rotor_phases[n])

        # Decide the reference frame
        if parameters['masframe'] == 'magnet':
            # Compose rotations
            D = D_rot2lab @ D_rotor @ D_lab2rot @ D_initial

        elif parameters['masframe'] == 'rotor':
            # Compose rotations
            D = D_rot2lab @ D_rotor @ D_initial

        else:
            # Complain and bomb out
            raise ValueError('unknown MAS frame.')

        # Build the block
        dim = 2 * rank + 1
        for k in range(dim):
            for m in range(dim):
                L_n = L_n + D[k, m] * Q[r][k][m]

    # Apply interaction representations
    for k in range(len(parameters['rframes'])):
        L_sym = (L_n + L_n.conj().T) / 2
        L_n = rotframe(
            spin_system,
            C[k],
            L_sym,
            parameters['rframes'][k][0],
            parameters['rframes'][k][1],
        )

    # Clean up the result
    return clean_up(spin_system, L_n, spin_system['tols']['liouv_zero'])


def rotor_stack(spin_system: dict, parameters: dict, assumptions: str) -> tuple[list, np.ndarray]:
    """Returns a rotor stack of Liouvillians or Hamiltonians for MAS.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.
    parameters : dict
        Dictionary with keys: 'axis', 'offset', 'spins', 'max_rank',
        'rframes', 'orientation', 'masframe'.
    assumptions : str
        Assumption set applied to the spin system before the Hamiltonian is
        generated and before any numerical rotating frame is validated,
        regardless of prior assumptions on the input object.

    Returns
    -------
    tuple of (list, numpy.ndarray)
        L : list of Hamiltonian/Liouvillian matrices, one per rotor tick
        rotor_phases : rotor phases at each tick (radians)
    """

    # Check consistency
    _grumble(spin_system, parameters, assumptions)

    # The rank counts the rotor phases, and may have arrived as a whole-number float
    max_rank = int(parameters['max_rank'])

    # Apply the requested assumptions throughout the rotor and frame pipeline
    spin_system = assume(spin_system, assumptions)

    # Get the Hamiltonian
    H, Q = hamiltonian(spin_system, compute_aniso=True)

    # Apply offsets
    H = frqoffset(spin_system, H, parameters)

    # Get rotor axis orientation
    ax = parameters['axis']
    rotor_phi, rotor_theta_sph, _ = _cart2sph(ax[0], ax[1], ax[2])
    rotor_theta = np.pi / 2 - rotor_theta_sph

    # Compute rotor angles
    rotor_phases, _ = fourdif(spin_system, 2 * max_rank + 1, 1, compute_dm=False)

    # Get carrier operators
    C = [None] * len(parameters['rframes'])
    for n in range(len(parameters['rframes'])):
        C[n] = carrier(spin_system, parameters['rframes'][n][0])

    # Count the rotor phases
    n_phases = 2 * max_rank + 1

    # Build Liouvillian blocks
    L = parfor(
        _rotor_stack_algorithm,
        range(n_phases),
        (H, Q, C, spin_system, parameters, rotor_phi, rotor_theta, rotor_phases),
    )

    return L, rotor_phases


def _cart2sph(
    x: int | float | np.integer | np.floating,
    y: int | float | np.integer | np.floating,
    z: int | float | np.integer | np.floating,
) -> tuple[float, float, float]:
    """Converts Cartesian coordinates to spherical, as cart2sph does.

    Returns (azimuth, elevation, radius), the elevation measured from the xy-plane.
    """
    r = np.sqrt(x**2 + y**2 + z**2)
    azimuth = np.arctan2(y, x)
    elevation = np.arctan2(z, np.sqrt(x**2 + y**2))
    return azimuth, elevation, r


def _grumble(spin_system: dict, parameters: dict, assumptions: str) -> None:
    """Consistency enforcement for rotor_stack inputs."""

    # Spinning axis
    if 'axis' not in parameters:
        raise ValueError("parameters['axis'] subfield must be present.")
    ax = np.asarray(parameters['axis'])
    if not np.isrealobj(ax) or ax.ndim != 1 or ax.size != 3:
        raise ValueError("parameters['axis'] must be a vector of three real numbers.")

    # Offsets
    if 'offset' not in parameters:
        raise ValueError("offsets must be specified in parameters['offset'] field.")
    offset = np.atleast_1d(np.asarray(parameters['offset'] if parameters['offset'] is not None else []))
    if offset.size == 0:
        raise ValueError("parameters['offset'] variable cannot be empty.")
    if 'spins' not in parameters:
        raise ValueError("parameters['spins'] variable must be specified alongside parameters['offset'] variable.")
    if offset.size != len(parameters['spins']):
        raise ValueError("parameters['offset'] variable must have the same number of elements as parameters['spins'].")

    # Active spins
    if not parameters['spins']:
        raise ValueError("parameters['spins'] variable cannot be empty.")
    if not isinstance(parameters['spins'], list):
        raise ValueError("parameters['spins'] variable must be a list.")
    if not all(isinstance(s, str) for s in parameters['spins']):
        raise ValueError("all elements of parameters['spins'] list must be strings.")
    for s in parameters['spins']:
        if s not in spin_system['comp']['isotopes']:
            raise ValueError("parameters['spins'] refers to a spin that is not present in the system.")

    # Rotor rank
    if 'max_rank' not in parameters:
        raise ValueError("parameters['max_rank'] subfield must be present.")
    max_rank = parameters['max_rank']
    # DIV: ecfeb3eb5cc31109dc27d5
    if (
        not isinstance(max_rank, (int, float, np.integer, np.floating))
        or not isnumeric(max_rank)
        or max_rank % 1 != 0
        or max_rank < 0
    ):
        raise ValueError("parameters['max_rank'] must be a positive real integer.")

    # Initial orientation
    if 'orientation' not in parameters:
        raise ValueError("initial orientation must be specified in parameters['orientation'] variable.")
    ori = np.asarray(parameters['orientation'])
    if ori.size != 3:
        raise ValueError("parameters['orientation'] variable must be a vector with three numbers.")

    # Assumptions
    if not isinstance(assumptions, str):
        raise ValueError('assumptions argument must be a character string.')

    # Rotating frame transformations
    if 'rframes' not in parameters:
        raise ValueError("parameters['rframes'] variable must be specified.")
    if not isinstance(parameters['rframes'], list):
        raise ValueError("parameters['rframes'] must be a list.")
    for n, rf in enumerate(parameters['rframes']):
        if not isinstance(rf, list):
            raise ValueError("elements of parameters['rframes'] must be lists.")
        if len(rf) != 2:
            raise ValueError("elements of parameters['rframes'] must have exactly two sub-elements each.")
        if not isinstance(rf[0], str):
            raise ValueError("the first part of each element of parameters['rframes'] must be a string.")
        if rf[0] not in spin_system['comp']['isotopes']:
            raise ValueError("parameters['rframes'] refers to a spin that is not present in the system.")
        if not isinstance(rf[1], (int, float, np.integer, np.floating)):
            raise ValueError("the second part of each element of parameters['rframes'] must be a number.")

    # MAS frame
    if 'masframe' not in parameters:
        raise ValueError("powder averaging frame must be specified in parameters['masframe'] field.")
    if not isinstance(parameters['masframe'], str):
        raise ValueError("parameters['masframe'] must be a string.")
    if parameters['masframe'] not in ('rotor', 'magnet'):
        raise ValueError("the value of parameters['masframe'] is not recognised.")
