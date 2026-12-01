"""
Drift Hamiltonians under magic angle spinning, resolved in rotor
phase, for every combination of a two-angle powder grid orienta-
tion and an initial rotor phase. The Hamiltonian is taken to se-
cond order in the rotating frame of the nucleus, and is held
constant within each rotor phase tick. Syntax:

             drifts=mas_drifts(spin_system,parameters)

Parameters:

   parameters.spins    - the nucleus, a cell array with one
                         isotope string, e.g. {'27Al'}

   parameters.axis     - spinning axis, a normalised row
                         vector with three elements

   parameters.grid     - two-angle powder grid name; the grid
                         must have uniform weights because the
                         ensemble average in optimcon is unweighted

   parameters.n_ticks  - rotor phase ticks per rotor period

   parameters.n_phases - number of initial rotor phases, must
                         be a divisor of parameters.n_ticks

   parameters.n_slices - number of ticks in the pulse

Outputs:

   drifts   - list over the ensemble, grid orientations in
              the outer index and initial rotor phases in the in-
              ner index; each element is a list of n_slices
              Hamiltonian matrices, one per tick of the pulse

Note: the crystallite orientation uses all three Euler angles of the
      grid, as in singlerot(); two-angle grids keep the azimuth in
      the third angle and have zero first angles, which the rotor
      phase then supplies. The spin system must carry laboratory
      frame assumptions, call assume() first.

Translated from mas_drifts.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mas_drifts.m

"""

from __future__ import annotations

import os

import numpy as np
import scipy.sparse as sps

from spintropy import carrier, hamiltonian, matload, parfor, rotframe, wigner


def mas_drifts(spin_system: dict, parameters: dict) -> list:
    """Rotor phase resolved drift Hamiltonians under magic angle spinning."""

    # Check consistency
    _grumble(spin_system, parameters)

    # Get the laboratory frame Hamiltonian
    # DIV: da6fa469e31bc5250b64f9
    H, Q = hamiltonian(spin_system, compute_aniso=True)

    # Get the carrier Hamiltonian
    C = carrier(spin_system, parameters['spins'][0])

    # Load the spherical integration grid
    grid_path = os.path.join(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'])
    sph_grid = matload(grid_path)
    alphas = sph_grid['alphas'].ravel()
    betas = sph_grid['betas'].ravel()
    gammas = sph_grid['gammas'].ravel()
    weights = sph_grid['weights'].ravel()

    # Uniformly weighted grids only, the ensemble average is unweighted
    if np.any(np.abs(weights - weights[0]) > 1e-12):
        raise ValueError('the powder grid must have uniform weights.')

    # Get rotor axis orientation
    # DIV: a153158f95ddf33b587265
    rotor_phi = np.arctan2(parameters['axis'][1], parameters['axis'][0])
    rotor_theta = np.pi / 2 - np.arctan2(
        parameters['axis'][2], np.sqrt(parameters['axis'][0] ** 2 + parameters['axis'][1] ** 2)
    )

    # Rotor phases at tick midpoints
    rotor_phases = 2 * np.pi * (np.arange(1, parameters['n_ticks'] + 1) - 0.5) / parameters['n_ticks']

    # Tick shift between initial rotor phases
    tick_shift = parameters['n_ticks'] // parameters['n_phases']

    # Silence the workers
    # DIV: 175f221de8f0234a04a6e8
    spin_system = dict(spin_system)
    spin_system['sys'] = dict(spin_system['sys'])
    spin_system['sys']['output'] = 'hush'

    # Parallel loop over grid orientations
    # DIV: 207707c6d35629122282e9
    n_orients = alphas.size
    orient_drifts = parfor(
        _orient_drifts,
        range(n_orients),
        (spin_system, H, Q, C, alphas, betas, gammas, rotor_phi, rotor_theta, rotor_phases, parameters, tick_shift),
    )

    # Concatenate the ensemble
    # KEEP: 9619f509e84e3fa8c1d8e3
    drifts = [member for members in orient_drifts for member in members]

    return drifts


def _orient_drifts(
    n: int,
    spin_system: dict,
    H,
    Q: list,
    C,
    alphas: np.ndarray,
    betas: np.ndarray,
    gammas: np.ndarray,
    rotor_phi: float,
    rotor_theta: float,
    rotor_phases: np.ndarray,
    parameters: dict,
    tick_shift: int,
) -> list:
    """One grid orientation of the rotor phase resolved drift stack:
    the parfor loop body of mas_drifts."""

    # Preallocate the rotor stack
    stack: list = [None] * parameters['n_ticks']

    # Loop over rotor phase ticks
    for k in range(parameters['n_ticks']):
        # Start with the isotropic part
        stack[k] = H

        # Loop over spherical ranks
        for r in range(1, len(Q) + 1):
            # Compute crystallite orientation
            D_mol2rot = wigner(r, alphas[n], betas[n], gammas[n])

            # Compute rotor axis tilt
            D_lab2rot = wigner(r, rotor_phi, rotor_theta, 0)

            # Compute rotor rotation
            D_rotor = wigner(r, 0, 0, rotor_phases[k])

            # Compose rotations
            D_comp = D_lab2rot @ D_rotor @ D_mol2rot

            # Build the anisotropic part
            for p in range(2 * r + 1):
                for q in range(2 * r + 1):
                    stack[k] = stack[k] + D_comp[p, q] * Q[r - 1][p][q]

        # Second order rotating frame transformation
        Hr = rotframe(spin_system, C, (stack[k] + stack[k].conj().T) / 2, parameters['spins'][0], 2)
        stack[k] = Hr.toarray() if sps.issparse(Hr) else np.asarray(Hr)

    # Slice the rotor stack for each initial rotor phase
    members: list = [None] * parameters['n_phases']
    for j in range(parameters['n_phases']):
        tick_idx = (np.arange(parameters['n_slices']) + j * tick_shift) % parameters['n_ticks']
        members[j] = [stack[i] for i in tick_idx]

    return members


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Consistency enforcement for mas_drifts."""

    if 'spins' not in parameters:
        raise ValueError('the nucleus must be specified in parameters.spins field.')
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError('parameters.spins must be a cell array with one isotope string.')
    if parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError('the isotope specified in parameters.spins is not present in the system.')
    if 'axis' not in parameters:
        raise ValueError('spinning axis must be specified in parameters.axis field.')
    axis = np.asarray(parameters['axis'])
    if (
        not np.issubdtype(axis.dtype, np.number)
        or np.iscomplexobj(axis)
        or axis.ndim != 1
        or axis.size != 3
        or not np.all(np.isfinite(axis))
        or abs(np.linalg.norm(axis) - 1) > 1e-6
    ):
        raise ValueError('parameters.axis must be a normalised row vector with three finite real elements.')
    if 'grid' not in parameters:
        raise ValueError('powder grid must be specified in parameters.grid field.')
    if not isinstance(parameters['grid'], str):
        raise ValueError('parameters.grid must be a character string.')
    if 'n_ticks' not in parameters:
        raise ValueError('ticks per rotor period must be specified in parameters.n_ticks field.')
    if (
        not isinstance(parameters['n_ticks'], (int, np.integer))
        or isinstance(parameters['n_ticks'], bool)
        or parameters['n_ticks'] < 1
    ):
        raise ValueError('parameters.n_ticks must be a positive integer.')
    if 'n_phases' not in parameters:
        raise ValueError('number of initial rotor phases must be specified in parameters.n_phases field.')
    if (
        not isinstance(parameters['n_phases'], (int, np.integer))
        or isinstance(parameters['n_phases'], bool)
        or parameters['n_phases'] < 1
        or parameters['n_ticks'] % parameters['n_phases'] != 0
    ):
        raise ValueError('parameters.n_phases must be a positive integer divisor of parameters.n_ticks.')
    if 'n_slices' not in parameters:
        raise ValueError('number of pulse slices must be specified in parameters.n_slices field.')
    if (
        not isinstance(parameters['n_slices'], (int, np.integer))
        or isinstance(parameters['n_slices'], bool)
        or parameters['n_slices'] < 1
    ):
        raise ValueError('parameters.n_slices must be a positive integer.')
