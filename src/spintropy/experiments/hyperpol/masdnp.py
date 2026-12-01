"""
Magic angle spinning DNP simulation, returning the rotor period
averaged steady state magnetization. This function takes a lot
of inspiration from the code donated by Fred Mentink, please ci-
te Fred's papers if you are using it.

Syntax:

    dnp = masdnp(spin_system, parameters)

Parameters:

    parameters['spins']      - the spins to microwave (list of strings)
    parameters['rate']       - spinning rate, Hz
    parameters['axis']       - spinning axis direction vector (list of 3)
    parameters['max_rank']   - rotor discretization grid rank
    parameters['mw_pwr']     - microwave power, rad/s
    parameters['mw_frq']     - microwave frequency, Hz
    parameters['mw_time']    - microwave irradiation duration before the
                               average magnetisation is computed, seconds
    parameters['grid']       - the name of the spherical averaging grid
    parameters['coil']       - detection state
    parameters['verbose']    - set this to True to enable diagnostic output

Outputs:

    dnp - enhancement of the user-specified state relative to
          the thermal equilibrium

Note: increase the rotor rank and the spherical grid size until
      the answer stops changing. You will likely need huge values
      for both parameters.

Note: this function must be called directly, without a context
      wrapper.

Translated from masdnp.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    fmentink@magnet.fsu.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=masdnp.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.linalg as la

from spintropy import matload
from spintropy import (
    operator,
    spin,
    relaxation,
    equilibrium,
    hamiltonian,
    assume,
    propagator,
    evolution,
    step,
    report,
    rotor_stack,
    parfor,
    num2str,
)
from spintropy.kernel.backend import to_cpu


def _masdnp_algorithm(n, alphas, betas, gammas, weights, spin_system, parameters, Hmw, R, rho_eq):
    """One powder grid orientation."""

    # Set the current orientation
    localpar = dict(parameters)
    localpar['orientation'] = [alphas[n], betas[n], gammas[n]]
    localpar['masframe'] = 'rotor'
    localpar['rframes'] = []

    # Rotor stack generation
    H_stack, _ = rotor_stack(spin_system, localpar, 'esr')
    nsteps = len(H_stack)
    dt = 1 / (nsteps * localpar['rate'])

    # Rotor period integration
    dim = H_stack[0].shape[0]
    P = sps.eye(dim, format='csc')
    for k in range(nsteps):
        P = propagator(spin_system, H_stack[k] + localpar['mw_pwr'] * Hmw + 1j * R, dt) @ P

    # Effective rotor period Liouvillian
    if sps.issparse(P):
        P_dense = P.toarray()
    else:
        P_dense = np.asarray(P)
    L_eff = 1j * localpar['rate'] * la.logm(P_dense)

    # Evolve for the equilibration time
    rho_st = evolution(spin_system, L_eff, None, rho_eq, parameters['mw_time'], 1, 'final')

    # Rotor period trajectory
    rho_eq_arr = rho_eq.toarray().ravel() if sps.issparse(rho_eq) else np.asarray(rho_eq).ravel()
    rho_traj = np.zeros((len(rho_eq_arr), nsteps), dtype=complex)
    rho_st_dense = rho_st.toarray() if sps.issparse(rho_st) else rho_st
    rho_traj[:, 0] = np.asarray(rho_st_dense).ravel()
    for k in range(1, nsteps):
        # Each state is gathered as it is stored into the host trajectory
        # DIV: 46025eb70fe308d388ebc4
        rho_k = to_cpu(
            step(spin_system, H_stack[k] + localpar['mw_pwr'] * Hmw + 1j * R, rho_traj[:, k - 1].reshape(-1, 1), dt)
        )
        rho_traj[:, k] = rho_k.toarray().ravel() if sps.issparse(rho_k) else np.asarray(rho_k).ravel()

    # Enhancement factor
    coil = localpar['coil']
    Hz_dnp = np.mean(coil.conj().T @ rho_traj)
    Hz_eq = coil.conj().T @ rho_eq
    return weights[n] * Hz_dnp / Hz_eq


def masdnp(spin_system: dict, parameters: dict) -> complex:
    """MAS DNP simulation returning rotor-averaged steady state."""

    # Check consistency
    _grumble(spin_system, parameters)

    # Work on copies, so that neither the offset nor the silenced output reaches the caller
    parameters = dict(parameters)
    spin_system = dict(spin_system)
    spin_system['sys'] = dict(spin_system['sys'])

    # Convert microwave frequency into offset
    parameters['offset'] = parameters['mw_frq'] - spin_system['inter']['magnet'] * spin(parameters['spins'][0])[1] / (
        2 * np.pi
    )

    # Microwave operator
    Hmw = (
        operator(spin_system, 'L+', parameters['spins'][0]) + operator(spin_system, 'L-', parameters['spins'][0])
    ) / 2

    # Relaxation superoperator
    R = relaxation(spin_system)

    # Thermal equilibrium state
    H_eq, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
    rho_eq = equilibrium(spin_system, H_eq)

    # Get the averaging grid
    import os

    grid_path = os.path.join(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'] + '.mat')
    sph_grid = matload(grid_path)

    weights = sph_grid['weights'].ravel()
    alphas = sph_grid['alphas'].ravel()
    betas = sph_grid['betas'].ravel()
    gammas = sph_grid['gammas'].ravel()

    # Inform the user
    report(spin_system, f'powder average being computed over {num2str(len(weights))} orientations.')
    if not parameters['verbose']:
        report(spin_system, 'pulse sequence silenced to avoid excessive output.')
        spin_system['sys']['output'] = 'hush'

    # Get the answer going
    dnp = 0.0 + 0.0j

    # Loop over the grid weights
    dnp = parfor(
        _masdnp_algorithm,
        range(len(weights)),
        (alphas, betas, gammas, weights, spin_system, parameters, Hmw, R, rho_eq),
        reduction=lambda a, b: a + b,
        initial=dnp,
    )

    return dnp


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Consistency enforcement."""

    if spin_system['bas']['formalism'] not in ('zeeman-liouv', 'sphten-liouv'):
        raise ValueError('this function is only available in Liouville space.')

    if 'max_rank' not in parameters:
        raise ValueError("parameters['max_rank'] subfield must be present.")
    mr = parameters['max_rank']
    if not np.isreal(mr) or mr % 1 != 0 or mr < 0:
        raise ValueError("parameters['max_rank'] must be a positive real integer.")

    if 'rate' not in parameters:
        raise ValueError("parameters['rate'] subfield must be present.")
    rt = parameters['rate']
    if not np.isreal(rt) or not np.isscalar(rt) or not np.isfinite(rt) or rt <= 0:
        raise ValueError("parameters['rate'] must be a positive real scalar.")

    if 'axis' not in parameters:
        raise ValueError("parameters['axis'] subfield must be present.")
    ax = np.asarray(parameters['axis'])
    if not np.isrealobj(ax) or ax.size != 3:
        raise ValueError("parameters['axis'] must be a vector of three real numbers.")

    if 'spins' not in parameters:
        raise ValueError("parameters['spins'] variable must be specified.")
    if not parameters['spins']:
        raise ValueError("parameters['spins'] variable cannot be empty.")
    spins = parameters['spins']
    if not isinstance(spins, list):
        raise ValueError("parameters['spins'] variable must be a list.")
    if not all(isinstance(s, str) for s in spins):
        raise ValueError("all elements of parameters['spins'] list must be strings.")
    for s in spins:
        if s not in spin_system['comp']['isotopes']:
            raise ValueError("parameters['spins'] refers to a spin that is not present in the system.")

    if 'grid' not in parameters:
        raise ValueError("spherical averaging grid must be specified in parameters['grid'] variable.")
    if not parameters['grid']:
        raise ValueError("parameters['grid'] variable cannot be empty.")
    if not isinstance(parameters['grid'], str):
        raise ValueError("parameters['grid'] variable must be a character string.")

    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")

    if 'mw_pwr' not in parameters:
        raise ValueError("microwave power must be specified in parameters['mw_pwr'] field.")
    mp = parameters['mw_pwr']
    if not np.isreal(mp) or not np.isscalar(mp) or mp < 0:
        raise ValueError("parameters['mw_pwr'] must be a non-negative real scalar.")

    if 'mw_frq' not in parameters:
        raise ValueError("microwave frequency must be specified in parameters['mw_frq'] field.")
    mf = parameters['mw_frq']
    if not np.isreal(mf) or not np.isscalar(mf):
        raise ValueError("parameters['mw_frq'] must be a real scalar.")

    if 'mw_time' not in parameters:
        raise ValueError("microwaving time must be specified in parameters['mw_time'] field.")
    mt = parameters['mw_time']
    if not np.isreal(mt) or not np.isscalar(mt) or mt < 0:
        raise ValueError("parameters['mw_time'] must be a non-negative real scalar.")

    if 'verbose' not in parameters:
        raise ValueError("diagnostic output flag must be specified in parameters['verbose'] variable.")
    vb = parameters['verbose']
    if not np.isreal(vb) or not np.isscalar(vb):
        raise ValueError("parameters['verbose'] must be a real scalar.")
