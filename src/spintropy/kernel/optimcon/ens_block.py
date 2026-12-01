"""
Fidelity, gradient, and Hessian contributions of one block of ensemble
cases, evaluated on the parallel pool worker that holds the drift
generators of that block. This function is called by ensemble() inside
its loop over case blocks; the per-case physics (phase cycle, offsets,
power level, waveform distortions, GRAPE) is applied here.

Syntax:

         traj, fid, grad, hess = ens_block(spin_system, drifts, control,
                                           block, waveform, n_outputs)

Parameters:

   spin_system  - frozen problem published by optimcon(), with
                  the drift generators removed

   drifts       - list of drift generators, populated at the
                  indices that the cases of this block use

   control      - live client-side control structure

   block        - zero-based index of the case block, into the
                  list spin_system['control']['worker_cases']

   waveform     - control coefficients for each control opera-
                  tor, [ncontrols x nsteps], rad/s

   n_outputs    - output level requested from ensemble(), 2 for
                  the fidelity, 3 for the gradient, 4 for the
                  Hessian

Outputs:

   traj         - list of trajectory dicts, one per case of the
                  block in block order; when control['traj_opts']
                  contains 'average', one dict holding the sum
                  over the block, or an empty list for an empty
                  block

   fid          - [n_block] array of case fidelities

   grad         - sum of the case gradients over the block, a
                  [ncontrols*nsteps] column, None unless
                  n_outputs > 2

   hess         - sum of the case Hessians over the block, a
                  [(ncontrols*nsteps)^2] column, None unless
                  n_outputs > 3

Translated from ens_block.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il
    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ens_block.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import DistortionOutputs, GrapeOutputs


def ens_block(
    spin_system: dict,
    drifts: list,
    control: dict,
    block: int | np.integer,
    waveform: np.ndarray,
    n_outputs: GrapeOutputs,
) -> tuple[list, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate one block of ensemble cases.

    Parameters
    ----------
    spin_system : dict
        Frozen problem published by `optimcon()` in
        ``spin_system['control']['invariants']``, without the drifts.
    drifts : list
        Drift generator lists, populated at the zero-based positions
        that the cases of this block use and None elsewhere.
    control : dict
        Live client-side control structure, as `ensemble()` strips it.
    block : int
        Zero-based index into ``spin_system['control']['worker_cases']``.
    waveform : np.ndarray
        Control coefficients, shape (ncontrols, nsteps).
    n_outputs : GrapeOutputs
        FIDELITY, GRADIENT or HESSIAN.

    Returns
    -------
    traj : list
        Per-case trajectory dicts in block order, or one block sum
        under the 'average' trajectory option.
    fid : np.ndarray
        Per-case fidelities in block order.
    grad : np.ndarray or None
        Block sum of the case gradients, a flat column-major vector;
        None below GrapeOutputs.GRADIENT.
    hess : np.ndarray or None
        Block sum of the case Hessians, a flat column-major vector;
        None below GrapeOutputs.HESSIAN.
    """
    # Check consistency
    _grumble(spin_system, drifts, control, block, waveform, n_outputs)

    # Lazy imports
    from spintropy import grape_hilb, grape_liouv

    # Graft live client data over the frozen worker copy, keep what only the worker holds
    # DIV: 7c1e4a9b30d685f2ae4713
    frozen = spin_system['control']
    spin_system = dict(spin_system)
    spin_system['control'] = dict(control)
    missing = sorted(set(frozen) - set(control))
    for name in missing:
        spin_system['control'][name] = frozen[name]

    # Defer input-coordinate freezing until after the waveform-map pullback
    # DIV: 59ec923ec3361557604a29
    freeze = spin_system['control'].get('freeze')
    spin_system['control']['freeze'] = np.array([], dtype=bool)
    if freeze is None or np.size(freeze) == 0:
        freeze = np.zeros(waveform.shape, dtype=bool)
    freeze = np.asarray(freeze, dtype=bool)

    # GRAPE function for the formalism
    formalism = spin_system['bas']['formalism']
    if formalism in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef'):
        grape = grape_liouv
    elif formalism == 'zeeman-hilb':
        grape = grape_hilb
    else:
        raise ValueError('unrecognised formalism specification.')

    # Cases of this block, waveform dimensions, and offset ensemble size
    my_cases = frozen['worker_cases'][block]
    n_mine = int(np.size(my_cases))
    catalog = control['catalog']
    ncont, nsteps = waveform.shape
    off_ens_sizes = [int(np.size(off)) for off in control['offsets']]

    # Preallocate block outputs, derivative buffers only when requested
    traj: list = [None] * n_mine
    fid = np.zeros(n_mine)
    grad = None
    hess = None
    if n_outputs > 2:
        grad = np.zeros(ncont * nsteps)
    if n_outputs > 3:
        hess = np.zeros((ncont * nsteps) ** 2)

    # Distortion chains, one per row of the distortion ensemble
    # DIV: 30572a3659a02b592f6ff0
    chains = _chains(control['distortion'])

    # Loop over the cases of the block
    for m in range(n_mine):
        # Extract ensemble indices (convert to 0-based)
        n = my_cases[m]
        n_rho = catalog[n, 0] - 1
        n_sys = catalog[n, 1] - 1
        n_pwr = catalog[n, 2] - 1
        n_off = catalog[n, 3] - 1
        n_phi = catalog[n, 4] - 1
        n_dis = catalog[n, 5] - 1

        # Get initial and target states, drift, and waveform
        rho_init = control['rho_init'][n_rho]
        rho_targ = control['rho_targ'][n_rho]
        L = drifts[n_sys]
        local_waveform = waveform

        # Phase cycle: a rotation of each control channel and phases on the states
        R = np.eye(ncont)
        if control['phase_cycle'].size > 0:
            phi = control['phase_cycle'][n_phi, :]
            rho_init = np.exp(1j * phi[0]) * rho_init
            rho_targ = np.exp(1j * phi[-1]) * rho_targ
            R = np.kron(np.diag(np.cos(phi[1:-1])), np.eye(2)) + np.kron(
                np.diag(np.sin(phi[1:-1])), np.array([[0.0, -1.0], [1.0, 0.0]])
            )
            local_waveform = R @ local_waveform

        # Add offset terms, first channel index fastest (user specifies offsets in Hz)
        if off_ens_sizes:
            off_idx = np.unravel_index(n_off, off_ens_sizes, order='F')
            for k in range(len(off_ens_sizes)):
                # DIV: d51333a762f1c1aab43910
                offset_term = 2 * np.pi * control['offsets'][k][off_idx[k]] * spin_system['control']['off_ops'][k]
                L = [Lk + offset_term for Lk in L]

        # Move the waveform into physical units
        power_lvl = control['pwr_levels'][n_pwr]
        local_waveform = power_lvl * local_waveform

        # Apply waveform distortions, with their Jacobian when derivatives are needed
        if n_outputs > 2:
            J = sps.eye(local_waveform.size, format='csc')
        for dist_function in chains[n_dis]:
            if n_outputs > 2:
                local_waveform, stage_jacobian = dist_function(local_waveform, n_outputs=DistortionOutputs.JACOBIAN)
                J = stage_jacobian @ J
            else:
                local_waveform, _ = dist_function(local_waveform)

        # Skip physical derivatives only where no unfrozen input can reach
        # DIV: bb961b2e524fffdadcf60a
        if n_outputs > 2 and np.any(freeze):
            J_csr = sps.csr_matrix(J)
            free_map = sps.kron(sps.eye(nsteps), sps.csr_matrix(R), format='csc')
            free_map = free_map[:, ~freeze.ravel(order='F')]
            influence = J_csr @ free_map
            terms = np.asarray((J_csr != 0).sum(axis=1)).ravel()
            roundoff = (2 * np.finfo(float).eps * terms) / (1 - 2 * np.finfo(float).eps * terms)
            reached = abs(influence) > sps.diags(roundoff) @ (abs(J_csr) @ abs(free_map))
            reached = np.asarray(reached.sum(axis=1)).ravel() > 0
            spin_system['control']['freeze'] = (~reached).reshape(ncont, nsteps, order='F')

        # Fidelity, trajectory, and derivatives
        outputs = grape(
            spin_system,
            L,
            spin_system['control']['operators'],
            local_waveform,
            rho_init,
            rho_targ,
            control['fidelity'],
            n_outputs=n_outputs,
        )
        traj[m] = outputs[0]
        fid[m] = outputs[1]

        # Gradient through the Jacobian, the phase cycle, and the power level
        if n_outputs > 2:
            grad_n = R.T @ (J.T @ outputs[2].ravel(order='F')).reshape(ncont, nsteps, order='F')
            grad = grad + power_lvl * grad_n.ravel(order='F')

        # Hessian through the phase cycle and the power level
        if n_outputs > 3:
            K = sps.kron(sps.eye(nsteps), sps.csr_matrix(R.T))
            hess_n = K @ outputs[3] @ K.T
            hess = hess + power_lvl * power_lvl * np.asarray(hess_n).ravel(order='F')

    # Freeze input derivatives after all physical-coordinate transformations
    if n_outputs > 2:
        grad[freeze.ravel(order='F')] = 0
    if n_outputs > 3:
        hess = hess.reshape(ncont * nsteps, ncont * nsteps, order='F')
        hess[freeze.ravel(order='F'), :] = 0
        hess[:, freeze.ravel(order='F')] = 0
        hess = hess.ravel(order='F')

    # Collapse a non-empty block into one trajectory sum when only the average is needed
    if 'average' in control['traj_opts'] and n_mine > 0:
        traj_sum = traj[0]['forward']
        for m in range(1, n_mine):
            traj_sum = _traj_plus(traj_sum, traj[m]['forward'])
        traj = [{'forward': traj_sum}]

    # Hand the fixed-arity answer back to the caller
    return traj, fid, grad, hess


def _chains(distortion) -> list:
    """The distortion chains of `control['distortion']`, one per row, for either list shape `optimcon()` stores."""

    # A list of lists is an ensemble of chains, one row each
    if isinstance(distortion, list) and len(distortion) > 0 and isinstance(distortion[0], list):
        return distortion

    # A flat list is a single chain
    if isinstance(distortion, list):
        return [distortion]

    # Anything else is read row by row
    return [list(row) for row in distortion]


def _traj_plus(traj_a, traj_b):
    """Sum of two trajectory `forward` fields, dispatched on the type of the operands."""

    # Lazy import of the cell array overload, by full path
    from spintropy.kernel.overloads.cell.plus import plus

    # An empty trajectory plus an empty trajectory stays empty
    # DIV: 5afe96b0d32f6b23fe28e0
    if traj_a is None and traj_b is None:
        return None

    # A Hilbert space trajectory is a cell array
    if isinstance(traj_a, list) or isinstance(traj_b, list):
        return plus(traj_a, traj_b)

    # A Liouville space trajectory is an array
    return traj_a + traj_b


def _grumble(
    spin_system: dict,
    drifts: list,
    control: dict,
    block: int | np.integer,
    waveform: np.ndarray,
    n_outputs: GrapeOutputs,
) -> None:
    """Consistency enforcement."""

    # Lazy import of the identity distortion
    from spintropy import no_dist

    # The frozen problem carries the case blocks
    if (
        not isinstance(spin_system, dict)
        or not isinstance(spin_system.get('control'), dict)
        or 'worker_cases' not in spin_system['control']
    ):
        raise ValueError('spin_system must be the frozen problem published by optimcon().')

    # The live control carries the catalog
    if not isinstance(control, dict) or 'catalog' not in control:
        raise ValueError('control must be the live control structure from ensemble().')

    # The block is an index into the case blocks
    # DIV: 911c01bb468de5a7d9983b
    worker_cases = spin_system['control']['worker_cases']
    if not isinstance(block, (int, np.integer)) or isinstance(block, bool) or block < 0 or block >= len(worker_cases):
        raise ValueError('block must be a non-negative integer less than the number of case blocks.')

    # Every drift the cases of this block use must be present and of the operator size
    needed = np.unique(control['catalog'][worker_cases[block], 1])
    if (
        not isinstance(drifts, list)
        or len(drifts) < max([*needed.tolist(), 0])
        or not all(
            isinstance(drifts[n - 1], list)
            and len(drifts[n - 1]) > 0
            and np.shape(drifts[n - 1][0]) == np.shape(spin_system['control']['operators'][0])
            for n in needed
        )
    ):
        raise ValueError(
            'drifts must hold, at every index used by the cases of this block, '
            'a list of generators of the same size as the control operators.'
        )

    # The waveform must be an array of real numbers
    if (
        not isinstance(waveform, np.ndarray)
        or not np.issubdtype(waveform.dtype, np.number)
        or np.iscomplexobj(waveform)
    ):
        raise ValueError('waveform must be an array of real numbers.')

    # One row per control, one column per step and one more for the trapezium
    nsteps = control['pulse_nsteps'] + int(control['integrator'] == 'trapezium')
    if np.shape(waveform) != (control['ncontrols'], nsteps):
        raise ValueError(
            'waveform must be a [ncontrols x nsteps] array, nsteps+1 columns for the trapezium integrator.'
        )

    # The output level is a fidelity, a gradient, or a Hessian
    if not isinstance(n_outputs, (int, float, np.integer, np.floating)) or n_outputs not in (2, 3, 4):
        raise ValueError('n_outputs must be 2, 3, or 4.')

    # Hessians are only defined for undistorted waveforms
    if n_outputs > 3 and not all(
        dist_function is no_dist for chain in _chains(control['distortion']) for dist_function in chain
    ):
        raise ValueError('Hessians are not available with waveform distortions.')

    # Hessians are only defined for the rectangle integrator
    if n_outputs > 3 and control['integrator'] != 'rectangle':
        raise ValueError('Hessians are only available with the rectangle integrator.')
