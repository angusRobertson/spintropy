"""
A parallel wrapper around GRAPE that enables ensemble optimal control
optimisations. This function handles systems with multiple control
power levels, multiple resonance offsets, multistate transfers,
ensembles of drift Liouvillians, etc.

Syntax:

         traj_data, fidelity, gradient, hessian = ensemble(
             waveform, spin_system, n_outputs=GrapeOutputs.FIDELITY)

Parameters:

   waveform  - control coefficients for each control operator, rad/s

Outputs:

   traj_data    - trajectory data for subsequent diagnostic plotting

   fidelity     - figure of merit for the overlap of the current state
                  of the system and the desired state(s). When penalty
                  methods are specified, fidelity is returned as an
                  array separating the penalties from the simulation
                  fidelity.

   gradient     - gradient of the fidelity with respect to the control
                  sequence. When penalty methods are specified, gradient
                  is returned as an array separating penalty gradients
                  from the fidelity gradient. None below GRADIENT.

   hessian      - Hessian of the fidelity with respect to the control
                  sequence. None below HESSIAN.

Note: the ensemble cases enumerated in spin_system['control']['catalog']
      are processed in the contiguous blocks assigned by optimcon() in
      spin_system['control']['worker_cases']. The loop runs over those
      blocks, one parfor() item per block; the per-case physics runs in
      ens_block(), and the gradient, the Hessian, and averaged
      trajectories are summed within each block. This function must be
      called from the client, at the pool width optimcon() partitioned
      the cases for.

Note: the common snapshot optimcon() published in
      spin_system['control']['invariants'] travels in the parfor()
      broadcast, and each block's drift slice travels in that block's
      item, so a worker holds the drifts of its own block and no other;
      the broadcast is still re-installed at every objective evaluation.

Translated from ensemble.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il
    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ensemble.m

"""

from __future__ import annotations

import numpy as np

from spintropy import parfor
from spintropy.kernel.optimcon.output_levels import GrapeOutputs


def _ensemble_algorithm(
    item: tuple,
    invariants: dict,
    control: dict,
    waveform: np.ndarray,
    n_outputs: GrapeOutputs,
) -> tuple[list, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """One block of ensemble cases: the body of the loop over case blocks."""

    # Lazy imports
    from spintropy import ens_block

    # The block index and the drift slice this block holds
    block, drifts = item

    # Evaluate the block of cases assigned to this worker
    return ens_block(invariants, drifts, control, block, waveform, n_outputs)


def ensemble(
    waveform: np.ndarray,
    spin_system: dict,
    n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY,
) -> tuple[list, float, np.ndarray | None, np.ndarray | None]:
    """Ensemble wrapper around GRAPE for optimal control.

    Parameters
    ----------
    waveform : np.ndarray
        Control coefficients, shape (ncontrols, nsteps).
    spin_system : dict
        Spinach data object with control parameters, as returned by
        `optimcon()`.
    n_outputs : GrapeOutputs
        FIDELITY for traj_data+fidelity, GRADIENT for +gradient,
        HESSIAN for +Hessian. A level below FIDELITY is raised to it.

    Returns
    -------
    traj_data : list
        List of trajectory data dicts, in catalog order, or one dict
        holding the average trajectory.
    fidelity : float
        Ensemble-averaged fidelity.
    gradient : np.ndarray or None
        Gradient; None below GrapeOutputs.GRADIENT.
    hessian : np.ndarray or None
        Hessian; None below GrapeOutputs.HESSIAN.
    """
    # Check consistency
    _grumble(spin_system, waveform, n_outputs)

    # Lazy imports
    from spintropy import ctrl_trajan
    from spintropy.kernel.optimcon.ens_block import _traj_plus

    # Worker-resident problem data handles
    invariants = spin_system['control']['invariants']
    drift_slices = spin_system['control']['drift_slices']

    # Live problem data is the client-side control structure less what the workers already hold
    # DIV: 2b8f60d4a17e93c5410fbd
    control = {
        name: value
        for name, value in spin_system['control'].items()
        if name not in ('invariants', 'drift_slices', 'worker_cases', 'basis')
    }
    control['return_traj'] = bool(control.get('return_traj', False))

    # Count the outputs (fidelity always computed) and the cases
    n_outputs = max(n_outputs, GrapeOutputs.FIDELITY)
    n_cases = control['catalog'].shape[0]

    # Run the ensemble loop, each item over its own case block
    # DIV: 3952eb748e8c88da203cfe
    members = parfor(
        _ensemble_algorithm,
        [(block, drift_slices[block]) for block in range(len(spin_system['control']['worker_cases']))],
        (invariants, control, waveform, n_outputs),
    )

    # Reduce to the client in block order: trajectories and fidelities concatenated, derivatives summed
    # DIV: 2a2aedfad5dfb9b50c3c9c
    results_traj = [traj for member in members for traj in member[0]]
    results_fid = np.concatenate([member[1] for member in members])
    results_grad = None
    results_hess = None
    if n_outputs > 2:
        results_grad = members[0][2]
        for member in members[1:]:
            results_grad = results_grad + member[2]
    if n_outputs > 3:
        results_hess = members[0][3]
        for member in members[1:]:
            results_hess = results_hess + member[3]

    # Collect from the blocks, fidelities back into catalog order
    order = np.concatenate(spin_system['control']['worker_cases'])
    fidelities = np.zeros(n_cases)
    fidelities[order] = results_fid

    # Average the block trajectory sums, or put the trajectories back into catalog order
    if 'average' in control['traj_opts']:
        ave_traj = results_traj[0]['forward']
        for n in range(1, len(results_traj)):
            ave_traj = _traj_plus(ave_traj, results_traj[n]['forward'])
        traj_data: list = [{'forward': _traj_mtimes(1 / n_cases, ave_traj)}]
    else:
        traj_data = [None] * n_cases
        for k in range(order.size):
            traj_data[order[k]] = results_traj[k]

    # Ensemble averages of fidelity, gradient, and Hessian
    fidelity = np.sum(fidelities) / n_cases
    gradient = None
    hessian = None
    if n_outputs > 2:
        gradient = (results_grad / n_cases).reshape(waveform.shape, order='F')
    if n_outputs > 3:
        hessian = (results_hess / n_cases).reshape(waveform.size, waveform.size, order='F')

    # Run diagnostic plotting (expensive!)
    plotting = spin_system['control'].get('plotting', [])
    if plotting:
        # With or without instrumental distortions
        distplot = spin_system['control'].get('distplot', [])
        if distplot:
            # Apply the distortions
            dist_waveform = waveform
            for dist_function in distplot:
                # Extract and apply distortion function
                dist_waveform, _ = dist_function(dist_waveform)

            # Real-life trajectory and the distorted control sequence
            ctrl_trajan(spin_system, dist_waveform, traj_data, fidelities)

        else:
            # Real-life trajectory but the ideal control sequence
            ctrl_trajan(spin_system, waveform, traj_data, fidelities)

    # Hand the fixed-arity answer back to the client
    return traj_data, fidelity, gradient, hessian


def _traj_mtimes(scale: float, traj):
    """Product of a scalar and a trajectory `forward` field, dispatched on the type of the trajectory."""

    # Lazy import of the cell array overload, by full path
    from spintropy.kernel.overloads.cell.mtimes import mtimes

    # A scalar times an empty trajectory stays empty
    # DIV: 761123f7a0efb49760b4e5
    if traj is None:
        return None

    # A Hilbert space trajectory is a cell array
    if isinstance(traj, list):
        return mtimes(scale, traj)

    # A Liouville space trajectory is an array
    return scale * traj


def _grumble(spin_system: dict, waveform: np.ndarray, n_outputs: GrapeOutputs) -> None:
    """Consistency enforcement."""

    # Lazy import of the ensemble helpers
    from spintropy import ens_catalog, isworkernode, no_dist, poolsize
    from spintropy.kernel.optimcon.ens_block import _chains

    # The control structure must exist
    if 'control' not in spin_system:
        raise ValueError('control data missing from spin_system, run optimcon() first.')

    # optimcon() leaves seven fields behind that nothing else writes
    required = ('catalog', 'ens_sizes', 'invariants', 'drift_slices', 'frozen_fields', 'worker_cases', 'pool_id')
    if not all(name in spin_system['control'] for name in required):
        raise ValueError('ensemble catalog missing from spin_system, run optimcon() first.')

    # The client, at the pool width the blocks were cut for
    # DIV: 04d3bc106b6202a4ebe971
    if isworkernode() or poolsize() != spin_system['control']['pool_id']:
        raise ValueError(
            'ensemble() must run on the client, on the pool that was open when optimcon() ran; '
            're-run optimcon() after changing the pool.'
        )

    # The heavy invariants must not have been put back by hand
    if any(name in spin_system['control'] for name in spin_system['control']['frozen_fields']):
        raise ValueError('generators and operators are frozen after optimcon(), re-run optimcon() to change them.')

    # Hessians are only defined for undistorted waveforms
    if n_outputs > 3 and not all(
        dist_function is no_dist for chain in _chains(spin_system['control']['distortion']) for dist_function in chain
    ):
        raise ValueError('Hessians are not available with waveform distortions.')

    # Hessians are only defined for the rectangle integrator
    if n_outputs > 3 and spin_system['control']['integrator'] != 'rectangle':
        raise ValueError('Hessians are only available with the rectangle integrator.')

    # The waveform must be an array of real numbers
    if not np.isrealobj(waveform):
        raise ValueError('waveform must be an array of real numbers.')

    # One row per control operator
    if waveform.shape[0] != spin_system['control']['ncontrols']:
        raise ValueError('the number of rows in waveform must equal to the number of controls.')

    # Column count follows the integrator
    integrator = spin_system['control']['integrator']
    if integrator == 'rectangle':
        if waveform.shape[1] != spin_system['control']['pulse_nsteps']:
            raise ValueError('the number of columns in waveform must be equal to the number of time steps.')
    elif integrator == 'trapezium':
        if waveform.shape[1] != spin_system['control']['pulse_nsteps'] + 1:
            raise ValueError('the number of columns in waveform must be (number of time steps)+1.')
    else:
        raise ValueError('unknown time propagation algorithm.')

    # The timing grid may be overwritten, but not resized
    if np.size(spin_system['control']['pulse_dt']) != spin_system['control']['pulse_nsteps']:
        raise ValueError('the length of control.pulse_dt has changed, re-run optimcon().')

    # Rebuild the catalog and refuse a composition that has moved
    catalog_now, ens_sizes_now = ens_catalog(spin_system['control'])
    if (
        len(spin_system['control']['rho_targ']) != len(spin_system['control']['rho_init'])
        or not np.array_equal(ens_sizes_now, spin_system['control']['ens_sizes'])
        or not np.array_equal(catalog_now, spin_system['control']['catalog'])
    ):
        raise ValueError('ensemble composition changed after optimcon(), re-run optimcon().')
