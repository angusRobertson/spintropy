"""
Gradient Ascent Pulse Engineering (GRAPE) objective function, gradient
and Hessian. Propagates the system through a user-supplied shaped pulse
from a given initial state and projects the result onto the given final
state. The fidelity is returned, along with its gradient and Hessian
with respect to amplitudes of all control operators at every time step
of the shaped pulse. Uses Hilbert-space formalism.

Syntax:

 traj_data, fidelity, grad, hess = grape_hilb(spin_system, drifts,
     controls, waveform, rho_init, rho_targ, fidelity_type,
     n_outputs=GrapeOutputs.FIDELITY)

Parameters:

   spin_system         - Spinach data object that has been through
                         the optimcon problem setup function.

   drifts              - the drift Hamiltonians: a list containing
                         one matrix (for time-independent drift) or
                         multiple matrices (for time-dependent drift).

   controls            - control operators in Hilbert space (list of
                         matrices).

   waveform            - control coefficients for each control ope-
                         rator (in vertical dimension) at each time
                         step (in horizonal dimension), rad/s

   rho_init            - initial state of the system as a density
                         matrix in Hilbert space.

   rho_targ            - target state of the system as a density
                         matrix in Hilbert space.

   fidelity_type       - 'real'   (real part of the overlap)
                         'imag'   (imaginary part of the overlap)
                         'square' (absolute square of the overlap)

Outputs:

   traj_data           - dict with 'forward' trajectory (a stack of
                         state matrices)

   fidelity            - fidelity of the control sequence

   grad                - gradient of the fidelity with respect to
                         the control sequence, None below GRADIENT

   hess                - Hessian of the fidelity with respect to the
                         control sequence, None below HESSIAN

Note: this is a low level function that is not designed to be called
      directly. Use grape_xy and grape_phase instead.

Note: the overlap is computed as hdot(rho_targ, rho(T)), with the target
      state on the conjugated side of the inner product; this matches
      the Liouville-space convention used in grape_liouv. The sign of
      the 'imag' fidelity, its gradient, and its Hessian follows this
      argument order; swapping the arguments would flip that sign.

Note: zero fidelities and derivatives are valid for auxiliary costates.
      Initial-guess checks belong to the assembled optimisation objective
      in fmaxnewton, not to individual GRAPE contributions.

Note: trajectory cost terms are read from spin_system['control']: when
      fid_type is 'average', the fidelity is averaged over the pulse
      nodes 1..N instead of being taken at the last node; traj_pen
      operators are summed, their expectation value is averaged over
      the same nodes and subtracted from the fidelity. Both terms use
      costates that ride on the backward sweep, the trajectory never
      leaves the worker. Hessians are not available with these terms.

Translated from grape_hilb.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grape_hilb.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import parfor
from spintropy.kernel.backend import to_cpu
from spintropy.kernel.optimcon.output_levels import GrapeOutputs


def _grape_hilb_rect_prop_algorithm(n, ss_parfor, drifts, ndrifts, controls, nctrls, waveform, dt, bss_on, resp_ops):
    """Rectangle-integrator generator and propagator at one time step."""

    # Lazy imports to avoid circular dependencies
    from spintropy import propagator

    # Cycle through the drifts array
    H = drifts[n % ndrifts]

    # Add current controls
    for k in range(nctrls):
        # Forward evolution generator
        H = H + waveform[k, n] * controls[k]

    # Add Bloch-Siegert terms to the generator
    if bss_on:
        for k in range(nctrls):
            H = H + waveform[k, n] ** 2 * resp_ops[k]

    # Compute the interval propagator
    P = propagator(ss_parfor, H, dt[n])

    # Hand the interval data back to the client
    return H, P


def _grape_hilb_trap_prop_algorithm(n, ss_parfor, drifts, ndrifts, controls, nctrls, waveform, dt):
    """Trapezium-integrator generator and propagator at one time step."""

    # Lazy imports to avoid circular dependencies
    from spintropy import propagator

    # Cycle through the drifts array
    left_ham = drifts[n % ndrifts]
    right_ham = drifts[(n + 1) % ndrifts]

    # Add current controls to the interval edges
    for k in range(nctrls):
        left_ham = left_ham + waveform[k, n] * controls[k]
        right_ham = right_ham + waveform[k, n + 1] * controls[k]

    # Build the Iserles-Norsett product-quadrature generator
    H = (left_ham + right_ham) / 2 + 1j * dt[n] * (1 / 12) * (left_ham @ right_ham - right_ham @ left_ham)

    # Compute the interval propagator
    P = propagator(ss_parfor, H, dt[n])

    # Hand the interval data back to the client
    return H, P


def _grape_hilb_rect_grad_algorithm(
    n, nctrls, ss_parfor, H, controls, dt, fwd_traj, bwd_traj, waveform, bss_on, resp_ops, pen_on, pen_traj
):
    """One time step of the rectangle integrator gradient."""

    # Lazy imports to avoid circular dependencies
    from spintropy import dirdiff, hdot

    # Allocate local gradient columns
    grad_col = np.zeros(nctrls, dtype=complex)
    pen_col = None
    if pen_on:
        pen_col = np.zeros(nctrls)

    # Calculate gradient at this timestep
    for k in range(nctrls):
        # Pull the derivative direction through the Bloch-Siegert map
        if bss_on:
            deriv_op = controls[k] + 2 * waveform[k, n] * resp_ops[k]
        else:
            deriv_op = controls[k]

        # Compute directional derivative of the propagator
        auxmat = dirdiff(ss_parfor, H[n], deriv_op, dt[n], 2)

        # Apply the derivative to the density matrix
        rho_deriv = auxmat[1] @ fwd_traj[n] @ auxmat[0].conj().T + auxmat[0] @ fwd_traj[n] @ auxmat[1].conj().T

        # Compute the derivative of the objective
        grad_col[k] = hdot(bwd_traj[n + 1], rho_deriv)
        if pen_on:
            pen_col[k] = np.real(hdot(pen_traj[n + 1], rho_deriv))

    # Hand the gradient columns back to the client
    return grad_col, pen_col


def _grape_hilb_trap_grad_algorithm(
    n,
    nctrls,
    nsteps,
    ss_parfor,
    drifts,
    ndrifts,
    controls,
    dt,
    waveform,
    fwd_traj,
    bwd_traj,
    cc_comm_idx,
    cc_comm,
    dim,
    pen_on,
    pen_traj,
):
    """One time step of the trapezium integrator gradient."""

    # Lazy imports to avoid circular dependencies
    from spintropy import aux_mat, propagator, hdot

    # Allocate local gradient columns
    grad_col = np.zeros(nctrls, dtype=complex)
    pen_col = None
    if pen_on:
        pen_col = np.zeros(nctrls)

    # First step is special
    if n == 0:
        # Left pair of drifts
        drift_pair = [drifts[n % ndrifts], drifts[(n + 1) % ndrifts]]

        # Loop over controls
        for k in range(nctrls):
            # Build the auxiliary matrix
            DL_first, _ = aux_mat(drift_pair, controls, cc_comm_idx, cc_comm, dt[n], waveform[:, 0], waveform[:, 1], k)

            # Exponentiate the auxiliary matrix
            auxmat = propagator(ss_parfor, DL_first, dt[n])

            # Extract propagator and derivative
            P_aux = auxmat[:dim, :dim]
            dP = auxmat[:dim, dim : 2 * dim]

            # Apply the derivative to the density matrix
            rho_deriv = dP @ fwd_traj[n] @ P_aux.conj().T + P_aux @ fwd_traj[n] @ dP.conj().T

            # Compute the derivative of the objective
            grad_col[k] = hdot(bwd_traj[n + 1], rho_deriv)
            if pen_on:
                pen_col[k] = np.real(hdot(pen_traj[n + 1], rho_deriv))

    # Last step is special
    elif n == nsteps:
        # Right pair of drifts
        drift_pair = [drifts[(n - 1) % ndrifts], drifts[n % ndrifts]]

        # Loop over controls
        for k in range(nctrls):
            # Build the auxiliary matrix
            _, DR_last = aux_mat(
                drift_pair, controls, cc_comm_idx, cc_comm, dt[n - 1], waveform[:, -2], waveform[:, -1], k
            )

            # Exponentiate the auxiliary matrix
            auxmat = propagator(ss_parfor, DR_last, dt[n - 1])

            # Extract propagator and derivative
            P_aux = auxmat[:dim, :dim]
            dP = auxmat[:dim, dim : 2 * dim]

            # Apply the derivative to the density matrix
            rho_deriv = dP @ fwd_traj[n - 1] @ P_aux.conj().T + P_aux @ fwd_traj[n - 1] @ dP.conj().T

            # Compute the derivative of the objective
            grad_col[k] = hdot(bwd_traj[-1], rho_deriv)
            if pen_on:
                pen_col[k] = np.real(hdot(pen_traj[-1], rho_deriv))

    # Middle steps
    else:
        # Loop over controls
        for k in range(nctrls):
            # Left pair of drifts
            drift_pair = [drifts[n % ndrifts], drifts[(n + 1) % ndrifts]]

            # Build the auxiliary matrix
            Right_DL, _ = aux_mat(
                drift_pair, controls, cc_comm_idx, cc_comm, dt[n], waveform[:, n], waveform[:, n + 1], k
            )

            # Exponentiate the auxiliary matrix
            auxmat = propagator(ss_parfor, Right_DL, dt[n])

            # Extract propagator and derivative
            P_aux = auxmat[:dim, :dim]
            dP = auxmat[:dim, dim : 2 * dim]

            # Apply the derivative to the density matrix
            rho_deriv = dP @ fwd_traj[n] @ P_aux.conj().T + P_aux @ fwd_traj[n] @ dP.conj().T

            # Product rule: [dP2]*[P1]*rho part
            grad_col[k] = grad_col[k] + hdot(bwd_traj[n + 1], rho_deriv)
            if pen_on:
                pen_col[k] = pen_col[k] + np.real(hdot(pen_traj[n + 1], rho_deriv))

            # Right pair of drifts
            drift_pair = [drifts[(n - 1) % ndrifts], drifts[n % ndrifts]]

            # Build the auxiliary matrix
            _, Left_DR = aux_mat(
                drift_pair, controls, cc_comm_idx, cc_comm, dt[n - 1], waveform[:, n - 1], waveform[:, n], k
            )

            # Exponentiate the auxiliary matrix
            auxmat = propagator(ss_parfor, Left_DR, dt[n - 1])

            # Extract propagator and derivative
            P_aux = auxmat[:dim, :dim]
            dP = auxmat[:dim, dim : 2 * dim]

            # Apply the derivative to the density matrix
            rho_deriv = dP @ fwd_traj[n - 1] @ P_aux.conj().T + P_aux @ fwd_traj[n - 1] @ dP.conj().T

            # Product rule: [P2]*[dP1]*rho part
            grad_col[k] = grad_col[k] + hdot(bwd_traj[n], rho_deriv)
            if pen_on:
                pen_col[k] = pen_col[k] + np.real(hdot(pen_traj[n], rho_deriv))

    # Hand the gradient columns back to the client
    return grad_col, pen_col


def _grape_hilb_hess_prop_algorithm(n, nctrls, ss_parfor, H, controls, dt):
    """Derivative propagators at one time step."""

    # Lazy imports to avoid circular dependencies
    from spintropy import dirdiff

    # Preallocate local derivative arrays
    dP_col: list = [None] * nctrls
    d2P_block: list[list] = [[None] * nctrls for _ in range(nctrls)]

    # Loop over control pairs
    for k in range(nctrls):
        # First derivative of the propagator
        auxmat = dirdiff(ss_parfor, H[n], controls[k], dt[n], 2)
        dP_col[k] = auxmat[1]

        # Second derivative of the propagator
        for j in range(nctrls):
            auxmat = dirdiff(ss_parfor, H[n], [controls[k], controls[j]], dt[n], 3)
            d2P_block[k][j] = auxmat[2]

    # Hand the derivative propagators back to the client
    return dP_col, d2P_block


def grape_hilb(
    spin_system: dict,
    drifts: list,
    controls: list,
    waveform: np.ndarray,
    rho_init: np.ndarray | sps.spmatrix,
    rho_targ: np.ndarray | sps.spmatrix,
    fidelity_type: str,
    n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY,
) -> tuple[dict, float, np.ndarray | None, np.ndarray | None]:
    """Hilbert space GRAPE objective function, gradient, and Hessian.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    drifts : list
        Drift Hamiltonians (list of matrices).
    controls : list
        Control operators in Hilbert space (list of matrices).
    waveform : np.ndarray
        Control coefficients, shape (nctrls, nsteps).
    rho_init : ndarray or sparse matrix
        Initial density matrix.
    rho_targ : ndarray or sparse matrix
        Target density matrix.
    fidelity_type : str
        'real', 'imag', or 'square'.
    n_outputs : GrapeOutputs
        FIDELITY for traj_data+fidelity, GRADIENT for +gradient,
        HESSIAN for +Hessian.

    Returns
    -------
    traj_data : dict
        Trajectory data with 'forward' key.
    fidelity : float
        Fidelity of the control sequence.
    grad : np.ndarray or None
        Gradient; None below GrapeOutputs.GRADIENT.
    hess : np.ndarray or None
        Hessian; None below GrapeOutputs.HESSIAN.
    """
    # Check consistency
    _grumble(spin_system, drifts, controls, waveform, rho_init, rho_targ, fidelity_type, n_outputs)

    # Lazy imports to avoid circular dependencies
    from spintropy import step, hdot

    # Pull the trajectory cost term settings
    fid_avg = spin_system['control']['fid_type'] == 'average'
    pen_on = len(spin_system['control']['traj_pen']) > 0

    # Trajectory cost terms have no Hessians
    if n_outputs > 3 and (fid_avg or pen_on):
        raise ValueError('Hessians are not available with trajectory cost terms.')

    # Phase cycle factors cancel in the overlap but not in the penalty
    if pen_on and spin_system['control']['phase_cycle'].size > 0:
        raise ValueError('trajectory penalties are not available with phase cycles.')

    # Sum the trajectory penalty operators
    if pen_on:
        pen_op = spin_system['control']['traj_pen'][0]
        for k in range(1, len(spin_system['control']['traj_pen'])):
            pen_op = pen_op + spin_system['control']['traj_pen'][k]

        # Bring the penalty operator into dense storage
        # DIV: bb1ef81353ebdfd9acf719
        if sps.issparse(pen_op):
            pen_op = pen_op.toarray()
        else:
            pen_op = np.asarray(pen_op)

    # Extract the timing grid
    dt = np.asarray(spin_system['control']['pulse_dt'])

    # Run array preallocations
    integrator = spin_system['control']['integrator']

    if integrator == 'rectangle':
        # Number of time intervals and control operators
        nsteps = waveform.shape[1]
        nctrls = waveform.shape[0]

    elif integrator == 'trapezium':
        # Number of time intervals and control operators
        nsteps = waveform.shape[1] - 1
        nctrls = waveform.shape[0]

    else:
        # Complain and bomb out
        raise ValueError("unknown integrator: must be 'rectangle' or 'trapezium'.")

    # Hush up the output
    ss_parfor = {
        'sys': dict(spin_system['sys']),
        'tols': spin_system['tols'],
        'bas': {'formalism': spin_system['bas']['formalism']},
    }
    ss_parfor['sys']['output'] = 'hush'

    # Pull the target back through the dead time using
    # the last drift generator in the drift array
    if spin_system['control']['dead_time'] != 0:
        rho_targ = step(spin_system, drifts[-1], rho_targ, -spin_system['control']['dead_time'])

    # Push the source through the prefix sequence
    # using the first element of the drift array
    if spin_system['control'].get('prefix') is not None:
        prefix = spin_system['control']['prefix']
        rho_init = prefix(spin_system, drifts[0], rho_init)

    # Push the target through the suffix sequence
    # (which user needs to code in reverse time)
    # using the last element of the drift array
    if spin_system['control'].get('suffix') is not None:
        suffix = spin_system['control']['suffix']
        rho_targ = suffix(spin_system, drifts[-1], rho_targ)

    # Bring the two states back to the host, where the propagators and trajectories they meet are
    # DIV: 3ff852c7280d3c2963ff9c
    rho_init = to_cpu(rho_init)
    rho_targ = to_cpu(rho_targ)

    # Bring the two states into dense storage
    # DIV: 8c1a4f0b57e29d3641bc7a
    if sps.issparse(rho_init):
        rho_init = rho_init.toarray()
    if sps.issparse(rho_targ):
        rho_targ = rho_targ.toarray()

    # Preallocate forward trajectory
    fwd_traj: list = [None] * (nsteps + 1)
    fwd_traj[0] = rho_init

    # Count the drifts
    ndrifts = len(drifts)

    # Pull Bloch-Siegert response operators
    bss_on = bool(spin_system['control'].get('bsiegert', False))
    resp_ops = spin_system['control']['resp_ops'] if bss_on else None

    # Pull the keyhole operators
    keyholes = spin_system['control']['keyholes']

    # Precompute interval Hamiltonians and propagators
    if integrator == 'rectangle':
        # Piecewise-constant
        intervals = parfor(
            _grape_hilb_rect_prop_algorithm,
            range(nsteps),
            (ss_parfor, drifts, ndrifts, controls, nctrls, waveform, dt, bss_on, resp_ops),
        )

    else:
        # Piecewise-linear
        intervals = parfor(
            _grape_hilb_trap_prop_algorithm,
            range(nsteps),
            (ss_parfor, drifts, ndrifts, controls, nctrls, waveform, dt),
        )

    # Collect the interval generators and propagators
    H = [intervals[n][0] for n in range(nsteps)]
    P = [intervals[n][1] for n in range(nsteps)]

    # Run the forward trajectory
    for n in range(nsteps):
        # Take a time step forwards
        fwd_traj[n + 1] = P[n] @ fwd_traj[n] @ P[n].conj().T

        # Get the forward keyhole operator
        keyhole_forw = keyholes[n]

        # Apply keyhole to the forward trajectory
        if keyhole_forw is not None:
            fwd_traj[n + 1] = keyhole_forw(fwd_traj[n + 1])

    # Overlaps with the target at the nodes, target on the conjugated side
    overlaps = np.zeros(nsteps, dtype=complex)
    for n in range(nsteps):
        overlaps[n] = hdot(rho_targ, fwd_traj[n + 1])
    overlap = overlaps[-1]

    # Trajectory penalty averaged over the nodes
    if pen_on:
        pen_val = 0.0
        for n in range(nsteps):
            pen_val = pen_val + np.real(hdot(pen_op, fwd_traj[n + 1])) / nsteps

    # Run the backward trajectories
    if n_outputs > 2:
        # Fidelity costate source weights at the nodes
        if fid_avg and fidelity_type == 'square':
            weights = overlaps / nsteps
        elif fid_avg:
            weights = np.ones(nsteps) / nsteps
        else:
            weights = np.concatenate([np.zeros(nsteps - 1), [1.0]])

        # Start the fidelity costate at the last node
        bwd_traj: list = [None] * (nsteps + 1)
        bwd_traj[0] = weights[nsteps - 1] * rho_targ

        # Start the penalty costate at the last node
        pen_traj: list | None = None
        if pen_on:
            pen_traj = [None] * (nsteps + 1)
            pen_traj[0] = pen_op / nsteps

        # Loop over time steps
        for n in range(nsteps):
            # Index the backward interval
            m = nsteps - 1 - n

            # Get the backward keyhole operator
            keyhole_back = keyholes[m]

            # Apply keyhole to the costates
            if keyhole_back is not None:
                bwd_traj[n] = keyhole_back(bwd_traj[n])
                if pen_on:
                    pen_traj[n] = keyhole_back(pen_traj[n])

            # Take a time step backwards
            bwd_traj[n + 1] = P[m].conj().T @ bwd_traj[n] @ P[m]
            if pen_on:
                pen_traj[n + 1] = P[m].conj().T @ pen_traj[n] @ P[m]

            # Add the sources at the previous node
            if m > 0:
                bwd_traj[n + 1] = bwd_traj[n + 1] + weights[m - 1] * rho_targ
                if pen_on:
                    pen_traj[n + 1] = pen_traj[n + 1] + pen_op / nsteps

        # Flip the costates to match forward indexing
        bwd_traj = bwd_traj[::-1]
        if pen_on:
            pen_traj = pen_traj[::-1]

    # Compute gradient
    grad = None
    pen_grad = None
    if n_outputs > 2:
        # Preallocate results
        grad = np.zeros(waveform.shape, dtype=complex)
        if pen_on:
            pen_grad = np.zeros(waveform.shape)

        # Integrator-specific paths
        if integrator == 'rectangle':
            # Loop over control sequence
            grad_cols = parfor(
                _grape_hilb_rect_grad_algorithm,
                range(nsteps),
                (nctrls, ss_parfor, H, controls, dt, fwd_traj, bwd_traj, waveform, bss_on, resp_ops, pen_on, pen_traj),
            )

        else:
            # Pull the control commutators
            cc_comm_idx = spin_system['control']['cc_comm_idx']
            cc_comm = spin_system['control']['cc_comm']

            # Get the Hilbert dimension
            dim = drifts[0].shape[0]

            # Loop over control sequence
            grad_cols = parfor(
                _grape_hilb_trap_grad_algorithm,
                range(nsteps + 1),
                (
                    nctrls,
                    nsteps,
                    ss_parfor,
                    drifts,
                    ndrifts,
                    controls,
                    dt,
                    waveform,
                    fwd_traj,
                    bwd_traj,
                    cc_comm_idx,
                    cc_comm,
                    dim,
                    pen_on,
                    pen_traj,
                ),
            )

        # Add to the gradient arrays
        for n in range(len(grad_cols)):
            grad[:, n] = grad_cols[n][0]
            if pen_on:
                pen_grad[:, n] = grad_cols[n][1]

    # Compute Hessian
    hess = None
    if integrator == 'rectangle' and n_outputs > 3:
        # Check Hessian method
        if spin_system['control']['method'] not in ('newton', 'goodwin'):
            raise ValueError("Hessian calculation methods are 'newton' and 'goodwin'")

        # Compute derivative propagators
        deriv_props = parfor(_grape_hilb_hess_prop_algorithm, range(nsteps), (nctrls, ss_parfor, H, controls, dt))

        # Store derivative propagators
        dP: list[list] = [[deriv_props[n][0][k] for n in range(nsteps)] for k in range(nctrls)]
        d2P: list[list[list]] = [
            [[deriv_props[n][1][k][j] for n in range(nsteps)] for j in range(nctrls)] for k in range(nctrls)
        ]

        # Preallocate Hessian matrix
        hess = np.zeros((nctrls, nsteps, nctrls, nsteps), dtype=complex)

        # Loop over derivative source intervals
        for m in range(nsteps):
            # Preallocate local Hessian column
            hess_col = np.zeros((nctrls, nsteps, nctrls), dtype=complex)

            # Loop over source controls
            for j in range(nctrls):
                # Apply the first derivative at source interval
                rho_deriv = dP[j][m] @ fwd_traj[m] @ P[m].conj().T + P[m] @ fwd_traj[m] @ dP[j][m].conj().T

                # Loop over observer controls at the same interval
                for k in range(nctrls):
                    # Apply the second derivative at source interval
                    rho_d2 = (
                        d2P[k][j][m] @ fwd_traj[m] @ P[m].conj().T
                        + dP[k][m] @ fwd_traj[m] @ dP[j][m].conj().T
                        + dP[j][m] @ fwd_traj[m] @ dP[k][m].conj().T
                        + P[m] @ fwd_traj[m] @ d2P[k][j][m].conj().T
                    )

                    # Calculate non-mixed derivatives
                    hess_col[k, m, j] = hdot(bwd_traj[m + 1], rho_d2)

                # Get the forward keyhole operator
                keyhole_forw = keyholes[m]

                # Project the derivative trajectory
                if keyhole_forw is not None:
                    rho_deriv = keyhole_forw(rho_deriv)

                # Loop over later observer intervals
                for n in range(m + 1, nsteps):
                    # Loop over observer controls
                    for k in range(nctrls):
                        # Apply the observer derivative
                        rho_mixed = dP[k][n] @ rho_deriv @ P[n].conj().T + P[n] @ rho_deriv @ dP[k][n].conj().T

                        # Calculate mixed derivatives
                        hess_col[k, n, j] = hdot(bwd_traj[n + 1], rho_mixed)

                    # Propagate the derivative trajectory if needed
                    if n < nsteps - 1:
                        rho_deriv = P[n] @ rho_deriv @ P[n].conj().T
                        keyhole_forw = keyholes[n]
                        if keyhole_forw is not None:
                            rho_deriv = keyhole_forw(rho_deriv)

            # Add to Hessian array
            hess[:, :, :, m] = hess_col

        # Merge the blocks and reorder
        hess = hess.reshape(nsteps * nctrls, nsteps * nctrls, order='F')

        # Force Hessian symmetry and fill empty Hessian entries
        block_mask = np.kron(np.eye(nsteps), np.ones((nctrls, nctrls))).astype(bool)
        hess = (hess + hess.T) * (~block_mask) + (hess + hess.T) * block_mask / 2

    # Fidelity and its derivatives
    if fidelity_type == 'real':
        # Real part of the overlap, averaged over the nodes if requested
        if fid_avg:
            fidelity = float(np.mean(np.real(overlaps)))
        else:
            fidelity = float(np.real(overlap))

        # Update Hessian
        if hess is not None:
            hess = np.real(hess)

        # Update gradient
        if grad is not None:
            grad = np.real(grad)

    elif fidelity_type == 'imag':
        # Imaginary part of the overlap, averaged over the nodes if requested
        if fid_avg:
            fidelity = float(np.mean(np.imag(overlaps)))
        else:
            fidelity = float(np.imag(overlap))

        # Update Hessian
        if hess is not None:
            hess = np.imag(hess)

        # Update gradient
        if grad is not None:
            grad = np.imag(grad)

    elif fidelity_type == 'square':
        # Absolute square of the overlap, averaged over the nodes if requested
        if fid_avg:
            fidelity = float(np.mean(np.abs(overlaps) ** 2))
        else:
            fidelity = float(np.real(overlap * np.conj(overlap)))

        # Update Hessian
        if hess is not None:
            # Product rule (F-order ravel to match F-order Hessian layout)
            grad_vec = grad.ravel(order='F')
            hess = (
                hess * np.conj(overlap)
                + np.outer(grad_vec, np.conj(grad_vec))
                + np.outer(np.conj(grad_vec), grad_vec)
                + np.conj(hess) * overlap
            )

            # Cleaning up
            hess = np.real(hess)

        # Update gradient
        if grad is not None:
            # Product rule, averaged overlaps are inside the costate
            if fid_avg:
                grad = 2 * np.real(grad)
            else:
                grad = np.real(grad * np.conj(overlap) + overlap * np.conj(grad))

    else:
        # Complain and bomb out
        raise ValueError('unknown fidelity type.')

    # Return the trajectory (a huge array) only if needed
    plotting = spin_system['control'].get('plotting', [])
    wanted = {
        'correlation_order',
        'coherence_order',
        'local_each_spin',
        'total_each_spin',
        'level_populations',
        'trajectory',
    }
    if spin_system['control'].get('return_traj', False) or (wanted & set(plotting)):
        traj_data: dict = {'forward': fwd_traj}
    else:
        traj_data = {'forward': None}

    # Subtract the trajectory penalty
    if pen_on:
        fidelity = fidelity - pen_val
        if grad is not None:
            grad = grad - pen_grad

    # Hand the fixed-arity answer back to the client
    return traj_data, fidelity, grad, hess


def _is_numeric_matrix(x: object) -> bool:
    """Return True for a two-dimensional array or sparse matrix."""

    # DIV: 5c9e1d84f30a7b62ce4d18
    if sps.issparse(x):
        return len(x.shape) == 2
    return isinstance(x, np.ndarray) and x.ndim == 2


def _grumble(
    spin_system: dict,
    drifts: list,
    controls: list,
    waveform: np.ndarray,
    rho_init: np.ndarray | sps.spmatrix,
    rho_targ: np.ndarray | sps.spmatrix,
    fidelity_type: str,
    n_outputs: GrapeOutputs,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] != 'zeeman-hilb':
        raise ValueError('this function requires a density matrix based formalism.')
    if not _is_numeric_matrix(rho_init) or rho_init.shape[0] != rho_init.shape[1]:
        raise ValueError('rho_init must be a square matrix.')
    if not _is_numeric_matrix(rho_targ) or rho_targ.shape[0] != rho_targ.shape[1]:
        raise ValueError('rho_targ must be a square matrix.')
    if not isinstance(fidelity_type, str) or fidelity_type not in ('real', 'imag', 'square'):
        raise ValueError("fidelity_type must be 'real', 'imag', or 'square'.")
    if not isinstance(spin_system['control']['fid_type'], str) or spin_system['control']['fid_type'] not in (
        'terminal',
        'average',
    ):
        raise ValueError("spin_system.control.fid_type must be 'terminal' or 'average'.")
    if not isinstance(drifts, list):
        raise ValueError('drifts must be a list of matrices.')
    for n in range(len(drifts)):
        if drifts[n].shape[0] != drifts[n].shape[1]:
            raise ValueError('all elements of drifts list must be square matrices.')
        if drifts[n].shape[0] != rho_init.shape[0] or drifts[n].shape[0] != rho_targ.shape[0]:
            raise ValueError('dimensions of drift, rho_init and rho_targ must be consistent.')
    if not isinstance(controls, list):
        raise ValueError('controls must be a list of square matrices.')
    for n in range(len(controls)):
        if controls[n].shape[0] != controls[n].shape[1] or controls[n].shape[0] != drifts[0].shape[0]:
            raise ValueError('control operators must have the same size as drift operators.')
    if not np.isrealobj(waveform):
        raise ValueError('waveform must be a real numeric array.')
    if waveform.shape[0] != len(controls):
        raise ValueError('number of waveform rows must be equal to the number of controls.')
    if waveform.shape[1] != spin_system['control']['pulse_ntpts']:
        raise ValueError(f'waveform must have {spin_system["control"]["pulse_ntpts"]} columns.')
    if (
        spin_system['control']['integrator'] == 'rectangle'
        and len(spin_system['control']['pulse_dt']) != waveform.shape[1]
    ):
        raise ValueError('pulse_dt must have the same length as waveform for rectangle integrator.')
    if (
        spin_system['control']['integrator'] == 'trapezium'
        and len(spin_system['control']['pulse_dt']) + 1 != waveform.shape[1]
    ):
        raise ValueError('pulse_dt must be one element shorter than waveform for trapezium integrator.')

    # Only the rectangle integrator has a Hessian
    # DIV: e59f0c428d7eb819df7a8c
    if n_outputs >= GrapeOutputs.HESSIAN and spin_system['control']['integrator'] != 'rectangle':
        raise ValueError("Hessian calculation requires the 'rectangle' integrator.")
