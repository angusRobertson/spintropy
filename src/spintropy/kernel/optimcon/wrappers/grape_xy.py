"""
Cost function for optimal control using the GRAPE algorithm. Returns
fidelity, gradient and Hessian for a given waveform, specified in
Cartesian coordinates (x and y channels).

Syntax:

   traj_data, fidelity, grad, hess = grape_xy(
       waveform, spin_system, n_outputs=GrapeOutputs.FIDELITY)

Parameters:

   waveform      - normalised set of control amplitudes.

Outputs:

   traj_data     - trajectory data

   fidelity      - figure of merit for the overlap of the current state
                   of the system and the desired state(s). When penalty
                   methods are specified, fidelity is returned as an
                   array separating the penalties from the simulation
                   fidelity.

   gradient      - gradient of the fidelity with respect to the control
                   sequence. When penalty methods are specified, gradient
                   is returned as an array separating penalty gradients
                   from the fidelity gradient. None below GRADIENT.

   hessian       - Hessian of the fidelity with respect to the control
                   sequence. None below HESSIAN.

Translated from grape_xy.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grape_xy.m

"""

from __future__ import annotations

import numpy as np

from spintropy.kernel.optimcon.output_levels import DistortionOutputs, GrapeOutputs


def grape_xy(
    waveform: np.ndarray,
    spin_system: dict,
    n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY,
) -> tuple[list, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Cartesian coordinate GRAPE cost function.

    Parameters
    ----------
    waveform : np.ndarray
        Normalised control amplitudes, shape (ncontrols, nsteps).
    spin_system : dict
        Spinach data object with control parameters.
    n_outputs : GrapeOutputs
        FIDELITY for traj_data+fidelity, GRADIENT for +gradient,
        HESSIAN for +Hessian.

    Returns
    -------
    traj_data : dict or list
        Trajectory data.
    fidelity : np.ndarray
        Fidelity array, shape (1, npenterms+1).
    grad : np.ndarray or None
        Gradient, shape (ncontrols, nsteps, npenterms+1);
        None below GrapeOutputs.GRADIENT.
    hess : np.ndarray or None
        Hessian, shape (numel, numel, npenterms+1);
        None below GrapeOutputs.HESSIAN.
    """
    # Check consistency
    _grumble(spin_system, waveform)

    # Lazy imports
    from spintropy import ensemble, penalty, hess_reorder

    # Count penalty terms
    npenterms = len(spin_system['control']['penalties'])

    # Waveform basis and freeze mask, empty in the two ways optimcon stores them
    # DIV: 7b1e04c9af62d3580e1cab
    basis = spin_system['control'].get('basis')
    freeze = spin_system['control'].get('freeze')
    have_basis = basis is not None and np.size(basis) > 0
    have_freeze = freeze is not None and np.size(freeze) > 0

    # Freeze masks act on time points, waveform bases mix them
    if have_basis and have_freeze:
        raise ValueError('control.freeze cannot be combined with control.basis.')

    # Translate the basis if necessary
    if have_basis:
        nwaves = basis.shape[0]
        waveform = waveform @ basis

    # Slots the requested level does not fill
    grad = None
    hess = None

    # Decide how much needs computing
    if n_outputs == 2:
        # Preallocate output
        fidelity = np.zeros(npenterms + 1)

        # Calculate the objective
        traj_data, fidelity[0], _, _ = ensemble(waveform, spin_system, n_outputs=GrapeOutputs.FIDELITY)

        # Apply all penalties
        for n in range(npenterms):
            # Calculate the penalty
            pen, _, _ = penalty(
                waveform,
                spin_system['control']['penalties'][n],
                spin_system['control']['l_bound'],
                spin_system['control']['u_bound'],
                n_outputs=DistortionOutputs.WAVEFORM,
            )

            # Add to fidelity array
            fidelity[n + 1] = spin_system['control']['p_weights'][n] * pen

    elif n_outputs == 3:
        # Preallocate output
        fidelity = np.zeros(npenterms + 1)
        grad = np.zeros((waveform.shape[0], waveform.shape[1], npenterms + 1))

        # Calculate the objective and its gradient
        traj_data, fidelity[0], grad[:, :, 0], _ = ensemble(waveform, spin_system, n_outputs=GrapeOutputs.GRADIENT)

        # Apply all penalties
        for n in range(npenterms):
            # Calculate the penalty
            pen, pen_grad, _ = penalty(
                waveform,
                spin_system['control']['penalties'][n],
                spin_system['control']['l_bound'],
                spin_system['control']['u_bound'],
                n_outputs=DistortionOutputs.JACOBIAN,
            )

            # Add to relevant arrays
            fidelity[n + 1] = spin_system['control']['p_weights'][n] * pen
            grad[:, :, n + 1] = spin_system['control']['p_weights'][n] * pen_grad

        # Translate the basis if necessary
        if have_basis:
            # grad has shape (ncontrols, nsteps, npenterms+1)
            # We need to contract the time axis: grad_basis = basis @ grad over axis 1
            grad_out = np.zeros((waveform.shape[0], nwaves, npenterms + 1))
            for p in range(npenterms + 1):
                grad_out[:, :, p] = grad[:, :, p] @ basis.T
            grad = grad_out

    elif n_outputs == 4:
        # Preallocate output
        fidelity = np.zeros(npenterms + 1)
        grad = np.zeros((waveform.shape[0], waveform.shape[1], npenterms + 1))
        hess = np.zeros((waveform.size, waveform.size, npenterms + 1))

        # Calculate objective, gradient, and Hessian
        traj_data, fidelity[0], grad[:, :, 0], hess[:, :, 0] = ensemble(
            waveform, spin_system, n_outputs=GrapeOutputs.HESSIAN
        )

        # Apply all penalties
        for n in range(npenterms):
            # Calculate the penalty
            pen, pen_grad, pen_hess = penalty(
                waveform,
                spin_system['control']['penalties'][n],
                spin_system['control']['l_bound'],
                spin_system['control']['u_bound'],
                n_outputs=DistortionOutputs.HESSIAN,
            )

            # Add to relevant arrays
            fidelity[n + 1] = spin_system['control']['p_weights'][n] * pen
            grad[:, :, n + 1] = spin_system['control']['p_weights'][n] * pen_grad
            hess[:, :, n + 1] = spin_system['control']['p_weights'][n] * pen_hess

        # Translate the basis if necessary
        if have_basis:
            ncontrols = spin_system['control']['ncontrols']
            pulse_nsteps = spin_system['control']['pulse_nsteps']

            # Transform gradients
            grad_out = np.zeros((waveform.shape[0], nwaves, npenterms + 1))
            for p in range(npenterms + 1):
                grad_out[:, :, p] = grad[:, :, p] @ basis.T
            grad = grad_out

            # Preallocate transformed Hessians
            hess_in_basis = np.zeros((nwaves * ncontrols, nwaves * ncontrols, npenterms + 1))

            # Transform Hessians
            for n_h in range(hess.shape[2]):
                # Reorder Hessian
                hess_re = hess_reorder(hess[:, :, n_h], ncontrols, pulse_nsteps)

                # Fold up the block matrix into a 4D tensor, column-major
                hess_re = hess_re.reshape(pulse_nsteps, ncontrols, pulse_nsteps, ncontrols, order='F')

                # Transform the Hessian via basis
                # Contract first time axis
                hess_re = np.tensordot(basis, hess_re, axes=([1], [0]))
                # Contract second time axis
                hess_re = np.tensordot(basis, hess_re, axes=([1], [2]))
                # Reorder: result is (nwaves, ncontrols, nwaves, ncontrols)
                hess_re = hess_re.transpose(1, 2, 0, 3)

                # Unfold the 4D tensor into block matrix, column-major
                hess_re = hess_re.reshape(nwaves * ncontrols, nwaves * ncontrols, order='F')

                # Reorder transformed Hessian
                hess_in_basis[:, :, n_h] = hess_reorder(hess_re, nwaves, ncontrols)

            # Write the result out
            hess = hess_in_basis

    else:
        raise ValueError('n_outputs must be 2, 3, or 4.')

    # Hand the fixed-arity answer back to the client
    return traj_data, fidelity, grad, hess


def _grumble(spin_system: dict, waveform: np.ndarray) -> None:
    """Consistency enforcement."""
    if 'control' not in spin_system:
        raise ValueError('control data missing from spin_system, run optimcon() first.')
    if not np.isrealobj(waveform):
        raise ValueError('waveform must be an array of real numbers.')
    if waveform.shape[0] != spin_system['control']['ncontrols']:
        raise ValueError('the number of rows in waveform must be equal to the number of controls.')
    basis = spin_system['control'].get('basis')
    if basis is not None and np.size(basis) > 0:
        if basis.shape[1] != spin_system['control']['pulse_ntpts']:
            raise ValueError(f'the number of columns in control.basis must be {spin_system["control"]["pulse_ntpts"]}')
        if waveform.shape[1] != basis.shape[0]:
            raise ValueError(f'waveform must have one column per basis function, i.e. {basis.shape[0]} columns.')
    else:
        if waveform.shape[1] != spin_system['control']['pulse_ntpts']:
            raise ValueError(f'waveform must have {spin_system["control"]["pulse_ntpts"]} columns.')
