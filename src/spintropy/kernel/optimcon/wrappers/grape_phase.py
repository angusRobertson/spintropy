"""
Cost function for optimal control using the GRAPE algorithm. Returns
fidelity, gradient and Hessian for a given waveform, specified in po-
lar coordinates. Only the phase channel gradient is returned, the am-
plitude profile is taken as a given.

Syntax:

   traj_data, fidelity, gradient, hessian = grape_phase(
       phi_profile, spin_system, n_outputs=GrapeOutputs.FIDELITY)

Parameters:

   phi_profile   - set of control pulse phases from an amplitude-phase
                   description.

Outputs:

   fidelity      - figure of merit for the overlap of the current state
                   of the system and the desired state(s). When penalty
                   methods are specified, fidelity is returned as an ar-
                   ray separating the penalties from the simulation
                   fidelity.

   gradient      - gradient of the fidelity with respect to the control
                   sequence. When penalty methods are specified, gradi-
                   ent is returned as an array separating penalty gra-
                   dients from the fidelity gradient. None below GRADIENT.

   hessian       - Hessian of the fidelity with respect to the control
                   sequence. None below HESSIAN.

Translated from grape_phase.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grape_phase.m

"""

from __future__ import annotations

import numpy as np

from spintropy.kernel.optimcon.output_levels import GrapeOutputs


def grape_phase(
    phi_profile: np.ndarray,
    spin_system: dict,
    n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY,
) -> tuple[list, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Phase-modulated GRAPE cost function.

    Parameters
    ----------
    phi_profile : np.ndarray
        Phase profiles, shape (n_channels, nsteps).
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
        Fidelity array, shape (npenterms+1,).
    gradient : np.ndarray or None
        Gradient, shape (n_channels, nsteps, npenterms+1);
        None below GrapeOutputs.GRADIENT.
    hessian : np.ndarray or None
        Hessian, shape (numel, numel, npenterms+1);
        None below GrapeOutputs.HESSIAN.
    """
    # Ensure amplitudes is two-dimensional
    amp_profile = np.atleast_2d(spin_system['control']['amplitudes'])
    spin_system['control']['amplitudes'] = amp_profile

    # Check consistency
    _grumble(spin_system, amp_profile, phi_profile)

    # Lazy imports
    from spintropy import grape_xy, hess_reorder, polar2cartesian, cartesian2polar

    # Count penalty terms
    npenterms = len(spin_system['control']['penalties'])

    # Transform into Cartesian coordinates
    n_channels = phi_profile.shape[0]
    nsteps = phi_profile.shape[1]
    waveform_xy = np.zeros((2 * n_channels, nsteps))
    for n in range(n_channels):
        x, y, _, _, _, _, _, _ = polar2cartesian(spin_system['control']['amplitudes'][n, :], phi_profile[n, :])
        waveform_xy[2 * n, :] = x
        waveform_xy[2 * n + 1, :] = y

    # Translate the freeze mask to Cartesians, saving the original for the restore below
    # DIV: c05a9f37e1b8d426af7031
    orig_freeze = spin_system['control'].get('freeze')
    have_freeze = orig_freeze is not None and np.size(orig_freeze) > 0
    if have_freeze:
        freeze = np.asarray(orig_freeze, dtype=bool)
        spin_system['control']['freeze'] = np.kron(freeze, np.array([[1], [1]])).astype(bool)

    # Slots the requested level does not fill
    gradient = None
    hessian = None

    # Wrap in try/finally to restore the spin_system fields changed in place
    try:
        # Decide how much needs computing
        if n_outputs == 2:
            # Call Cartesian GRAPE
            traj_data, fidelity, _, _ = grape_xy(waveform_xy, spin_system, n_outputs=GrapeOutputs.FIDELITY)

        elif n_outputs == 3:
            # Call Cartesian GRAPE
            traj_data, fidelity, grad_xy, _ = grape_xy(waveform_xy, spin_system, n_outputs=GrapeOutputs.GRADIENT)

            # Preallocate the answer
            gradient = np.zeros((n_channels, nsteps, npenterms + 1))

            # Loop over phase tracks
            for n in range(n_channels):
                # Loop over penalty terms
                for k in range(npenterms + 1):
                    # Translate derivatives
                    _, _, _, gradient[n, :, k], _, _, _, _ = cartesian2polar(
                        waveform_xy[2 * n, :], waveform_xy[2 * n + 1, :], grad_xy[2 * n, :, k], grad_xy[2 * n + 1, :, k]
                    )

        elif n_outputs == 4:
            # Call Cartesian ensemble GRAPE
            traj_data, fidelity, grad_xy, hess_xy = grape_xy(waveform_xy, spin_system, n_outputs=GrapeOutputs.HESSIAN)

            # Preallocate the answer
            gradient = np.zeros((n_channels, nsteps, npenterms + 1))
            hessian = np.zeros((phi_profile.size, phi_profile.size, npenterms + 1))

            # Loop over phase tracks
            for n in range(n_channels):
                # Loop over penalty terms
                for k in range(npenterms + 1):
                    # Translate derivatives
                    _, _, _, gradient[n, :, k], _, _, _, _ = cartesian2polar(
                        waveform_xy[2 * n, :], waveform_xy[2 * n + 1, :], grad_xy[2 * n, :, k], grad_xy[2 * n + 1, :, k]
                    )

            # Transform Hessian from n^2 kxk block matrices to k^2 nxn matrices
            ncontrols = spin_system['control']['ncontrols']
            pulse_nsteps = spin_system['control']['pulse_nsteps']
            for m in range(hess_xy.shape[2]):
                hess_xy[:, :, m] = hess_reorder(hess_xy[:, :, m], ncontrols, pulse_nsteps)

            # Loop over phase tracks
            for n in range(n_channels):
                for k in range(n_channels):
                    # Row-side waveform
                    row_x = waveform_xy[2 * n, :]
                    row_y = waveform_xy[2 * n + 1, :]

                    # Column-side waveform
                    col_x = waveform_xy[2 * k, :]
                    col_y = waveform_xy[2 * k + 1, :]

                    # Loop over penalties
                    for m in range(npenterms + 1):
                        # Gradients
                        Dx = grad_xy[2 * n, :, m]
                        Dy = grad_xy[2 * n + 1, :, m]

                        # Hessian blocks (2*pulse_nsteps rows for channel n,
                        # 2*pulse_nsteps cols for channel k)
                        row_start = 2 * pulse_nsteps * n
                        row_end = 2 * pulse_nsteps * (n + 1)
                        col_start = 2 * pulse_nsteps * k
                        col_end = 2 * pulse_nsteps * (k + 1)
                        hess_block = hess_xy[row_start:row_end, col_start:col_end, m]

                        # Extract sub-blocks
                        half = pulse_nsteps
                        Dxx = hess_block[:half, :half]
                        Dxy = hess_block[:half, half:]
                        Dyx = hess_block[half:, :half]
                        Dyy = hess_block[half:, half:]

                        # Translate second derivatives
                        Dpp = (
                            np.outer(row_y, col_y) * Dxx
                            + np.outer(row_x, col_x) * Dyy
                            - np.outer(row_x, col_y) * Dyx
                            - np.outer(row_y, col_x) * Dxy
                        )
                        if n == k:
                            Dpp = Dpp - np.diag(row_x * Dx) - np.diag(row_y * Dy)

                        # Make the phase Hessian
                        h_row_start = pulse_nsteps * n
                        h_row_end = pulse_nsteps * (n + 1)
                        h_col_start = pulse_nsteps * k
                        h_col_end = pulse_nsteps * (k + 1)
                        hessian[h_row_start:h_row_end, h_col_start:h_col_end, m] = Dpp

            # Match the Hessian ordering to column-major vectorisation
            for m in range(npenterms + 1):
                hessian[:, :, m] = hess_reorder(hessian[:, :, m], pulse_nsteps, n_channels)

        else:
            raise ValueError('n_outputs must be 2, 3, or 4.')

    finally:
        # Restore freeze mask (kron doubles it for Cartesian conversion)
        if have_freeze:
            spin_system['control']['freeze'] = orig_freeze

    # Hand the fixed-arity answer back to the client
    return traj_data, fidelity, gradient, hessian


def _grumble(
    spin_system: dict,
    amp_profile: np.ndarray,
    phi_profile: np.ndarray,
) -> None:
    """Consistency enforcement."""
    if 'control' not in spin_system:
        raise ValueError('control data missing from spin_system, run optimcon() first.')
    if spin_system['control']['ncontrols'] % 2 != 0:
        raise ValueError('phase-amplitude optimisations must have an even number of controls.')
    if not np.isrealobj(amp_profile):
        raise ValueError('amp_profile must be an array of real numbers.')
    if np.any(amp_profile < 0):
        raise ValueError('all elements of amp_profile must be non-negative.')
    if not np.isrealobj(phi_profile):
        raise ValueError('phi_profile must be an array of real numbers.')
    if amp_profile.size != phi_profile.size:
        raise ValueError('amp_profile and phi_profile must have the same number of elements.')
    if amp_profile.shape[0] != spin_system['control']['ncontrols'] // 2:
        raise ValueError('the number of rows in amp_profile must be half the number of controls.')
    if phi_profile.shape[0] != spin_system['control']['ncontrols'] // 2:
        raise ValueError('the number of rows in phi_profile must be half the number of controls.')

    integrator = spin_system['control']['integrator']
    if integrator == 'rectangle':
        if amp_profile.shape[1] != spin_system['control']['pulse_nsteps']:
            raise ValueError('the number of columns in amp_profile must be equal to the number of time steps.')
        if phi_profile.shape[1] != spin_system['control']['pulse_nsteps']:
            raise ValueError('the number of columns in phi_profile must be equal to the number of time steps.')
    elif integrator == 'trapezium':
        if amp_profile.shape[1] != spin_system['control']['pulse_nsteps'] + 1:
            raise ValueError('the number of columns in amp_profile must be (number of time steps)+1.')
        if phi_profile.shape[1] != spin_system['control']['pulse_nsteps'] + 1:
            raise ValueError('the number of columns in phi_profile must be (number of time steps)+1.')
    else:
        raise ValueError('unknown time propagation algorithm.')
