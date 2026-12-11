"""
Shaped pulse function using Cartesian coordinates. Applies a user-
specified pulse shape on user-specified operators while the rest of
the drift Liouvillian continues to affect the spin system.

Syntax:

    rho, traj, P = shaped_pulse_xy(spin_system, drift, controls,
                                    amplitudes, slice_durs, rho, method)

Parameters:

    drift - the drift Liouvillian, the part of the Liouvillian that
            should continue running in the background. This should
            include the transmitter offset term, if any.

    controls - a list of control operators corresponding to each
               channel, this may include operators for spatial degrees
               of freedom, such as gradients and diffusion.

    amplitudes - a list of control amplitude arrays in rad/s, one
                 array per control channel; the elements of each array
                 correspond to different time points.

    slice_durs - an array containing the duration of each pulse slice,
                 seconds. For piecewise-constant methods, the number of
                 durations should be equal to the number of amplitudes.
                 For piecewise-linear methods, there should be one ele-
                 ment more in the amplitude array.

    rho - initial state vector or a bookshelf matrix thereof

    method - propagation method and product quadrature:

               Krylov algorithm (usually faster for calls with one
               and two outputs):

                  'expv-pwc' - piecewise-constant
                  'expv-pwl' - 2nd order Lie quadrature

               Explicit matrix exponentiation (usually faster for
               calls with three outputs):

                  'expm-pwc' - piecewise-constant
                  'expm-pwl' - 2nd order Lie quadrature

               Spinach evolution function call (do not choose un-
               less you have a specific good reason):

                  'evol-pwc' - piecewise-constant
                  'evol-pwl' - 2nd order Lie quadrature

Outputs:

    rho  - state vector for the final state, or a stack thereof

    traj - system trajectory as a list of length (nsteps+1),
           the first point is the initial condition

    P    - effective pulse propagator (expensive, best avoided)

Translated from shaped_pulse_xy.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.acharya@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=shaped_pulse_xy.m

"""

from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sps
from spintropy import report, clean_up, num2str, step, propagator, evolution, isergen
from spintropy.kernel.backend import to_gpu, to_cpu


def shaped_pulse_xy(
    spin_system: dict,
    drift: np.ndarray | sps.spmatrix,
    controls: list[np.ndarray | sps.spmatrix],
    amplitudes: list[np.ndarray | sps.spmatrix | int | float | complex | np.number],
    slice_durs: np.ndarray | sps.spmatrix | int | float | np.integer | np.floating,
    rho: np.ndarray | sps.spmatrix,
    method: str,
    return_traj: bool = False,
    return_prop: bool = False,
) -> tuple[np.ndarray | sps.spmatrix, list, np.ndarray | sps.spmatrix]:
    """Shaped pulse in Cartesian coordinates.

    Always returns the triple (rho, traj, P); traj is None unless
    return_traj is set, and P is None unless return_prop is set.

    Both flags are off by default, so a caller that wants only rho pays
    for neither. The propagator in particular is ruinous: it is a full
    square matrix over the state space, and in a Fokker-Planck imaging
    context that is 48000-by-48000 (34 GiB dense) or worse. The module
    header calls it "expensive, best avoided", so it is computed only
    when asked for.

    The durations and each amplitude table are read element by element
    in MATLAB's column-major order, whatever their shape, so a number in
    slice_durs is a pulse of one slice, and a number in amplitudes is a
    table of one amplitude.
    """

    # Check consistency
    _grumble(drift, controls, amplitudes, slice_durs, rho, method)

    # The durations and the amplitude tables as vectors in MATLAB's linear order, the durations as doubles
    # DIV: ca41ed825ebf058e755ef0
    if sps.issparse(slice_durs):
        slice_durs = slice_durs.toarray()
    slice_durs = np.ravel(np.asarray(slice_durs, dtype=float), order='F')
    amplitudes = [
        np.ravel(amplitudes[k].toarray() if sps.issparse(amplitudes[k]) else np.asarray(amplitudes[k]), order='F')
        for k in range(len(amplitudes))
    ]

    # Start feedback timer
    feedback = time.time()

    # Get the trajectory started, if requested
    traj = None
    if return_traj:
        # Preallocate as a list, first element is initial condition
        traj = [None] * (slice_durs.size + 1)
        traj[0] = rho.copy() if hasattr(rho, 'copy') else rho

    # Get the propagator started, if requested
    P = None
    if return_prop:
        P = sps.eye(drift.shape[0], format='csc', dtype=complex)

    # Move appropriate things to GPU
    want_gpu = 'gpu' in spin_system['sys']['enable']
    if want_gpu:
        drift = to_gpu(drift)
        controls = [to_gpu(controls[n]) for n in range(len(controls))]
        rho = to_gpu(rho)
        if return_prop:
            P = to_gpu(P)

    # Extract method prefix ('expv', 'expm' or 'evol') and quadrature type ('pwc' or 'pwl')
    method_prefix = method[:4]
    quad_type = method[5:8]

    # Decide propagation method
    if method_prefix == 'expv':
        # Krylov method - loop over pulse slices
        for n in range(slice_durs.size):
            # Decide the quadrature
            if quad_type == 'pwc':
                # Grab the drift
                slice_oper = drift.copy() if hasattr(drift, 'copy') else drift

                # Add controls
                for k in range(len(controls)):
                    slice_oper = slice_oper + amplitudes[k][n] * controls[k]

                # Apply the evolution slice
                rho = step(spin_system, slice_oper, rho, slice_durs[n])

                # Update the propagator
                if return_prop:
                    if spin_system['bas']['formalism'] == 'zeeman-hilb':
                        # Compute slice propagator
                        PS = propagator(spin_system, slice_oper, slice_durs[n])

                        # Move the slice propagator to GPU
                        # DIV: b72a53eab5bc720ff24155
                        if want_gpu:
                            PS = to_gpu(PS)

                        # Accumulate the one-sided product
                        P = PS @ P
                    else:
                        P = step(spin_system, slice_oper, P, slice_durs[n])
                    P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

            elif quad_type == 'pwl':
                # Grab left and right edge drifts
                slice_oper_l = drift.copy() if hasattr(drift, 'copy') else drift
                slice_oper_r = drift.copy() if hasattr(drift, 'copy') else drift

                # Add controls
                for k in range(len(controls)):
                    slice_oper_l = slice_oper_l + amplitudes[k][n] * controls[k]
                    slice_oper_r = slice_oper_r + amplitudes[k][n + 1] * controls[k]

                # Apply the evolution slice
                rho = step(spin_system, [slice_oper_l, slice_oper_r], rho, slice_durs[n])

                # Update pulse propagator
                if return_prop:
                    if spin_system['bas']['formalism'] == 'zeeman-hilb':
                        # Build the evolution generator
                        slice_oper = isergen(slice_oper_l, None, slice_oper_r, slice_durs[n])

                        # Compute slice propagator
                        PS = propagator(spin_system, slice_oper, slice_durs[n])

                        # Move the slice propagator to GPU
                        # DIV: f9808439b6863ed1c16ea5
                        if want_gpu:
                            PS = to_gpu(PS)

                        # Accumulate the one-sided product
                        P = PS @ P
                    else:
                        P = step(spin_system, [slice_oper_l, slice_oper_r], P, slice_durs[n])
                    P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

            else:
                # Complain and bomb out
                raise ValueError('unknown product quadrature type.')

            # Store trajectory element
            if return_traj:
                traj[n + 1] = rho.copy() if hasattr(rho, 'copy') else rho

            # Inform the user
            if (n == slice_durs.size - 1) or (time.time() - feedback > 1):
                # Report the progress
                report(spin_system, f'shaped pulse slice {num2str(n + 1)}/{num2str(slice_durs.size)}...')

                # Restart timer
                feedback = time.time()

    elif method_prefix == 'expm':
        # Matrix exponentiation - loop over pulse slices
        for n in range(slice_durs.size):
            # Decide the quadrature
            if quad_type == 'pwc':
                # Grab the drift
                slice_oper = drift.copy() if hasattr(drift, 'copy') else drift

                # Add controls
                for k in range(len(controls)):
                    slice_oper = slice_oper + amplitudes[k][n] * controls[k]

            elif quad_type == 'pwl':
                # Grab left and right point drifts
                slice_oper_l = drift.copy() if hasattr(drift, 'copy') else drift
                slice_oper_r = drift.copy() if hasattr(drift, 'copy') else drift

                # Add controls
                for k in range(len(controls)):
                    slice_oper_l = slice_oper_l + amplitudes[k][n] * controls[k]
                    slice_oper_r = slice_oper_r + amplitudes[k][n + 1] * controls[k]

                # Build the evolution generator
                slice_oper = isergen(slice_oper_l, None, slice_oper_r, slice_durs[n])

            else:
                # Complain and bomb out
                raise ValueError('unknown product quadrature type.')

            # Compute slice propagator
            PS = propagator(spin_system, slice_oper, slice_durs[n])

            # Move the slice propagator to GPU
            if want_gpu:
                PS = to_gpu(PS)

            # Update state
            formalism = spin_system['bas']['formalism']

            if formalism in ('sphten-liouv', 'zeeman-liouv', 'zeeman-wavef'):
                # One-sided
                rho = PS @ rho

            elif formalism == 'zeeman-hilb':
                # Two-sided
                rho = PS @ rho @ PS.conj().T

            else:
                # Complain and bomb out
                raise ValueError('unknown formalism specification.')

            # Store trajectory element
            if return_traj:
                traj[n + 1] = rho.copy() if hasattr(rho, 'copy') else rho

            # Update pulse propagator
            if return_prop:
                P = clean_up(spin_system, PS @ P, spin_system['tols']['prop_chop'])

            # Inform the user
            if (n == slice_durs.size - 1) or (time.time() - feedback > 1):
                # Report the progress
                report(spin_system, f'shaped pulse slice {num2str(n + 1)}/{num2str(slice_durs.size)}...')

                # Restart timer
                feedback = time.time()

    elif method_prefix == 'evol':
        # Spinach evolution() call - loop over pulse slices
        for n in range(slice_durs.size):
            # Decide the quadrature
            if quad_type == 'pwc':
                # Grab the drift
                slice_oper = drift.copy() if hasattr(drift, 'copy') else drift

                # Add controls
                for k in range(len(controls)):
                    slice_oper = slice_oper + amplitudes[k][n] * controls[k]

            elif quad_type == 'pwl':
                # Grab left and right point drifts
                slice_oper_l = drift.copy() if hasattr(drift, 'copy') else drift
                slice_oper_r = drift.copy() if hasattr(drift, 'copy') else drift

                # Add controls
                for k in range(len(controls)):
                    slice_oper_l = slice_oper_l + amplitudes[k][n] * controls[k]
                    slice_oper_r = slice_oper_r + amplitudes[k][n + 1] * controls[k]

                # Build the evolution generator
                slice_oper = isergen(slice_oper_l, None, slice_oper_r, slice_durs[n])

            else:
                # Complain and bomb out
                raise ValueError('unknown product quadrature type.')

            # Evolve the state
            rho = evolution(spin_system, slice_oper, None, rho, slice_durs[n], 1, 'final')

            # Store trajectory element
            if return_traj:
                traj[n + 1] = rho.copy() if hasattr(rho, 'copy') else rho

            # Update pulse propagator
            if return_prop:
                if spin_system['bas']['formalism'] == 'zeeman-hilb':
                    # Compute slice propagator
                    PS = propagator(spin_system, slice_oper, slice_durs[n])

                    # Move the slice propagator to GPU
                    # DIV: 7b7c7b8cd9e5089b16d9b6
                    if want_gpu:
                        PS = to_gpu(PS)

                    # Accumulate the one-sided product
                    P = PS @ P
                else:
                    P = evolution(spin_system, slice_oper, None, P, slice_durs[n], 1, 'final')
                P = clean_up(spin_system, P, spin_system['tols']['prop_chop'])

            # Inform the user
            if (n == slice_durs.size - 1) or (time.time() - feedback > 1):
                # Report the progress
                report(spin_system, f'shaped pulse slice {num2str(n + 1)}/{num2str(slice_durs.size)}...')

                # Restart timer
                feedback = time.time()

    else:
        # Complain and bomb out
        raise ValueError('unknown propagation method.')

    # Retrieve the outputs from GPU
    if want_gpu:
        rho = to_cpu(rho)
        if return_traj:
            traj = [to_cpu(traj[n]) for n in range(len(traj))]
        if return_prop:
            P = to_cpu(P)

    return rho, traj, P


def _grumble(
    drift: np.ndarray | sps.spmatrix,
    controls: list[np.ndarray | sps.spmatrix],
    amplitudes: list[np.ndarray | sps.spmatrix | int | float | complex | np.number],
    slice_durs: np.ndarray | sps.spmatrix | int | float | np.integer | np.floating,
    rho: np.ndarray | sps.spmatrix,
    method: str,
) -> None:
    """Input validation for shaped_pulse_xy."""

    if not hasattr(drift, 'shape') or drift.shape[0] != drift.shape[1]:
        raise ValueError('drift operator must be a square matrix.')

    if not isinstance(controls, list) or len(controls) == 0:
        raise ValueError('controls must be a list of matrices.')

    for n in range(len(controls)):
        if not hasattr(controls[n], 'shape'):
            raise ValueError('control operators must be matrices.')
        if controls[n].shape[0] != controls[n].shape[1] or controls[n].shape[0] != drift.shape[0]:
            raise ValueError('control operators must have the same size as drift.')

    # Durations are real numbers of a numeric type, finite and non-negative; booleans and text are not numeric
    # DIV: 51e28c0b77919fde8204c9
    slice_durs = np.asarray(slice_durs.toarray() if sps.issparse(slice_durs) else slice_durs)
    if slice_durs.dtype.kind not in 'iuf' or not np.all(np.isfinite(slice_durs)) or np.any(slice_durs < 0):
        raise ValueError('slice_durs must be a vector of finite non-negative real numbers.')

    if not isinstance(method, str) or method not in (
        'expv-pwc',
        'expv-pwl',
        'expm-pwc',
        'expm-pwl',
        'evol-pwc',
        'evol-pwl',
    ):
        raise ValueError('method must be a supported propagation method string.')

    if not isinstance(amplitudes, list) or len(amplitudes) == 0:
        raise ValueError('amplitudes must be a list of arrays.')

    if len(amplitudes) != len(controls):
        raise ValueError('amplitudes must have one element per control operator.')

    # Extract quadrature type from method string
    quad_type = method[5:8] if len(method) >= 8 else ''

    for n in range(len(amplitudes)):
        # Each amplitude table is of a numeric type; booleans and text are not numeric
        amp_n = np.asarray(amplitudes[n].toarray() if sps.issparse(amplitudes[n]) else amplitudes[n])
        if amp_n.dtype.kind not in 'iufc':
            raise ValueError('all elements of amplitudes list must be arrays.')
        if quad_type == 'pwl' and amp_n.size != slice_durs.size + 1:
            raise ValueError(
                'slice_durs must have one fewer element than amplitude tables for 2nd order Lie product quadrature.'
            )
        if quad_type == 'pwc' and amp_n.size != slice_durs.size:
            raise ValueError(
                'slice_durs must have the same number of elements as '
                'amplitude tables for piecewise-constant product quadrature.'
            )

    rho_rows = rho.shape[0] if hasattr(rho, 'shape') else len(rho)
    if drift.shape[1] != rho_rows:
        raise ValueError('the dimensions of drift and rho must agree.')
