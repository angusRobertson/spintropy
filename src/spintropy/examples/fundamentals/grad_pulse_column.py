"""
One column of the homospoil trajectory: the parfor loop body of the
gradient-pulse test in fundamentals.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The body returns one COLUMN of the trajectory. pfg_test_1 writes
rho_stack[:, t_idx], and rho_stack is a complex states-by-steps array,
so the returned vector runs along the state index while t_idx selects the
column. The call site slice-assigns it back into that preallocation.

This is not the same body as grad_sandw_column and the two must never be
merged. pfg_test_1 calls the seven-argument grad_pulse on a single
gradient pulse; pfg_test_2 calls the eight-argument grad_sandw on a
gradient sandwich, with an extra propagator and with vector-valued
strengths, durations and shape factors.

Syntax:

    rho_t = grad_pulse_column(t_idx, time_axis, spin_system, L, rho,
                              gradient_strength, sample_length,
                              gradient_shape_factor)

Parameters:

    t_idx                 - index of the gradient duration
                            in time_axis

    time_axis             - gradient pulse durations,
                            seconds

    spin_system           - Spinach spin system object

    L                     - system Liouvillian

    rho                   - initial state vector, held as
                            a 2-D column by the example

    gradient_strength     - gradient amplitude, Gauss/cm

    sample_length         - sample length, cm

    gradient_shape_factor - gradient shape factor, 1 for
                            a rectangular gradient pulse

Outputs:

    rho_t                 - state vector after a gradient
                            pulse of duration
                            time_axis[t_idx], integrated
                            over the sample coordinate;
                            one column of the trajectory

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import grad_pulse


def grad_pulse_column(t_idx, time_axis, spin_system, L, rho, gradient_strength, sample_length, gradient_shape_factor):
    """One column of the homospoil trajectory.

    Parameters
    ----------
    t_idx : int
        Index of the gradient duration in ``time_axis``.

    time_axis : ndarray
        Gradient pulse durations, seconds.

    spin_system : dict
        Spinach spin system object.

    L : ndarray or sparse matrix
        System Liouvillian.

    rho : ndarray
        Initial state vector, a 2-D column of shape
        ``(nstates, 1)`` as the example builds it.

    gradient_strength : float
        Gradient amplitude, Gauss/cm.

    sample_length : float
        Sample length, cm.

    gradient_shape_factor : float
        Gradient shape factor; 1 for a rectangular pulse.

    Returns
    -------
    rho_t : ndarray
        The state vector after a gradient pulse of duration
        ``time_axis[t_idx]``, as a 1-D array of length
        ``nstates`` -- one column of the trajectory.
    """

    # Apply a gradient pulse of the selected duration
    duration = time_axis[t_idx]
    # KEEP: d2f6f1e79bd7548d7a18f5
    return grad_pulse(
        spin_system, L, rho.ravel(), gradient_strength, sample_length, duration, gradient_shape_factor
    ).ravel()
