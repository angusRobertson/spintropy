"""
One column of the gradient-sandwich coherence diagram: the parfor loop body
of the gradient-sandwich test in fundamentals.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The body returns one COLUMN of the trajectory. pfg_test_2 writes
rho_stack[:, time_idx], and rho_stack is a complex states-by-steps array,
so the returned vector runs along the state index while time_idx selects the
column. The call site slice-assigns it back into that preallocation.

Only the SECOND gradient duration is scanned. durs is the pair of nominal
durations and time_axis runs from 0 to sum(durs); the loop replaces element
two of a copy of durs and leaves element one alone, which is what makes the
sandwich refocus and then defocus again as the scan proceeds.

This is not the same body as grad_pulse_column and the two must never be
merged. pfg_test_2 calls the eight-argument grad_sandw, which takes an
extra propagator P and vector-valued strengths, durations and shape factors;
pfg_test_1 calls the seven-argument grad_pulse on a single gradient
pulse and has no durations copy step at all.

Syntax:

    rho_t = grad_sandw_column(time_idx, durs, time_axis, spin_system, H,
                              rho, P, gradient_strengths, sample_length,
                              gradient_shape_factors)

Parameters:

    time_idx               - index of the second gradient
                             duration in time_axis

    durs                   - the two nominal gradient
                             durations, seconds

    time_axis              - durations to give the second
                             gradient, seconds

    spin_system            - Spinach spin system object

    H                      - system Liouvillian

    rho                    - initial state vector, held as
                             a 2-D column by the example

    P                      - propagator for everything
                             between the two gradients

    gradient_strengths     - amplitudes of the two
                             gradients, Gauss/cm

    sample_length          - sample length, cm

    gradient_shape_factors - shape factors of the two
                             gradients, [1, 1] for
                             rectangular gradient pulses

Outputs:

    rho_t                  - state vector after a gradient
                             sandwich whose second gradient
                             lasts time_axis[time_idx],
                             integrated over the sample
                             coordinate; one column of the
                             trajectory

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import grad_sandw


def grad_sandw_column(
    time_idx, durs, time_axis, spin_system, H, rho, P, gradient_strengths, sample_length, gradient_shape_factors
):
    """One column of the gradient-sandwich coherence diagram.

    Parameters
    ----------
    time_idx : int
        Index of the second gradient duration in ``time_axis``.

    durs : ndarray
        The two nominal gradient durations, seconds. Read only:
        the body scans a copy of it.

    time_axis : ndarray
        Durations to give the second gradient, seconds.

    spin_system : dict
        Spinach spin system object.

    H : ndarray or sparse matrix
        System Liouvillian.

    rho : ndarray
        Initial state vector, a 2-D column of shape
        ``(nstates, 1)`` as the example builds it.

    P : ndarray or sparse matrix
        Propagator for everything happening between the two
        gradients.

    gradient_strengths : ndarray
        Amplitudes of the two gradients, Gauss/cm.

    sample_length : float
        Sample length, cm.

    gradient_shape_factors : ndarray
        Shape factors of the two gradients; ``[1, 1]`` for
        rectangular pulses.

    Returns
    -------
    rho_t : ndarray
        The state vector after a gradient sandwich whose second
        gradient lasts ``time_axis[time_idx]``, as a 1-D array of
        length ``nstates`` -- one column of the trajectory.
    """

    # Give the second gradient the selected duration
    # KEEP: 3fb26268f5f38155f48405
    durations_temp = durs.copy()
    durations_temp[1] = time_axis[time_idx]

    # Apply the gradient sandwich
    # KEEP: 9a92ce2b9b02faa977ce1e
    return grad_sandw(
        spin_system, H, rho.ravel(), P, gradient_strengths, sample_length, durations_temp, gradient_shape_factors
    ).ravel()
