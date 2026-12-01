"""
One orientation of the adiabatically-eliminated relaxation superoperator: the
parfor loop body of the spherical average in nuclear_relaxation_1.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The spherical-average weight is applied INSIDE the body rather than in the
client fold, so the weighted term is what one iteration produces and the
accumulation is a plain add. The call site in nuclear_relaxation_1
therefore folds with operator.add from initial=, a complex 4x4 matrix of
zeros.

This body serves exactly one site, and it is deliberately not shared with
the other example body that also opens with orientation(): ngce_test
stores the bare orientation() result and does nothing else, where this one
adds the isotropic part and the non-interacting relaxation, runs adelim
over a 1020-state fast block, and weights a 4x4 result.

Syntax:

    R_n = orientation_adelim_rate(n, I, Q, alphas, betas, gammas, R_ni,
                                  spin_system, fast_idx, slow_idx, weights)

Parameters:

    n           - index of the orientation in
                  the spherical averaging grid

    I           - isotropic part of the lab-frame
                  Hamiltonian superoperator, the
                  first output of hamiltonian()

    Q           - rotational basis, the second
                  output of hamiltonian()

    alphas      - grid alpha angles, radians

    betas       - grid beta angles, radians

    gammas      - grid gamma angles, radians

    R_ni        - non-interacting relaxation
                  superoperator

    spin_system - spin system object, passed on
                  to adelim()

    fast_idx    - indices of the states involving
                  the fast subsystem

    slow_idx    - indices of the states involving
                  the slow subsystem only

    weights     - spherical averaging weights

Outputs:

    R_n         - this orientation's weighted con-
                  tribution to the averaged relax-
                  ation superoperator

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import adelim, orientation


def orientation_adelim_rate(n, I, Q, alphas, betas, gammas, R_ni, spin_system, fast_idx, slow_idx, weights):
    """One orientation's weighted contribution to the averaged relaxation superoperator.

    Parameters
    ----------
    n : int
        Index of the orientation in the spherical averaging grid.

    I : ndarray or sparse matrix
        Isotropic part of the lab-frame Hamiltonian
        superoperator.

    Q : list
        Rotational basis, as returned by ``hamiltonian()``.

    alphas : ndarray
        Grid alpha angles, in radians.

    betas : ndarray
        Grid beta angles, in radians.

    gammas : ndarray
        Grid gamma angles, in radians.

    R_ni : ndarray or sparse matrix
        Non-interacting relaxation superoperator.

    spin_system : dict
        Spin system object, passed on to ``adelim()``.

    fast_idx : list
        Indices of the states involving the fast subsystem.

    slow_idx : list
        Indices of the states involving the slow subsystem only.

    weights : ndarray
        Spherical averaging weights.

    Returns
    -------
    R_n : ndarray or sparse matrix
        This orientation's weighted contribution to the
        averaged relaxation superoperator.
    """

    # Liouvillian with non-interacting relaxation
    L = I + orientation(Q, [alphas[n], betas[n], gammas[n]]) + 1j * R_ni

    # Adiabatic elimination at the current orientation
    _, R_curr = adelim(spin_system, L, fast_idx, slow_idx)

    # Spherical average
    # KEEP: cc78127001febda158d597
    return weights[n] * R_curr
