"""
One step of a direction cosine matrix trajectory, converted into a Wigner D
matrix: the parfor loop body shared by the DCM-to-Wigner loops in
correlation_function_1, correlation_function_2, correlation_function_3 and
correlation_function_4.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The rank arrives as an argument rather than being named in the body: the
four examples set L=2, 2, 2 and 4, and their loop bodies are otherwise
identical. One body therefore serves all four examples.

Syntax:

    w = dcm_to_wigner(n, DCMT, L)

Parameters:

    n     - index of the Monte-Carlo step
            in the DCM trajectory

    DCMT  - direction cosine matrix traj-
            ectory, a 3x3xnpoints array

    L     - rank of the Wigner matrix

Outputs:

    w     - the (2*L+1)x(2*L+1) Wigner D
            matrix of that step

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import dcm2euler, wigner


def dcm_to_wigner(n, DCMT, L):
    """
    One step of a DCM trajectory as a Wigner D matrix.

    Parameters
    ----------
    n : int
        Index of the Monte-Carlo step along ``DCMT``.

    DCMT : ndarray
        Direction cosine matrix trajectory, shape
        ``(3, 3, npoints)``, real.

    L : int
        Rank of the Wigner matrix. 2 in
        correlation_function_1 to _3, 4 in
        correlation_function_4.

    Returns
    -------
    w : ndarray
        Wigner D matrix of this step, shape
        ``(2*L+1, 2*L+1)``, complex.
    """

    # Pull a DCM out
    # DIV: 581698f2d9a0e907d0deb7
    dcm = DCMT[:, :, n]

    # Convert into Euler angles
    alp, bet, gam = dcm2euler(dcm)

    # Convert into Wigner functions
    return wigner(L, alp, bet, gam)
