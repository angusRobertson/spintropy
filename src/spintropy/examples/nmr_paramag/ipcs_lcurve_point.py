"""
One point of a regularisation-parameter L-curve: the parfor loop body shared
by the five pseudocontact-shift inverse-problem L-curve scans of nmr_paramag.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The cubic grid edge arrives as a broadcast argument rather than being named
in the body, because it is the second argument of ipcs() and the only thing
in which the scans differ: the four carb_anh scans pass 64 and the calbindin
one passes 128. One body therefore serves all five scans.

Two values come back per iteration, so the body returns a tuple, and the
call sites unpack it in item order into their two preallocated arrays.

Syntax:

    err_n, reg_n = ipcs_lcurve_point(n, parameters, grid_size, lam)

Parameters:

    n           - index into the regularisation
                  parameter array

    parameters  - ipcs() solver parameters

    grid_size   - points per dimension of the
                  source cube, the second argu-
                  ment of ipcs(): 64 for the
                  four carb_anh scans, 128 for
                  the calbindin one

    lam         - the whole regularisation para-
                  meter array, indexed here
                  at n

Outputs:

    err_n       - least squares error at lam[n]

    reg_n       - Tikhonov penalty at lam[n],
                  divided by lam[n]

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import ipcs


def ipcs_lcurve_point(n, parameters, grid_size, lam):
    """
    One regularisation parameter of a PCS inverse-problem L-curve.

    Parameters
    ----------
    n : int
        Index into the regularisation parameter array ``lam``.

    parameters : dict
        Solver parameters handed straight to ``ipcs()``.

    grid_size : int
        Points per dimension of the source cube -- the second,
        positional argument of ``ipcs()``. It is a count of grid
        points, not the physical box size.

    lam : ndarray
        The whole regularisation parameter array. Indexed inside
        the body at ``n``.

    Returns
    -------
    err_n : float
        Least squares error returned by ``ipcs()`` at ``lam[n]``.

    reg_n : float
        Tikhonov penalty returned by ``ipcs()`` at ``lam[n]``,
        divided by ``lam[n]``.
    """

    _, _, _, err_n, _, reg_n = ipcs(parameters, grid_size, lam[n])
    # KEEP: 8afe21ee201a5ac3add648
    reg_n = reg_n / lam[n]

    return err_n, reg_n
