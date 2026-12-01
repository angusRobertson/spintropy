"""
One power level of a Hartmann-Hahn matching curve: the parfor loop body
shared by the one-dimensional spin-lock power scans in cp_matching_1,
cp_matching_2 and cp_matching_4.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The fixed second-row spin-lock amplitude arrives as a broadcast argument
rather than being written into the body, because that is the only thing the
three examples disagree on: cp_matching_1 and cp_matching_4 use 50e3 where
cp_matching_2 uses 1e3, in the same matrix slot. It is called nx_power after
parameters['irr_opers'][1], the Nx operator that row drives, so a call site
that passed the 1H value there is visibly wrong.

The pulse sequence arrives the same way, as the handle the examples pass on
to singlerot().

This is NOT the body of cp_matching_3, and cp_match_intensity_2d is a
separate file rather than a mode of this one. Here the loop item indexes the
FIRST row of irr_powers -- the scanned 1H spin-lock -- and the second row is
a fixed literal. In cp_matching_3 the loop item is k and it indexes the
SECOND row, the 15N spin-lock, while the enclosing serial loop variable n
drives the first. A merged body would have to put the item in a different
row for one of its call sites, which swaps the two RF channels and ships a
transposed cp map.

Syntax:

    cp_n = cp_match_intensity(n, parameters, powers, nx_power,
                              spin_system, sequence)

Parameters:

    n           - index of the power level in
                  the powers list

    parameters  - MAS simulation parameters,
                  copied before one field is
                  set

    powers      - the 1H spin-lock power le-
                  vels being scanned, Hz

    nx_power    - the fixed 15N spin-lock am-
                  plitude, Hz; it drives
                  parameters['irr_opers'][1]

    spin_system - Spinach spin system object

    sequence    - pulse sequence handle, the
                  second argument of
                  singlerot()

Outputs:

    cp_n        - the 15N signal at this pow-
                  er level, a.u.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import singlerot


def cp_match_intensity(n, parameters, powers, nx_power, spin_system, sequence):
    """
    One power level's 15N cross-polarisation signal.

    Parameters
    ----------
    n : int
        Index of the power level in ``powers``.

    parameters : dict
        MAS simulation parameters. Copied before
        ``irr_powers`` is set, so the caller's dictionary
        is untouched.

    powers : ndarray
        The 1H spin-lock power levels being scanned, in Hz.

    nx_power : float
        The fixed 15N spin-lock amplitude, in Hz. It drives
        ``parameters['irr_opers'][1]``, which is Nx.

    spin_system : dict
        Spinach spin system object.

    sequence : callable
        Pulse sequence handle passed on to ``singlerot()``.

    Returns
    -------
    cp_n : float
        The 15N signal at this power level, in arbitrary
        units.
    """

    # MAS parameters
    # KEEP: 5ecebc96e9f2e08307c766
    localpar = dict(parameters)
    # DIV: 021a87ac49b093b0bbffe6
    localpar['irr_powers'] = np.vstack([powers[n] * np.ones(10), nx_power * np.ones(10)])

    # Simulation
    fid = singlerot(spin_system, sequence, localpar, 'nmr')
    # KEEP: c92a96e46bc033153349f3
    return np.real(fid[-1])
