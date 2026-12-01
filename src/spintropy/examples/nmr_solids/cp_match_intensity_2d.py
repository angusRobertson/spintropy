"""
One cell of a two-dimensional Hartmann-Hahn matching map: the parfor loop
body of the inner k loop in cp_matching_3.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The loop item is k and it indexes the SECOND row of irr_powers, the 15N
spin-lock. The FIRST row is driven by n, the variable of the enclosing serial
loop, which is therefore a broadcast argument. The signature puts k first
because it is the loop item and n fourth because it is broadcast; that reads
oddly beside cp_match_intensity, and it is what the loop structure requires.

This body is deliberately NOT cp_match_intensity, and the difference is
arithmetic rather than cosmetic. There the loop item indexes the first row
and the second row is a fixed literal; here the loop item indexes the second
row and the first is fixed by the enclosing loop. Since parameters['spins']
is ['1H', '15N'] and parameters['irr_opers'] is [Hx, Nx] in all four
cp_matching examples, the first row is always the 1H spin-lock and the
second always the 15N one: cp_matching_1/2/4 scan the 1H power at fixed
15N, cp_matching_3 scans the 15N power at fixed 1H. A single body has one
item, so a merged signature would have to put that item in a different row
for cp_matching_3 than for the other three -- i.e. swap the two RF channels
-- and would ship a transposed cp map.

The pulse sequence arrives as a broadcast argument, as the handle the
example passes on to singlerot().

Syntax:

    cp_nk = cp_match_intensity_2d(k, parameters, powers, n,
                                  spin_system, sequence)

Parameters:

    k           - index of the 15N spin-lock
                  power level in the powers
                  list; the loop item

    parameters  - MAS simulation parameters,
                  copied before one field is
                  set

    powers      - the spin-lock power levels,
                  Hz, scanned on both chan-
                  nels

    n           - index of the 1H spin-lock
                  power level in the powers
                  list; the variable of the
                  enclosing serial loop

    spin_system - Spinach spin system object

    sequence    - pulse sequence handle, the
                  second argument of
                  singlerot()

Outputs:

    cp_nk       - the 15N signal at this pair
                  of power levels, a.u.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import singlerot


def cp_match_intensity_2d(k, parameters, powers, n, spin_system, sequence):
    """
    One cell of the two-dimensional matching map.

    Parameters
    ----------
    k : int
        Index in ``powers`` of the 15N spin-lock power level.
        This is the loop item.

    parameters : dict
        MAS simulation parameters. Copied before
        ``irr_powers`` is set, so the caller's dictionary
        is untouched.

    powers : ndarray
        The spin-lock power levels, in Hz, scanned on both
        channels.

    n : int
        Index in ``powers`` of the 1H spin-lock power level.
        This is the variable of the enclosing serial loop,
        and it is broadcast rather than iterated.

    spin_system : dict
        Spinach spin system object.

    sequence : callable
        Pulse sequence handle passed on to ``singlerot()``.

    Returns
    -------
    cp_nk : float
        The 15N signal at this pair of power levels, in
        arbitrary units.
    """

    # MAS parameters
    # KEEP: 94d802f17d83ccf9289ca0
    localpar = dict(parameters)
    # KEEP: 215ed595709a8aeae397e9
    localpar['irr_powers'] = np.vstack([powers[n] * np.ones(10), powers[k] * np.ones(10)])

    # Simulation
    fid = singlerot(spin_system, sequence, localpar, 'nmr')
    # KEEP: 8353945569f924d933c14f
    return np.real(fid[-1])
