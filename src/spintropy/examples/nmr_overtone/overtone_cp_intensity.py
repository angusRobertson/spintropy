"""
One (1H RF power, spinning rate) point of a 14N overtone cross-polarisation
Hartmann-Hahn matching profile: the parfor loop body shared by
cpmas_glycine_match_2 and cpmas_valine_match_2.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The two-dimensional (power, rate) scan arrives linearised, as one parfor
over len(rf_powers)*len(spin_rates), so the pair is recovered inside the
body. It is done with np.unravel_index, whose C order makes k the fast
index, and the call site's C-order reshape is the exact inverse of the one
used here.

The 14N overtone carrier offset and the sweep half-width arrive as broadcast
arguments rather than being named in the body, because they are the only two
things the two examples disagree about: cpmas_glycine_match_2 uses 8e3 and
4e3 where cpmas_valine_match_2 uses 46.30e3 and 15e3. Every other term is
the same, including the fixed 55e3 first element of rf_pwr, the /sin(theta)
scaling, the negated spinning rate, the 'qnmr' assumption string and the sum
of the real part of the spectrum.

Syntax:

    intensity_nk = overtone_cp_intensity(nk, rf_powers, spin_rates,
                                         parameters, theta, rf_frq_offset,
                                         sweep_halfwidth, spin_system,
                                         sequence)

Parameters:

    nk              - linear index into the
                      (rf_powers, spin_rates)
                      grid

    rf_powers       - 1H nutation frequency
                      array, Hz

    spin_rates      - sample spinning rate
                      array, Hz

    parameters      - simulation parameters,
                      copied before any field
                      is set

    theta           - magic angle, radians.
                      Only the rf_pwr scaling
                      uses it here

    rf_frq_offset   - 14N overtone carrier
                      offset, Hz

    sweep_halfwidth - half-width of the sweep
                      window about the carrier,
                      Hz

    spin_system     - spin system object

    sequence        - pulse sequence handle,
                      the second argument of
                      singlerot()

Outputs:

    intensity_nk    - integral of the real part
                      of this point's spectrum

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import singlerot


def overtone_cp_intensity(
    nk, rf_powers, spin_rates, parameters, theta, rf_frq_offset, sweep_halfwidth, spin_system, sequence
):
    """
    One point of a 14N overtone CP Hartmann-Hahn matching profile.

    Parameters
    ----------
    nk : int
        Linear index into the ``(rf_powers, spin_rates)`` grid.

    rf_powers : ndarray
        1H nutation frequency array in Hz.

    spin_rates : ndarray
        Sample spinning rate array in Hz.

    parameters : dict
        Simulation parameters. Copied before any field is set,
        so the broadcast is never mutated.

    theta : float
        Magic angle in radians. Only the ``rf_pwr`` scaling
        uses it here; the states and operators in
        ``parameters`` were already built with it.

    rf_frq_offset : float
        14N overtone carrier offset in Hz.

    sweep_halfwidth : float
        Half-width of the sweep window about the carrier, in Hz.

    spin_system : dict
        Spin system object.

    sequence : callable
        Pulse sequence handle passed on to ``singlerot()``.

    Returns
    -------
    intensity_nk : float
        Integral of the real part of this point's spectrum.
    """

    # Get the indices
    # KEEP: f2265afab00a3765db5a13
    n, k = np.unravel_index(nk, (len(rf_powers), len(spin_rates)))

    # Get a copy of parameters
    localpar = parameters.copy()

    # Power setting
    localpar['rf_pwr'] = 2 * np.pi * np.array([55e3, rf_powers[n]]) / np.sin(theta)

    # Spinning rate
    localpar['rate'] = -spin_rates[k]

    # RF frequency on nitrogen OT
    # DIV: aa864d438ba4f5ea05d82e
    localpar['rf_frq'] = rf_frq_offset - 2 * localpar['rate']

    # Sweep width
    # DIV: 0e8b9feeb61d5b0ff4aa2a
    localpar['sweep'] = [localpar['rf_frq'] - sweep_halfwidth, localpar['rf_frq'] + sweep_halfwidth]

    # Simulation
    spectrum = singlerot(spin_system, sequence, localpar, 'qnmr')

    # Intensity
    return np.sum(np.real(spectrum))
