"""
One point of the BEAM DNP parameter scan: the parfor loop body of the
loop over electron nutation frequencies in beam_parameter_scan.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The loop item is n, the index of the electron nutation frequency. The
offset is already set in parameters by the enclosing serial loop over
offsets, so it travels in the broadcast. The pulse sequence arrives as a
broadcast argument and is passed on to powder() unchanged.

Syntax:

    dnp_point = beam_scan_point(n, parameters, nutfrqs,
                                spin_system, sequence)

Parameters:

    n           - index of the electron nuta-
                  tion frequency in the nut-
                  frqs list; the loop item

    parameters  - BEAM DNP experiment parame-
                  ters, with the offset set,
                  copied before one field is
                  set

    nutfrqs     - the electron pulse nutation
                  frequencies, Hz

    spin_system - Spinach spin system object

    sequence    - pulse sequence handle, the
                  second argument of powder()

Outputs:

    dnp_point   - the real part of the last
                  point of the contact curve,
                  the 1H <I_z> expectation
                  value at this nutation fre-
                  quency and offset

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import powder


def beam_scan_point(n, parameters, nutfrqs, spin_system, sequence):
    """
    One point of the BEAM DNP parameter scan.

    Parameters
    ----------
    n : int
        Index in ``nutfrqs`` of the electron nutation
        frequency. This is the loop item.

    parameters : dict
        BEAM DNP experiment parameters, with the offset
        already set. Copied before ``irr_powers`` is set,
        so the caller's dictionary is untouched.

    nutfrqs : ndarray
        The electron pulse nutation frequencies, in Hz.

    spin_system : dict
        Spinach spin system object.

    sequence : callable
        Pulse sequence handle passed on to ``powder()``.

    Returns
    -------
    dnp_point : float
        The real part of the last point of the contact
        curve.
    """

    # Localise parameter array
    localpar = parameters.copy()

    # Set electron nutation frequency
    localpar['irr_powers'] = nutfrqs[n]

    # Compute the contact curve
    contact_curve = powder(spin_system, sequence, localpar, 'esr')

    # Take the last point
    return np.real(contact_curve[-1])
