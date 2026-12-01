"""
One isotopomer of a one-dimensional INADEQUATE experiment, gated on the
J-coupling between the two 13C spins: the parfor loop body shared by the
isotopomer averaging loops in inad_cyprinol and inad_sucrose.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

This is the gated sibling of isotopomer_fid_1d, and it is a separate body
rather than a mode of that one: it reads the isotopomer and get_coupling to
decide whether the item contributes at all, where isotopomer_fid_1d has no
such test and every item contributes. The four statements inside the gate
are identical to that body's, so they are delegated to it rather than
copied.

The pulse sequence arrives as a broadcast argument rather than being named
in the body, as in isotopomer_fid_1d.

Syntax:

    spectrum_n = isotopomer_fid_1d_jgate(n, subsystems, bas, parameters,
                                         spin_system, sequence, window)

Parameters:

    n           - index of the isotopomer in
                  the subsystems list

    subsystems  - isotopomer list returned
                  by dilute()

    bas         - basis specification

    parameters  - pulse sequence parameters

    spin_system - the PARENT spin system.
                  apodisation is called with
                  it rather than with the
                  subsystem

    sequence    - pulse sequence handle, the
                  second argument of liquid()

    window      - apodisation window spec

Outputs:

    spectrum_n  - this isotopomer's contribu-
                  tion to the spectrum, or an
                  array of zeros when the
                  J-coupling gate rejects it

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import get_coupling
from spintropy.examples.nmr_liquids.isotopomer_fid_1d import isotopomer_fid_1d


def isotopomer_fid_1d_jgate(n, subsystems, bas, parameters, spin_system, sequence, window):
    """
    One isotopomer's contribution to a 1D spectrum, gated on its J-coupling.

    Parameters
    ----------
    n : int
        Index of the isotopomer in ``subsystems``.

    subsystems : list
        Isotopomer list returned by ``dilute()``.

    bas : dict
        Basis specification.

    parameters : dict
        Pulse sequence parameters. ``parameters['zerofill']`` is a
        scalar here, not a two-element list.

    spin_system : dict
        The parent spin system, which is what ``apodisation``
        is called with.

    sequence : callable
        Pulse sequence handle passed on to ``liquid()``.

    window : list
        Apodisation window specification.

    Returns
    -------
    spectrum_n : ndarray
        This isotopomer's contribution to the spectrum, or an array of
        zeros of the accumulator's shape when the gate rejects it.
    """

    # Check the J-coupling between the two carbons
    # KEEP: 67c1d32369aa92ee0cb38c
    c_idx = [i for i, iso in enumerate(subsystems[n]['comp']['isotopes']) if iso == '13C']
    J = np.trace(get_coupling(subsystems[n], c_idx[0], c_idx[1])) / 3

    # For couplings stronger than 1 Hz
    # KEEP: d305e855dd65bd5867d4a6
    if abs(J) > 2 * np.pi * 1.0:
        return isotopomer_fid_1d(n, subsystems, bas, parameters, spin_system, sequence, window)

    # A rejected isotopomer adds nothing to the accumulator
    # KEEP: 7aec37d5db3ae8028761ac
    return np.zeros(parameters['zerofill'], dtype=complex)
