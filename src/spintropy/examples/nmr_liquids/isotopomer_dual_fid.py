"""
One isotopomer of a dual-receiver two-dimensional liquid-state experiment:
the parfor loop body of the isotopomer averaging loop in pansy_dual_ch.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The PANSY sequence has two receivers, so liquid() returns a dict with two
keys: 'aa' is the homonuclear half and 'ab' the heteronuclear one. They
are apodised and transformed separately, into two accumulators of different
declared shapes, and are never combined -- which is why this body cannot be
the single-accumulator isotopomer_fid.

The pulse sequence arrives as a broadcast argument rather than being named
in the body.

Syntax:

    spec_a_n, spec_b_n = isotopomer_dual_fid(isotopomer, bas,
                                             parameters, spin_system,
                                             sequence, window)

Parameters:

    isotopomer  - one isotopomer's spin system,
                  an element of the list that
                  dilute() returns; it is left
                  as it was

    bas         - basis specification

    parameters  - pulse sequence parameters

    spin_system - the PARENT spin system.
                  apodisation is called with
                  it rather than with the
                  subsystem

    sequence    - pulse sequence handle, the
                  second argument of liquid()

    window      - apodisation window spec,
                  applied to both receivers

Outputs:

    spec_a_n    - this isotopomer's contribu-
                  tion to the homonuclear
                  spectrum

    spec_b_n    - this isotopomer's contribu-
                  tion to the heteronuclear
                  spectrum

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from numpy.fft import fft2, fftshift

from spintropy import apodisation, basis, liquid


def isotopomer_dual_fid(isotopomer, bas, parameters, spin_system, sequence, window):
    """
    One isotopomer's contribution to a dual-receiver 2D experiment.

    Parameters
    ----------
    isotopomer : dict
        One isotopomer's spin system, an element of the list that
        ``dilute()`` returns. It is left as it was.

    bas : dict
        Basis specification.

    parameters : dict
        Pulse sequence parameters.

    spin_system : dict
        The parent spin system, which is what ``apodisation``
        is called with.

    sequence : callable
        Pulse sequence handle passed on to ``liquid()``.

    window : list
        Apodisation window specification, applied to both
        receiver channels.

    Returns
    -------
    spec_a_n : ndarray
        This isotopomer's contribution to the homonuclear
        spectrum, of shape ``(zerofill[0], zerofill[0])``.

    spec_b_n : ndarray
        This isotopomer's contribution to the heteronuclear
        spectrum, of shape ``(zerofill[1], zerofill[0])``.
    """

    # Take the dictionaries that basis() writes into as this iteration's own
    # KEEP: c7374bea94833e8c50953b
    isotopomer_copy = {**isotopomer, 'comp': dict(isotopomer['comp']), 'inter': dict(isotopomer['inter'])}

    # Build the basis
    subsystem = basis(isotopomer_copy, bas)

    # Simulation
    fid = liquid(subsystem, sequence, parameters, 'nmr')

    # Apodisation
    # KEEP: 874be506f5eb5c320e8ea2
    fid_aa = apodisation(spin_system, fid['aa'], window)
    fid_ab = apodisation(spin_system, fid['ab'], window)

    # Fourier transforms
    # KEEP: 4f883ffc84ec3a0458baf3
    spec_a_n = fftshift(fft2(fid_aa, s=(parameters['zerofill'][0], parameters['zerofill'][0])))
    spec_b_n = fftshift(fft2(fid_ab, s=(parameters['zerofill'][1], parameters['zerofill'][0])))

    return spec_a_n, spec_b_n
