"""
One isotopomer of a one-dimensional polarisation-transfer experiment: the
parfor loop body shared by the isotopomer averaging loops in
dept_strychnine, deptq_strychnine and inept_strychnine.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The pulse sequence arrives as a broadcast argument rather than being named
in the body; the three experiments differ in that handle alone, so one body
serves all three.

This is the one-dimensional sibling of isotopomer_fid. It is a separate body
and not a mode of that one: parameters['zerofill'] here is a scalar and the
transform is a single fft, where isotopomer_fid takes a two-element zerofill
and does an fft2.

Syntax:

    spectrum_n = isotopomer_fid_1d(isotopomer, bas, parameters,
                                   spin_system, sequence, window)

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

    window      - apodisation window spec

Outputs:

    spectrum_n  - this isotopomer's contribu-
                  tion to the spectrum

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, liquid


def isotopomer_fid_1d(isotopomer, bas, parameters, spin_system, sequence, window):
    """
    One isotopomer's contribution to a one-dimensional spectrum.

    Parameters
    ----------
    isotopomer : dict
        One isotopomer's spin system, an element of the list that
        ``dilute()`` returns. It is left as it was.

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
        This isotopomer's contribution to the spectrum.
    """

    # Take the dictionaries that basis() writes into as this iteration's own
    # KEEP: 274de302d29d59a89ab783
    isotopomer_copy = {**isotopomer, 'comp': dict(isotopomer['comp']), 'inter': dict(isotopomer['inter'])}

    # Build the basis
    subsystem = basis(isotopomer_copy, bas)

    # Simulation
    fid = liquid(subsystem, sequence, parameters, 'nmr')

    # Apodisation
    # KEEP: 33b865d6529f9117b048d2
    fid = apodisation(spin_system, fid, window)

    # Fourier transform
    # KEEP: 4022cc298764afe21c996b
    return fftshift(fft(fid, parameters['zerofill']))
