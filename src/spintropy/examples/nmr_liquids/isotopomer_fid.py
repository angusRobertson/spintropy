"""
One isotopomer of a magnitude-mode two-dimensional liquid-state experiment:
the parfor loop body shared by the isotopomer averaging loops in this
directory.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The pulse sequence arrives as a broadcast argument rather than being named
in the body, so one body serves every magnitude-mode experiment in the
family.

Syntax:

    spectrum_n = isotopomer_fid(isotopomer, bas, parameters,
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

from numpy.fft import fft2, fftshift

from spintropy import apodisation, basis, liquid


def isotopomer_fid(isotopomer, bas, parameters, spin_system, sequence, window):
    """
    One isotopomer's contribution to a magnitude-mode 2D spectrum.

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
        Apodisation window specification.

    Returns
    -------
    spectrum_n : ndarray
        This isotopomer's contribution to the spectrum.
    """

    # Take the dictionaries that basis() writes into as this iteration's own
    # KEEP: 87d04ac7b87049bec18ccb
    isotopomer_copy = {**isotopomer, 'comp': dict(isotopomer['comp']), 'inter': dict(isotopomer['inter'])}

    # Build the basis
    subsystem = basis(isotopomer_copy, bas)

    # Simulation
    fid = liquid(subsystem, sequence, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, window)

    # Fourier transform
    return fftshift(fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))
