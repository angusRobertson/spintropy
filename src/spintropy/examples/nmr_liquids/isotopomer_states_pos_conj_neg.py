"""
One isotopomer of a States-quadrature two-dimensional liquid-state
experiment built from an echo/antiecho pair: the parfor loop body shared by
the HSQC-family isotopomer averaging loops in this directory.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

liquid() returns a dict with two keys here, not a single array: the 'pos' and
'neg' terms of the echo/antiecho pair. Each is apodised and F2-transformed on
its own, the States signal is formed as pos plus the complex conjugate of
neg, and only then is the F1 transform taken. That is a different operation
count from the magnitude-mode body in isotopomer_fid.py, which has one array
and one fft2, and the conjugation has nowhere to live in the fft2 form.

The pulse sequence and the apodisation window arrive as broadcast arguments.
The seven callers do not agree on the window: six pass sqcos and one passes
cos.

Syntax:

    spectrum_n = isotopomer_states_pos_conj_neg(isotopomer, bas,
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
                  applied to the pos and the
                  neg term alike

Outputs:

    spectrum_n  - this isotopomer's contribu-
                  tion to the spectrum

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import apodisation, basis, liquid


def isotopomer_states_pos_conj_neg(isotopomer, bas, parameters, spin_system, sequence, window):
    """
    One isotopomer's contribution to a States-quadrature 2D spectrum.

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
        Apodisation window specification, applied to the ``pos``
        and the ``neg`` term alike.

    Returns
    -------
    spectrum_n : ndarray
        This isotopomer's contribution to the spectrum.
    """

    # Take the dictionaries that basis() writes into as this iteration's own
    # KEEP: 4a4659a38c92fee8926495
    isotopomer_copy = {**isotopomer, 'comp': dict(isotopomer['comp']), 'inter': dict(isotopomer['inter'])}

    # Build the basis
    subsystem = basis(isotopomer_copy, bas)

    # Simulation
    fid = liquid(subsystem, sequence, parameters, 'nmr')

    # Apodisation
    # KEEP: c7aef02a02234188a9fb44
    fid_pos = apodisation(spin_system, fid['pos'], window)
    fid_neg = apodisation(spin_system, fid['neg'], window)

    # F2 Fourier transform
    # KEEP: a4017db21921c754b78b64
    f1_pos = fftshift(fft(fid_pos, parameters['zerofill'][1], axis=0), axes=0)
    f1_neg = fftshift(fft(fid_neg, parameters['zerofill'][1], axis=0), axes=0)

    # Form States signal
    # KEEP: 4b9144de46536b856c1598
    fid_states = f1_pos + np.conj(f1_neg)

    # F1 Fourier transform
    return fftshift(fft(fid_states, parameters['zerofill'][0], axis=1), axes=1)
