"""
One isotopomer of a States-quadrature two-dimensional liquid-state experiment
whose two detection channels combine as cos - i*sin: the parfor loop body
shared by the HOESY isotopomer averaging loops in this directory.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The pulse sequence arrives as a broadcast argument rather than being named
in the body.

Syntax:

    spectrum_n = isotopomer_states_cos_minus_sin(isotopomer, bas,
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
                  applied to both the cos and
                  the sin channel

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


def isotopomer_states_cos_minus_sin(isotopomer, bas, parameters, spin_system, sequence, window):
    """
    One isotopomer's contribution to a cos - i*sin States 2D spectrum.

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
        Apodisation window specification, applied to both the
        cos and the sin channel.

    Returns
    -------
    spectrum_n : ndarray
        This isotopomer's contribution to the spectrum.
    """

    # Take the dictionaries that basis() writes into as this iteration's own
    # KEEP: 26e56b8e3ab4ca16f29327
    isotopomer_copy = {**isotopomer, 'comp': dict(isotopomer['comp']), 'inter': dict(isotopomer['inter'])}

    # Build the basis
    subsystem = basis(isotopomer_copy, bas)

    # Simulation
    fid = liquid(subsystem, sequence, parameters, 'nmr')

    # Apodisation
    # KEEP: 6ec9bb7b4c4f70175f32b7
    fid_cos = apodisation(spin_system, fid['cos'], window)
    fid_sin = apodisation(spin_system, fid['sin'], window)

    # F2 Fourier transform
    # KEEP: 970a8f735272817874055c
    f1_cos = np.real(fftshift(fft(fid_cos, parameters['zerofill'][1], axis=0), axes=0))
    f1_sin = np.real(fftshift(fft(fid_sin, parameters['zerofill'][1], axis=0), axes=0))

    # Form States signal
    # KEEP: 7789016ce82d24899a4abd
    f1_states = f1_cos - 1j * f1_sin

    # F1 Fourier transform
    # KEEP: 33de48a07d3a6925d52fbb
    return fftshift(fft(f1_states, parameters['zerofill'][0], axis=1), axes=1)
