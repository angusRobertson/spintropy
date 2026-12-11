"""
One isotopomer of a States-quadrature two-dimensional liquid-state experiment
whose two channels combine with a PLUS sign: the parfor loop body of the
isotopomer averaging loop in inad_three_spin_2d.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The sign in `np.real(spec_cos) + 1j * np.real(spec_sin)` is this body's identity. Its
sibling isotopomer_states_cos_minus_sin subtracts, and the two differ by a
mirror of the F1 dimension; they are deliberately separate modules and must
never be merged, nor unified behind a sign argument.

Syntax:

    spectrum_n = isotopomer_states_cos_plus_sin(isotopomer, bas,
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
                  applied to both channels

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


def isotopomer_states_cos_plus_sin(isotopomer, bas, parameters, spin_system, sequence, window):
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
        Apodisation window specification, applied to the
        cosine and the sine channel alike.

    Returns
    -------
    spectrum_n : ndarray
        This isotopomer's contribution to the spectrum.
    """

    # Take the dictionaries that basis() writes into as this iteration's own
    # KEEP: 272f240a3023461a7a5e76
    isotopomer_copy = {**isotopomer, 'comp': dict(isotopomer['comp']), 'inter': dict(isotopomer['inter'])}

    # Build the basis
    subsystem = basis(isotopomer_copy, bas)

    # Simulation
    fid = liquid(subsystem, sequence, parameters, 'nmr')

    # Apodisation
    fid['cos'] = apodisation(spin_system, fid['cos'], window)
    fid['sin'] = apodisation(spin_system, fid['sin'], window)

    # F2 Fourier transform
    spec_cos = fftshift(fft(fid['cos'], parameters['zerofill'][1], axis=0), axes=0)
    spec_sin = fftshift(fft(fid['sin'], parameters['zerofill'][1], axis=0), axes=0)

    # Form States signal
    # KEEP: 80521c64c1524b0f49176d
    spec_states = np.real(spec_cos) + 1j * np.real(spec_sin)

    # F1 Fourier transform
    # KEEP: 5dc0f4b4887fc937667de2
    return fftshift(fft(spec_states, parameters['zerofill'][0], axis=1), axes=1)
