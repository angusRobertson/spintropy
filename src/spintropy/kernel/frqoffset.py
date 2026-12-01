"""
Adds omega*Lz Larmor frequency offsets to the Hamiltonian;
this is useful in liquid state NMR experiments.

Syntax:

    H = frqoffset(spin_system, H, parameters)

Parameters:

    H - Hamiltonian operator or commutation superoperator

    parameters['spins'] - a list giving the spins that the
                          offsets should be applied to,
                          e.g. ['1H', '13C']

    parameters['offset'] - a list or array of offsets (in Hz)
                           on each of the spins listed in the
                           parameters['spins'] list

Outputs:

    H - Hamiltonian operator or commutation superoperator

Note: offset transformation of this kind is an approximation,
      use rotframe() or intrep() if a rigorous treatment of
      second order effects is required.

Translated from frqoffset.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=frqoffset.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, report, num2str


def frqoffset(spin_system: dict, H: np.ndarray | sps.spmatrix, parameters: dict) -> np.ndarray | sps.spmatrix:
    """Adds Larmor frequency offsets to the Hamiltonian."""

    # Check consistency
    _grumble(spin_system, parameters)

    # See if there are multiple channels on the same spin
    spins = parameters['spins']
    offset = np.atleast_1d(np.asarray(parameters['offset'], dtype=float))

    # Get unique spins and their indices
    unique_spins = []
    forward_index = []
    backward_index = []
    for i, s in enumerate(spins):
        if s not in unique_spins:
            unique_spins.append(s)
            forward_index.append(i)
        backward_index.append(unique_spins.index(s))

    forward_index = np.array(forward_index, dtype=int)
    backward_index = np.array(backward_index, dtype=int)

    # Decide how to proceed
    if len(unique_spins) == len(spins):
        # Simply apply the offsets
        for n in range(len(offset)):
            if offset[n] != 0:
                report(
                    spin_system,
                    'applying ' + num2str(offset[n]) + ' Hz Larmor frequency offset to ' + spins[n] + '...',
                )
                H = H + 2 * np.pi * offset[n] * operator(spin_system, 'Lz', spins[n])

    else:
        # Get unique offsets
        unique_offsets = offset[forward_index]

        # Check offsets on duplicate channels
        if not np.all(unique_offsets[backward_index] == offset):
            raise ValueError('offsets on channels referring to the same spin must be the same.')

        # Apply the offsets
        for n in range(len(unique_offsets)):
            if unique_offsets[n] != 0:
                report(
                    spin_system,
                    'applying '
                    + num2str(unique_offsets[n])
                    + ' Hz Larmor frequency offset to '
                    + unique_spins[n]
                    + '...',
                )
                H = H + 2 * np.pi * unique_offsets[n] * operator(spin_system, 'Lz', unique_spins[n])

    # A dense array plus a sparse matrix is an np.matrix, and the result is a plain array
    if isinstance(H, np.matrix):
        H = np.asarray(H)

    return H


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Input validation for frqoffset."""

    # Check parameters.spins
    if 'spins' not in parameters:
        raise ValueError("parameters['spins'] variable must be present.")
    if not isinstance(parameters['spins'], list):
        raise ValueError("parameters['spins'] variable must be a list.")
    if len(parameters['spins']) == 0:
        raise ValueError("parameters['spins'] variable cannot be empty.")
    if not all(isinstance(s, str) for s in parameters['spins']):
        raise ValueError("all elements of parameters['spins'] list must be strings.")
    for s in parameters['spins']:
        if s not in spin_system['comp']['isotopes']:
            raise ValueError("parameters['spins'] refers to a spin that is not present in the system.")

    # Check parameters.offset
    if 'offset' not in parameters:
        raise ValueError("parameters['offset'] variable must be present.")
    offset = parameters['offset']
    if isinstance(offset, (list, tuple)):
        if len(offset) == 0:
            raise ValueError("parameters['offset'] variable cannot be empty.")
    elif hasattr(offset, 'size'):
        if offset.size == 0:
            raise ValueError("parameters['offset'] variable cannot be empty.")
    if (
        not all(isinstance(o, (int, float, np.integer, np.floating)) for o in np.asarray(offset).ravel())
        or not np.isrealobj(np.asarray(offset))
        or np.asarray(offset).ndim > 1
    ):
        raise ValueError("parameters['offset'] variable must be a vector of real numbers.")
    if len(np.asarray(offset).ravel()) != len(parameters['spins']):
        raise ValueError("parameters['offset'] must have the same number of elements as parameters['spins']")
