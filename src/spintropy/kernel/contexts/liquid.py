"""
Liquid-phase interface to pulse sequences. Generates a Liouvillian
superoperator and passes it on to the pulse sequence function, which
should be supplied as a handle.

This interface handles RDC mode -- if the 'rdc' need is specified,
it would use the order matrix supplied by the user to compute the
residual anisotropies of all interactions. Syntax:

    answer = liquid(spin_system, pulse_sequence, parameters, assumptions)

Parameters:

    pulse_sequence        - pulse sequence function handle. See the
                            experiments directory for the list of
                            pulse sequences that ship with Spinach.

    parameters['spins']   - a list giving the
                            spins that the pulse sequence works on, in
                            the order of channels, e.g. ['1H', '13C']

    parameters['offset']  - a list giving
                            transmitter offsets on each of the spins
                            listed in parameters['spins'] list.

    parameters['needs']   - a list of strings specifying additional
                            information required by the sequence:

                            'zeeman_op' - Zeeman part of the Hamiltonian
                            in the laboratory frame, to be placed into
                            parameters['hzeeman'] and sent to pulse sequence

                            'rdc' - triggers the processing of residual
                            anisotropic couplings due to partial order

                            'rho_eq' - thermal equilibrium state at the
                            specified temperature with respect to the
                            isotropic part of the Hamiltonian; this is
                            placed into parameters['rho0']

    parameters['rframes'] - rotating frame specification, e.g.
                            [['13C', 2], ['14N', 3]] requests second
                            order rotating frame transformation
                            with respect to carbon-13 and third
                            order rotating frame transformation
                            with respect to nitrogen-14. When
                            this option is used, the assumptions
                            on the respective spins should be
                            laboratory frame.

    parameters['*']       - additional keys may be required by
                            the pulse sequence - check its docs

    assumptions           - context-specific assumptions ('nmr', 'epr',
                            'labframe', etc.) - see the pulse sequence
                            header for information on this setting.

Outputs:

    answer - whatever it is that the pulse sequence returns.

Note: arbitrary order rotating frame transformation is supported, inc-
      luding infinite order. See the header of rotframe for further
      information.

Translated from liquid.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=liquid.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spintropy import (
    report,
    banner,
    assume,
    hamiltonian,
    frqoffset,
    orientation,
    carrier,
    rotframe,
    relaxation,
    kinetics,
    equilibrium,
    residual,
)


def liquid(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> object:
    """Liquid-phase interface to pulse sequences.

    Generates a Liouvillian superoperator and passes it on to the
    pulse sequence function.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.
    pulse_sequence : callable
        Function handle to a pulse sequence.
    parameters : dict
        Simulation parameters (see module docstring).
    assumptions : str
        Assumption string to pass to assume().

    Returns
    -------
    answer
        Whatever the pulse sequence returns.
    """

    # Show the banner
    banner(spin_system, 'sequence_banner')

    # Shallow copy, so that the work below does not write into the caller's dict
    parameters = dict(parameters)

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, pulse_sequence, parameters, assumptions)

    # Set assumptions
    spin_system = assume(spin_system, assumptions)

    # Get the Liouvillian
    if 'rdc' in parameters.get('needs', []):
        # With RDCs, first get the relaxation and kinetics
        R = relaxation(spin_system)
        K = kinetics(spin_system)

        # Then do the liquid crystal averaging
        spin_system = residual(spin_system)

        # Then get the coherent parts of the Liouvillian
        I, Q = hamiltonian(spin_system, compute_aniso=True)
        H = I + orientation(Q, [0, 0, 0])

    else:
        # Get the isotropic Liouvillian
        H, _ = hamiltonian(spin_system)
        R = relaxation(spin_system)
        K = kinetics(spin_system)

    # Get the lab frame Zeeman operator if needed
    if 'zeeman_op' in parameters.get('needs', []):
        report(spin_system, 'building the lab frame Zeeman Hamiltonian...')
        parameters['hzeeman'], _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))

    # Get the thermal equilibrium if needed
    if 'rho_eq' in parameters.get('needs', []):
        report(spin_system, 'building the thermal equilibrium state...')
        parameters['rho0'] = equilibrium(spin_system)

    # Process channel offsets
    H = frqoffset(spin_system, H, parameters)

    # Get carrier operators
    C = [None] * len(parameters['rframes'])
    for n in range(len(parameters['rframes'])):
        C[n] = carrier(spin_system, parameters['rframes'][n][0])

    # Apply rotating frames
    for k in range(len(parameters['rframes'])):
        H = rotframe(spin_system, C[k], H, parameters['rframes'][k][0], parameters['rframes'][k][1])

    # Get problem dimensions
    parameters['spc_dim'] = 1
    parameters['spn_dim'] = H.shape[0]

    # Report to the user
    report(spin_system, 'running the pulse sequence...')

    # Call the pulse sequence
    answer = pulse_sequence(spin_system, parameters, H, R, K)

    # Squeeze column vectors into 1D arrays
    # DIV: d62437cdf1fac3137b0a81
    if isinstance(answer, np.ndarray) and answer.ndim == 2 and answer.shape[1] == 1:
        answer = answer.ravel()

    return answer


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for liquid context."""

    if 'decouple' not in parameters:
        report(spin_system, 'parameters.decouple field not set, assuming no decoupling.')
        parameters['decouple'] = []

    if 'rframes' not in parameters:
        report(spin_system, 'parameters.rframes field not set, assuming no additional rotating frame transformations.')
        parameters['rframes'] = []

    if 'offset' not in parameters:
        report(spin_system, 'parameters.offset field not set, assuming zero offsets.')
        parameters['offset'] = np.zeros(len(parameters['spins']))

    if 'needs' not in parameters:
        report(spin_system, 'parameters.needs field not set, assuming empty.')
        parameters['needs'] = []

    return parameters


def _grumble(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> None:
    """Consistency checking for liquid context."""

    # Pulse sequence
    if not callable(pulse_sequence):
        raise ValueError('pulse_sequence argument must be a callable.')

    # Assumptions
    if not isinstance(assumptions, str):
        raise ValueError('assumptions argument must be a character string.')

    # Active spins
    if 'spins' not in parameters:
        raise ValueError("working spins must be specified in parameters['spins'] field.")
    if not parameters['spins']:
        raise ValueError("parameters['spins'] variable cannot be empty.")
    if not isinstance(parameters['spins'], list):
        raise ValueError("parameters['spins'] variable must be a list.")
    if not all(isinstance(s, str) for s in parameters['spins']):
        raise ValueError("all elements of parameters['spins'] list must be strings.")
    if any(s not in spin_system['comp']['isotopes'] for s in parameters['spins']):
        raise ValueError("parameters['spins'] refers to a spin that is not present in the system.")

    # Offsets
    offset = np.asarray(parameters.get('offset', []))
    if offset.size == 0:
        raise ValueError("parameters['offset'] variable cannot be empty.")
    if not np.issubdtype(offset.dtype, np.number):
        raise ValueError("parameters['offset'] variable must be an array of real numbers.")
    if 'spins' not in parameters:
        raise ValueError("parameters['spins'] variable must be specified alongside parameters['offset'] variable.")
    if offset.size != len(parameters['spins']):
        raise ValueError("parameters['offset'] variable must have the same number of elements as parameters['spins'].")

    # Rotating frame transformations
    if 'rframes' not in parameters:
        raise ValueError("parameters['rframes'] variable must be specified.")
    if not isinstance(parameters['rframes'], list):
        raise ValueError("parameters['rframes'] must be a list.")
    for n, rf in enumerate(parameters['rframes']):
        if not isinstance(rf, list):
            raise ValueError("elements of parameters['rframes'] must be lists.")
        if len(rf) != 2:
            raise ValueError("elements of parameters['rframes'] must have exactly two sub-elements each.")
        if not isinstance(rf[0], str):
            raise ValueError("the first part of each element of parameters['rframes'] must be a character string.")
        if rf[0] not in spin_system['comp']['isotopes']:
            raise ValueError("parameters['rframes'] refers to a spin that is not present in the system.")
        if not isinstance(rf[1], (int, float, np.integer, np.floating)):
            raise ValueError("the second part of each element of parameters['rframes'] must be a number.")

    # Needs
    if not isinstance(parameters['needs'], list) or not all(isinstance(n, str) for n in parameters['needs']):
        raise ValueError("parameters['needs'] must be a list of character strings.")
    if any(n not in ('rdc', 'zeeman_op', 'rho_eq') for n in parameters['needs']):
        raise ValueError("parameters['needs'] may only contain 'rdc', 'zeeman_op', and 'rho_eq' in this context.")
