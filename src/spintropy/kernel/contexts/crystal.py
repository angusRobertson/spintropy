"""
Single-crystal interface to pulse sequences. Generates a Liouvillian
superoperator and passes it on to the pulse sequence function, which
should be supplied as a handle. Syntax:

    answer = crystal(spin_system, pulse_sequence, parameters, assumptions)

Parameters:

    pulse_sequence - a callable (function handle) to one of the
                     pulse sequences located in the experiments
                     folder

    assumptions    - a string that would be passed to assume()
                     when the Hamiltonian is built

    parameters['spins']    - a list giving the spins that
                             the pulse sequence involves, e.g.
                             ['1H', '13C']

    parameters['offset']   - a list giving transmitter off-
                             sets in Hz on each of the spins listed
                             in the parameters['spins'] list

    parameters['orientation'] - a 3-element array of the Euler angles
                                (in radians) giving the orientation of
                                the system relative to the input orien-
                                tation.

    parameters['rframes']  - rotating frame specification, e.g.
                             [['13C', 2], ['14N', 3]] requests second
                             order rotating frame transformation
                             with respect to carbon-13 and third
                             order rotating frame transformation
                             with respect to nitrogen-14. When
                             this option is used, the assumptions
                             on the respective spins should be
                             laboratory frame.

    parameters['needs']    - a list of strings specifying additional
                             information required by the sequence:

                             'zeeman_op' - Zeeman part of the Hamiltonian
                             in the laboratory frame, to be placed into
                             parameters['hzeeman'] and sent to pulse sequence

                             'aniso_eq' - thermal equilibrium is recomputed
                             using the full anisotropic Hamiltonian at the
                             current orientation, and sent to the pulse
                             sequence in parameters['rho0']

    parameters['*']        - additional keys may be required by your
                             pulse sequence - check its documentation page

The parameters dict is passed to the pulse sequence with the following
additional keys set:

    parameters['spc_dim']  - matrix dimension for the spatial
                             dynamics subspace (1 in this case)

    parameters['spn_dim']  - matrix dimension for the spin
                             dynamics subspace

Outputs:

    this function returns whatever it is that the pulse sequence returns

Note: arbitrary order rotating frame transformation is supported, inc-
      luding infinite order. See the header of rotframe for further
      information.

Translated from crystal.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=crystal.m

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
)


def crystal(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> object:
    """Single-crystal interface to pulse sequences.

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

    # Report to the user
    report(spin_system, 'building the Liouvillian...')

    # Set the assumptions
    spin_system = assume(spin_system, assumptions)

    # Get the rotational expansion
    I, Q = hamiltonian(spin_system, compute_aniso=True)

    # Get the lab frame Zeeman operator if needed
    if 'zeeman_op' in parameters.get('needs', []):
        report(spin_system, 'building the lab frame Zeeman operator...')
        ZI, ZQ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'), compute_aniso=True)

    # Compute the thermal equilibrium at the current orientation
    if 'aniso_eq' in parameters.get('needs', []):
        HL, QL = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)
        parameters['rho0'] = equilibrium(spin_system, HL, QL, parameters['orientation'])

    # Apply the offsets
    I = frqoffset(spin_system, I, parameters)

    # Build the Hamiltonian and tidy up
    H = I + orientation(Q, parameters['orientation'])
    H = (H + H.conj().T) / 2

    # Get the lab frame Zeeman operator at the current orientation
    if 'zeeman_op' in parameters.get('needs', []):
        Z = ZI + orientation(ZQ, parameters['orientation'])
        parameters['hzeeman'] = (Z + Z.conj().T) / 2

    # Apply rotating frames
    for k in range(len(parameters['rframes'])):
        # Get the carrier operator
        C = carrier(spin_system, parameters['rframes'][k][0])

        # Compute the rotating frame transformation
        H = rotframe(spin_system, C, H, parameters['rframes'][k][0], parameters['rframes'][k][1])

    # Build relaxation at the orientation specified
    R = relaxation(spin_system, parameters['orientation'])

    # Build kinetics
    K = kinetics(spin_system)

    # Get problem dimensions
    parameters['spc_dim'] = 1
    parameters['spn_dim'] = H.shape[0]

    # Report to the user
    report(spin_system, 'running the pulse sequence...')

    # Call the pulse sequence
    answer = pulse_sequence(spin_system, parameters, H, R, K)

    return answer


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for crystal context."""

    if 'decouple' not in parameters:
        report(spin_system, 'parameters.decouple field not set, assuming no decoupling.')
        parameters['decouple'] = []

    if 'rframes' not in parameters:
        report(spin_system, 'parameters.rframes field not set, assuming no additional rotating frames.')
        parameters['rframes'] = []

    if 'offset' not in parameters:
        report(spin_system, 'parameters.offset field not set, assuming zero offsets.')
        parameters['offset'] = np.zeros(len(parameters['spins']))

    if 'verbose' not in parameters:
        report(spin_system, 'parameters.verbose field not set, silencing array operations.')
        parameters['verbose'] = 0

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
    """Consistency checking for crystal context."""

    # Orientation
    if 'orientation' not in parameters:
        raise ValueError("system orientation must be specified in parameters['orientation'] variable.")
    orient = np.asarray(parameters['orientation'])
    if orient.shape != (3,):
        raise ValueError("parameters['orientation'] variable must be a vector with three numbers.")
    if not np.issubdtype(orient.dtype, np.number) or not np.all(np.isreal(orient)) or not np.all(np.isfinite(orient)):
        raise ValueError("elements of parameters['orientation'] vector must be real finite numbers.")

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

    # Additional needs
    if not isinstance(parameters['needs'], list) or any(not isinstance(n, str) for n in parameters['needs']):
        raise ValueError("parameters['needs'] must be a list of character strings.")
    if any(n not in ('zeeman_op', 'aniso_eq') for n in parameters['needs']):
        raise ValueError("parameters['needs'] may only contain 'zeeman_op' and 'aniso_eq' in this context.")
