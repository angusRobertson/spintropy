"""
Spin-boson device interface to pulse sequences. Generates the evolution
generators for a device containing spins and bosonic modes at a fixed
orientation of the spin subsystem, and passes them to the pulse sequence
function, which should be supplied as a handle. Syntax:

    answer = device(spin_system, pulse_sequence, parameters, assumptions)

Parameters:

    pulse_sequence            - pulse sequence function handle. See the
                                experiments directory for the list of
                                pulse sequences that ship with Spinach.

    parameters['spins']       - a list giving the spin species that
                                the pulse sequence works on, in the order
                                of channels, e.g. ['E']; may be omitted
                                when no spin channels are needed

    parameters['offset']      - transmitter offsets in Hz on each of the
                                spin species listed in parameters['spins']

    parameters['mode_offset'] - detuning offsets in Hz, one for each
                                bosonic mode in the order of declaration;
                                the transmitter sign convention of para-
                                meters['offset'] applies: each offset enters
                                the Hamiltonian as minus the offset times
                                the number operator of its mode, so that a
                                positive offset lowers the mode frequency

    parameters['decouple']    - a list of spin species to be wiped
                                from the evolution generators and from the
                                initial state, e.g. ['1H']; the default is
                                an empty list, meaning no decoupling

    parameters['orientation'] - Euler angles (ZYZ active convention, ra-
                                dians) giving the orientation of the spin
                                subsystem; bosonic terms are not affected;
                                the default is [0, 0, 0]

    parameters['rframes']     - numerical rotating frame specification for
                                spin species, e.g. [['E', 2]], as described
                                in the header of rotframe.py

    parameters['needs']       - a list of strings specifying additional
                                information required by the sequence:

                                'rho_eq' - thermal equilibrium state at the
                                system temperature, with the Bose-Einstein
                                populations of the bosonic modes included;
                                this is placed into parameters['rho0']

    parameters['*']           - additional keys may be required by
                                the pulse sequence - check its docs

    assumptions               - 'labframe', 'cavity', or 'spin-phonon';
                                see the header of assume.py for details

Outputs:

    answer - whatever it is that the pulse sequence returns.

Note: the system must contain at least one bosonic mode; pure spin
      systems belong with liquid.py, crystal.py, and powder.py contexts.

Note: dissipative bosonic modes require a Liouville space formalism;
      coherent simulations may also use zeeman-hilb.

Translated from device.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=device.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spintropy import (
    banner,
    report,
    assume,
    hamiltonian,
    orientation,
    relaxation,
    kinetics,
    equilibrium,
    frqoffset,
    num2str,
    operator,
    carrier,
    rotframe,
    decouple,
)


def device(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> object:
    """Spin-boson device interface to pulse sequences.

    Generates the evolution generators for a device containing spins
    and bosonic modes at a fixed orientation of the spin subsystem,
    and passes them to the pulse sequence function.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure, after basis().
    pulse_sequence : callable
        Function handle to a pulse sequence.
    parameters : dict
        Simulation parameters (see module docstring).
    assumptions : str
        'labframe', 'cavity' or 'spin-phonon'.

    Returns
    -------
    answer
        Whatever the pulse sequence returns.
    """

    # Show the banner
    banner(spin_system, 'sequence_banner')

    # Shallow copy, so that the work below does not write into the caller's dict
    # DIV: d90476f247acc48ed3f452
    parameters = dict(parameters)

    # Set common defaults
    parameters = _defaults(spin_system, parameters)

    # Check consistency
    _grumble(spin_system, pulse_sequence, parameters, assumptions)

    # Set assumptions
    spin_system = assume(spin_system, assumptions)

    # Get the Hamiltonian at the spin subsystem orientation
    # GAP: 14db1d2b85574dc8d0c3d5
    I, Q = hamiltonian(spin_system, compute_aniso=True)
    H = I + orientation(Q, parameters['orientation'])
    # KEEP: 6cd4a0f81b3927ea55dcb7
    H = (H + H.conj().T) / 2

    # Get relaxation and kinetics superoperators
    R = relaxation(spin_system, parameters['orientation'])
    K = kinetics(spin_system)

    # Get the thermal equilibrium if needed
    if 'rho_eq' in parameters['needs']:
        report(spin_system, 'building the thermal equilibrium state...')
        HL, QL = hamiltonian(assume(spin_system, 'labframe'), 'left', compute_aniso=True)
        parameters['rho0'] = equilibrium(spin_system, HL, QL, parameters['orientation'])

    # Process spin channel offsets
    if len(parameters['spins']) > 0:
        H = frqoffset(spin_system, H, parameters)

    # Process mode detuning offsets
    # DIV: 5130e248757f6fbbc3e5d2
    mode_list = np.flatnonzero(np.array([t in ('C', 'V', 'T') for t in spin_system['comp']['types']])).tolist()
    mode_offset = np.atleast_1d(np.asarray(parameters['mode_offset'])).ravel(order='F')
    for n in range(len(mode_list)):
        if abs(mode_offset[n]) > 0:
            report(
                spin_system,
                'detuning offset for bosonic mode '
                + num2str(mode_list[n] + 1)
                + ': '
                + num2str(mode_offset[n])
                + ' Hz',
            )
            H = H - 2 * np.pi * mode_offset[n] * operator(spin_system, ['N'], [mode_list[n]])

    # Get carrier operators
    C = [None] * len(parameters['rframes'])
    for n in range(len(parameters['rframes'])):
        C[n] = carrier(spin_system, parameters['rframes'][n][0])

    # Apply rotating frames
    for k in range(len(parameters['rframes'])):
        H = rotframe(spin_system, C[k], H, parameters['rframes'][k][0], parameters['rframes'][k][1])

    # Wipe the states of the decoupled spins
    # DIV: 473b70ec352af7570c3339
    H, _ = decouple(spin_system, H, None, parameters['decouple'])
    R, _ = decouple(spin_system, R, None, parameters['decouple'])
    K, _ = decouple(spin_system, K, None, parameters['decouple'])
    if 'rho_eq' in parameters['needs']:
        _, parameters['rho0'] = decouple(spin_system, None, parameters['rho0'], parameters['decouple'])

    # Get problem dimensions
    parameters['spc_dim'] = 1
    parameters['spn_dim'] = H.shape[0]

    # Report to the user
    report(spin_system, 'running the pulse sequence...')

    # Call the pulse sequence
    # KEEP: 63e2d241fd630b319dec68
    answer = pulse_sequence(spin_system, parameters, H, R, K)

    return answer


def _defaults(spin_system: dict, parameters: dict) -> dict:
    """Set default parameters for the device context."""

    # KEEP: 0528bb55ebfb3024f6855b
    if 'spins' not in parameters:
        report(spin_system, 'parameters.spins field not set, assuming no spin channels.')
        parameters['spins'] = []

    if 'offset' not in parameters:
        report(spin_system, 'parameters.offset field not set, assuming zero offsets.')
        parameters['offset'] = np.zeros(len(parameters['spins']))

    if 'mode_offset' not in parameters:
        report(spin_system, 'parameters.mode_offset field not set, assuming zero mode offsets.')
        parameters['mode_offset'] = np.zeros(sum(t in ('C', 'V', 'T') for t in spin_system['comp']['types']))

    if 'orientation' not in parameters:
        report(spin_system, 'parameters.orientation field not set, using the input orientation.')
        parameters['orientation'] = [0, 0, 0]

    if 'rframes' not in parameters:
        report(spin_system, 'parameters.rframes field not set, assuming no additional rotating frame transformations.')
        parameters['rframes'] = []

    if 'needs' not in parameters:
        report(spin_system, 'parameters.needs field not set, assuming empty.')
        parameters['needs'] = []

    if 'decouple' not in parameters:
        report(spin_system, 'parameters.decouple field not set, assuming no decoupling.')
        parameters['decouple'] = []

    return parameters


def _grumble(
    spin_system: dict,
    pulse_sequence: Callable[..., Any],
    parameters: dict,
    assumptions: str,
) -> None:
    """Consistency enforcement for the device context."""

    # Pulse sequence
    if not callable(pulse_sequence):
        raise ValueError('pulse_sequence argument must be a callable.')

    # Assumption set
    if not isinstance(assumptions, str):
        raise ValueError('assumptions argument must be a character string.')
    if assumptions not in ('labframe', 'cavity', 'spin-phonon'):
        raise ValueError('assumptions must be labframe, cavity, or spin-phonon in this context.')

    # At least one bosonic mode must be present
    types = spin_system['comp']['types']
    if not any(t in types for t in ('C', 'V', 'T')):
        raise ValueError('no bosonic modes in the system, use liquid, crystal, or powder contexts.')

    # Dissipative modes need a Liouville space formalism
    # KEEP: c75ab4ac1c36ef4199a33f
    if (
        'modes' in spin_system['inter']
        and spin_system['bas']['formalism'] not in ('zeeman-liouv', 'sphten-liouv')
        and bool(
            np.any(
                np.concatenate([spin_system['inter']['modes']['damp'], spin_system['inter']['modes']['dephase']]) > 0
            )
        )
    ):
        raise ValueError('dissipative bosonic modes require a Liouville space formalism.')

    # Spin channels
    isotopes = spin_system['comp']['isotopes']
    if not isinstance(parameters['spins'], list):
        raise ValueError("parameters['spins'] must be a list of character strings.")
    for spins_entry in parameters['spins']:
        if not isinstance(spins_entry, str):
            raise ValueError("all elements of parameters['spins'] must be character strings.")
        if spins_entry not in isotopes:
            raise ValueError("parameters['spins'] refers to a particle that is not present in the system.")
        particles = [n for n in range(len(isotopes)) if isotopes[n] == spins_entry]
        if not all(types[n] == 'S' for n in particles):
            raise ValueError("parameters['spins'] may only contain spin species.")

    # Spin channel offsets
    offset = np.asarray(parameters['offset'])
    if not np.issubdtype(offset.dtype, np.number):
        raise ValueError("parameters['offset'] must be an array of real numbers.")
    if offset.size != len(parameters['spins']):
        raise ValueError("parameters['offset'] must have the same number of elements as parameters['spins'].")

    # Mode detuning offsets
    mode_offset = np.asarray(parameters['mode_offset'])
    if (
        not np.issubdtype(mode_offset.dtype, np.number)
        or np.issubdtype(mode_offset.dtype, np.complexfloating)
        or not bool(np.all(np.isfinite(mode_offset)))
    ):
        raise ValueError("parameters['mode_offset'] must be an array of finite real numbers.")
    if mode_offset.size != sum(t in ('C', 'V', 'T') for t in types):
        raise ValueError("parameters['mode_offset'] must have one element per bosonic mode.")

    # Spin subsystem orientation
    euler_angles = np.asarray(parameters['orientation'])
    if (
        not np.issubdtype(euler_angles.dtype, np.number)
        or np.issubdtype(euler_angles.dtype, np.complexfloating)
        or euler_angles.size != 3
    ):
        raise ValueError("parameters['orientation'] must be a real three-element vector of Euler angles.")

    # Rotating frame transformations
    if not isinstance(parameters['rframes'], list):
        raise ValueError("parameters['rframes'] must be a list.")
    for rframe in parameters['rframes']:
        if not isinstance(rframe, list):
            raise ValueError("elements of parameters['rframes'] must be lists.")
        if len(rframe) != 2:
            raise ValueError("elements of parameters['rframes'] must have exactly two sub-elements each.")
        if not isinstance(rframe[0], str):
            raise ValueError("the first part of each element of parameters['rframes'] must be a character string.")
        if rframe[0] not in isotopes:
            raise ValueError("parameters['rframes'] refers to a particle that is not present in the system.")
        particles = [n for n in range(len(isotopes)) if isotopes[n] == rframe[0]]
        if not all(types[n] == 'S' for n in particles):
            raise ValueError("parameters['rframes'] may only refer to spin species.")
        if not isinstance(rframe[1], (int, float, np.integer, np.floating)):
            raise ValueError("the second part of each element of parameters['rframes'] must be a number.")

    # Needs
    if not isinstance(parameters['needs'], list) or not all(isinstance(n, str) for n in parameters['needs']):
        raise ValueError("parameters['needs'] must be a list of character strings.")
    if any(n != 'rho_eq' for n in parameters['needs']):
        raise ValueError("parameters['needs'] may only contain 'rho_eq' in this context.")
