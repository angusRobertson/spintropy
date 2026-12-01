"""
R-sequences described in Malcolm Levitt's review:

         https://doi.org/10.1002/9780470034590.emrstm0551

Nomenclature is based on the following notation RN_{n}^{nu}. Syntax:

    phases, pulse_amp, pulse_dur = rsequence(n_rotor_periods,
        n_blocks_per_period, phase_factor, n_cycle_repeats,
        mas_rate, element_type, supercycle_type)

Parameters:

    n_rotor_periods     -  "small n" symmetry number, gives number of
                            rotor periods required in the R symmetry

    n_blocks_per_period -  "capital N" symmetry number, gives the number of
                            R elements contained within the R symmetry

    phase_factor        -  "nu" to calculate the alternating phase in the
                            R sequence:

                           180*nu/N = 180*phase_factor/n_blocks_per_period

    n_cycle_repeats     -  number of times the full R sequence is applied

    mas_rate            -  rotor spinning rate, Hz

    element_type        -  R element needs to be an inversion pulse. Common
                           R elements are:

                            '180_pulse'   : simple inversion pulse

                            '90270_pulse' : composite inversion pulse

    supercycle_type     -  The R sequence can be repeated multiple
                           times in combination with supercycles, for
                           improved performance, removal of undesired
                           higher order terms. Common supercycles are:

                            'hetero_single_quantum'
                            'homo_double_quantum_nucycle'
                            'homo_double_quantum_nupicycle'

Output:

    phases    - the sequence of pulse phases, radians

    pulse_amp - RF nutation frequency in rad/s, a scalar because
                R-sequences are phase-modulated

    pulse_dur - duration of the pulses in the sequence element,
                a vector with the length matching the number of
                pulses in the sequence element (seconds)

Translated from rsequence.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rsequence.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Levitt2007', 'Symmetry-based MAS pulse sequences')
def rsequence(
    n_rotor_periods: int,
    n_blocks_per_period: int,
    phase_factor: int | float | np.integer | np.floating,
    n_cycle_repeats: int,
    mas_rate: int | float | np.integer | np.floating,
    element_type: str,
    supercycle_type: str,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Returns R-sequence phases, pulse amplitude, and pulse durations."""

    # Check consistency
    _grumble(
        n_rotor_periods, n_blocks_per_period, phase_factor, n_cycle_repeats, mas_rate, element_type, supercycle_type
    )

    # Whole-number floats pass validation and must size arrays, loops and repeats as integers
    n_blocks_per_period = int(n_blocks_per_period)
    n_cycle_repeats = int(n_cycle_repeats)

    # Get rotor period (seconds)
    rotor_period = 1 / mas_rate

    # Get R element (either simple or composite) duration (seconds)
    r_element_dur = n_rotor_periods * rotor_period / n_blocks_per_period

    # Decide sequence element
    if element_type == '180_pulse':
        # Get RF amplitude (rad/s)
        pulse_amp = np.pi / r_element_dur

        # One duration (seconds)
        pulse_dur = np.array([r_element_dur])

        # Calculate phase grid
        phases = np.zeros(n_blocks_per_period)
        for q in range(n_blocks_per_period):
            phases[q] = ((-1) ** q) * np.pi * phase_factor / n_blocks_per_period

    elif element_type == '90270_pulse':
        # Get RF amplitude (rad/s)
        pulse_amp = 2 * np.pi / r_element_dur

        # Two durations (seconds)
        pulse_dur = np.array([(1 / 4) * r_element_dur, (3 / 4) * r_element_dur])

        # Calculate phase grid
        phases = np.zeros(n_blocks_per_period * 2)
        for q in range(n_blocks_per_period):
            phases[2 * q] = ((-1) ** q) * np.pi * phase_factor / n_blocks_per_period
            phases[2 * q + 1] = phases[2 * q] + np.pi

    else:
        # Complain and bomb out
        raise ValueError('unknown sequence element type.')

    # Apply the supercycle
    if supercycle_type == 'hetero_single_quantum':
        # Replicate with inverted phases
        phases = np.concatenate([phases, -phases])

        # Replicate with shifted phases
        phases = np.concatenate([phases, phases + 2 * np.pi / 3, phases + 4 * np.pi / 3])

    elif supercycle_type == 'homo_double_quantum_nupicycle':
        # Replicate with inverted phases
        # and a two-step pi supercycle
        phases = np.concatenate([phases, -phases, -phases + np.pi, phases + np.pi])

    elif supercycle_type == 'homo_double_quantum_nucycle':
        # Replicate with inverted phases
        phases = np.concatenate([phases, -phases])

    else:
        # Complain and bomb out
        raise ValueError('unknown supercycle type.')

    # Repeat the specified number of times
    phases = np.tile(phases, n_cycle_repeats)

    return phases, pulse_amp, pulse_dur


def _grumble(
    n_rotor_periods: int,
    n_blocks_per_period: int,
    phase_factor: int | float | np.integer | np.floating,
    n_cycle_repeats: int,
    mas_rate: int | float | np.integer | np.floating,
    element_type: str,
    supercycle_type: str,
) -> None:
    """Input validation for rsequence."""
    if (
        not np.isscalar(n_rotor_periods)
        or not np.isreal(n_rotor_periods)
        or n_rotor_periods != int(n_rotor_periods)
        or n_rotor_periods < 1
    ):
        raise ValueError('n_rotor_periods must be a positive real integer.')
    if (
        not np.isscalar(n_blocks_per_period)
        or not np.isreal(n_blocks_per_period)
        or n_blocks_per_period != int(n_blocks_per_period)
        or n_blocks_per_period < 1
    ):
        raise ValueError('n_blocks_per_period must be a positive real integer.')
    if (
        not np.isscalar(n_cycle_repeats)
        or not np.isreal(n_cycle_repeats)
        or n_cycle_repeats != int(n_cycle_repeats)
        or n_cycle_repeats < 1
    ):
        raise ValueError('n_cycle_repeats must be a positive real integer.')
    if not np.isscalar(mas_rate) or not np.isreal(mas_rate) or not np.isfinite(mas_rate) or mas_rate <= 0:
        raise ValueError('mas_rate must be a finite positive real scalar.')
    if not np.isscalar(phase_factor) or not np.isreal(phase_factor):
        raise ValueError('phase_factor must be a real scalar.')
    if not isinstance(element_type, str):
        raise ValueError('element_type must be a character string.')
    if not isinstance(supercycle_type, str):
        raise ValueError('supercycle_type must be a character string.')


# Effortlessness is hard.
#
# Sarah Sands
