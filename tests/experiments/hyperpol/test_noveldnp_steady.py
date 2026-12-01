"""Tests for experiments/hyperpol/noveldnp_steady.py: the value and type clauses of its input check.

Each refusal below is raised before any spin system is touched, so the calls pass an empty spin system and small
matrices. The check is the reference's, clause by clause: the irradiation power, contact time and shot spacing are
non-negative real scalars, the pulse duration is a positive real scalar and is required with a flip pulse, the shift is
a real scalar and the offsets are real numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import noveldnp_steady
from spintropy.experiments.hyperpol import noveldnp_steady as noveldnp_steady_module


def valid_parameters() -> dict:
    """A parameter set that passes every clause, with a flip pulse."""

    return {
        'irr_powers': 15e6,
        'coil': np.ones(4),
        'contact_dur': 500e-9,
        'shot_spacing': 1e-3,
        'flippulse': 1,
        'flipback': 0,
        'pulse_dur': 1.6e-8,
        'addshift': -3.3e6,
        'el_offs': np.array([0.0, 1e6]),
    }


def call_with(**changes) -> object:
    """Calls the experiment with the valid parameters changed as given; None deletes a key."""

    parameters = valid_parameters()
    for key, value in changes.items():
        if value is None:
            del parameters[key]
        else:
            parameters[key] = value
    matrix = np.eye(4)
    return noveldnp_steady({}, parameters, matrix, matrix, matrix)


def test_a_valid_parameter_set_passes_the_check():
    """The check returns nothing for the parameters every clause accepts, with numpy scalars and a complex zero part."""

    matrix = np.eye(4)
    noveldnp_steady_module._grumble(valid_parameters(), matrix, matrix, matrix)
    narrowed = valid_parameters()
    narrowed['irr_powers'] = np.float64(15e6)
    narrowed['el_offs'] = np.array([0.0 + 0.0j, 1e6 + 0.0j])
    narrowed['addshift'] = np.array([-3.3e6])
    noveldnp_steady_module._grumble(narrowed, matrix, matrix, matrix)
    without_flip = valid_parameters()
    without_flip['flippulse'] = 0
    del without_flip['pulse_dur']
    noveldnp_steady_module._grumble(without_flip, matrix, matrix, matrix)


@pytest.mark.parametrize(
    ('key', 'value', 'message'),
    [
        ('irr_powers', -1e6, 'irr_powers.* must be a non-negative real scalar'),
        ('irr_powers', 1e6 + 1j, 'irr_powers.* must be a non-negative real scalar'),
        ('irr_powers', np.array([1e6, 2e6]), 'irr_powers.* must be a non-negative real scalar'),
        ('irr_powers', 'a', 'irr_powers.* must be a non-negative real scalar'),
        ('contact_dur', -2e-6, 'contact_dur.* must be a non-negative real scalar'),
        ('contact_dur', 1e-6 + 1j, 'contact_dur.* must be a non-negative real scalar'),
        ('shot_spacing', -1e-3, 'shot_spacing.* must be a non-negative real scalar'),
        ('shot_spacing', np.array([1e-3, 2e-3]), 'shot_spacing.* must be a non-negative real scalar'),
        ('pulse_dur', 0.0, 'pulse_dur.* must be a positive real scalar'),
        ('pulse_dur', -1e-8, 'pulse_dur.* must be a positive real scalar'),
        ('addshift', 1e6 + 1j, 'addshift.* must be a real scalar'),
        ('addshift', np.array([1e6, 2e6]), 'addshift.* must be a real scalar'),
        ('el_offs', np.array([1e6 + 1j]), 'el_offs.* must be an array of real numbers'),
        ('el_offs', 'a', 'el_offs.* must be an array of real numbers'),
    ],
)
def test_a_value_the_reference_refuses_is_refused(key, value, message):
    """Each negative, complex, vector or non-numeric value is refused with the reference's message."""

    with pytest.raises(ValueError, match=message):
        call_with(**{key: value})


@pytest.mark.parametrize(
    ('key', 'message'),
    [
        ('flippulse', "flip pulse switch must be specified in parameters['flippulse'] variable."),
        ('flipback', "flipback pulse switch must be specified in parameters['flipback'] variable."),
    ],
)
def test_a_missing_switch_gets_the_references_message(key, message):
    """MATLAB R2025b prints each message, with the field as the reference spells it, when the field is absent."""

    with pytest.raises(ValueError) as refusal:
        call_with(**{key: None})
    assert str(refusal.value) == message


def test_a_flip_pulse_without_a_pulse_duration_is_refused():
    """The reference requires the pulse duration when the flip pulse switch is set."""

    with pytest.raises(ValueError, match='pulse duration should be specified'):
        call_with(pulse_dur=None)


def test_a_pulse_duration_given_without_a_flip_pulse_is_still_checked():
    """The reference checks a pulse duration whenever one is present, flip pulse or not."""

    with pytest.raises(ValueError, match='pulse_dur.* must be a positive real scalar'):
        call_with(flippulse=0, pulse_dur=-1.0)


@pytest.mark.parametrize(
    ('key', 'value'),
    [
        ('irr_powers', 0.0),
        ('irr_powers', np.nan),
        ('irr_powers', 15e6 + 0j),
        ('contact_dur', 0.0),
        ('shot_spacing', 0.0),
        ('el_offs', np.array([0.0, 1e6])),
    ],
)
def test_the_edges_the_reference_accepts_pass_the_check(key, value):
    """Measured in R2025b: each of these gets through the check; the clauses refuse only below zero."""

    parameters = valid_parameters()
    parameters['flippulse'] = 0
    del parameters['pulse_dur']
    parameters[key] = value
    matrix = np.eye(4)
    noveldnp_steady_module._grumble(parameters, matrix, matrix, matrix)


@pytest.mark.parametrize(
    ('key', 'value', 'message'),
    [
        ('pulse_dur', 0.0, "parameters['pulse_dur'] must be a positive real scalar."),
        ('pulse_dur', -1.0, "parameters['pulse_dur'] must be a positive real scalar."),
        ('addshift', [1.0, 2.0], "parameters['addshift'] must be a real scalar."),
        ('el_offs', 1.0 + 1.0j, "parameters['el_offs'] must be an array of real numbers."),
        ('el_offs', True, "parameters['el_offs'] must be an array of real numbers."),
    ],
)
def test_the_refusals_measured_in_the_reference_read_as_it_reads(key, value, message):
    """Each input and its message as measured in R2025b, with no flip pulse, the field as spelled here."""

    parameters = valid_parameters()
    parameters['flippulse'] = 0
    del parameters['pulse_dur']
    parameters[key] = value
    matrix = np.eye(4)
    with pytest.raises(ValueError) as refusal:
        noveldnp_steady({}, parameters, matrix, matrix, matrix)
    assert str(refusal.value) == message
