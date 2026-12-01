"""Contract tests for examples/dnp_sol/beam_dnp/beam_scan_point.py.

This module exists because a parfor body cannot live inside an example: a
runner may exec an example into a bare dict that never enters sys.modules, so
a def in it has no importable qualified name and pickle cannot find it. So the
first property asserted is that the body, and everything beam_parameter_scan
broadcasts to it, survive the transport parfor needs. powder() and beamdnp()
are tested elsewhere, and one real item here would be an 800-orientation
powder average, so powder() is replaced by a stand-in.

The second property is that the body computes what the serial loop it replaced
computed: the .m's loop body, a copy of the parameters with irr_powers set to
this nutation frequency, one powder() call with the 'esr' assumptions, and the
real part of the last point of the contact curve.

The load-bearing claims:

- the body pickles by qualified name, and is module-level, not a closure;
- the broadcast beam_parameter_scan builds passes parfor's refusal check,
  the beamdnp handle included, and a lambda in the sequence's slot is refused;
- for every item, the body returns exactly what the serial form returns;
- powder() gets the spin system, the sequence, the 'esr' assumptions and a
  parameter dictionary of its own, with this frequency's irr_powers and the
  caller's offset;
- the caller's parameters and the broadcast frequency grid are not written.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from spintropy import beamdnp
from spintropy.examples.dnp_sol.beam_dnp import beam_scan_point as module
from spintropy.examples.dnp_sol.beam_dnp.beam_scan_point import beam_scan_point
from spintropy.kernel.utilities import parallel

# The nutation frequency grid of the example, read-only so that a write raises
NUTFRQS = np.linspace(20e6, 40e6, 30)
NUTFRQS.flags.writeable = False

# The example's offset grid and reference point, for one pass
OFFSET = np.linspace(-60e6, 60e6, 120)[7] + (-3.3e6)

# A stand-in spin system, which the body hands on untouched
SPIN_SYSTEM: dict = {'sys': {'output': 'hush'}}


def _parameters():
    """The example's parameters at one offset, without the spin system's state."""
    return {
        'coil': ('Lz', '1H'),
        'spins': ['E', '1H'],
        'pulse_dur': [20.0e-9, 28.7e-9],
        'nloops': 165,
        'grid': 'rep_2ang_800pts_sph',
        'needs': ['aniso_eq'],
        'offset': [OFFSET, 0],
    }


def _fake_contact_curve(irr_power, offset):
    """A contact curve whose last point depends on both inputs and is complex."""
    last_point = -(irr_power / 1e6) * (1.0 + offset / 1e8) + 0.25j
    return np.array([1.0 + 2.0j, 3.0 - 1.0j, last_point])


@pytest.fixture
def recorded(monkeypatch):
    """Replace powder() in the body's module, recording what it is handed."""

    calls: list = []

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        calls.append(
            {
                'spin_system': spin_system,
                'pulse_sequence': pulse_sequence,
                'parameters': parameters,
                'irr_powers': parameters['irr_powers'],
                'assumptions': assumptions,
            }
        )
        return _fake_contact_curve(parameters['irr_powers'], parameters['offset'][0])

    monkeypatch.setattr(module, 'powder', fake_powder)
    return {'calls': calls, 'powder': fake_powder}


def _serial_form(n, parameters, nutfrqs, spin_system, powder):
    """The loop body as the example ran it serially, before the parfor."""

    # Set electron nutation frequency
    localpar = parameters.copy()
    localpar['irr_powers'] = nutfrqs[n]

    # Compute the contact curve
    contact_curve = powder(spin_system, beamdnp, localpar, 'esr')

    # Take the last point
    return np.real(contact_curve[-1])


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(beam_scan_point)) is beam_scan_point

    def test_it_is_module_level_and_not_a_closure(self):
        assert beam_scan_point.__qualname__ == 'beam_scan_point'
        assert beam_scan_point.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        broadcast = (_parameters(), NUTFRQS, SPIN_SYSTEM, beamdnp)
        assert parallel._refuse_unpicklable(beam_scan_point, broadcast)

    def test_a_lambda_in_the_sequence_slot_is_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = (_parameters(), NUTFRQS, SPIN_SYSTEM, lambda spin_system, parameters: None)
        with pytest.raises(parallel.ParforLambdaError):
            parallel._refuse_unpicklable(beam_scan_point, broadcast)


class TestTheBodyIsTheSerialLoopBody:
    """What the body computes, item by item, against the form it replaced."""

    def test_every_item_matches_the_serial_form_exactly(self, recorded):
        parameters = _parameters()
        for n in range(len(NUTFRQS)):
            from_body = beam_scan_point(n, parameters, NUTFRQS, SPIN_SYSTEM, beamdnp)
            from_serial = _serial_form(n, parameters, NUTFRQS, SPIN_SYSTEM, recorded['powder'])
            assert from_body == from_serial
            assert np.isrealobj(from_body)

    def test_the_value_is_the_real_part_of_the_last_point(self, recorded):
        value = beam_scan_point(4, _parameters(), NUTFRQS, SPIN_SYSTEM, beamdnp)
        expected = _fake_contact_curve(NUTFRQS[4], OFFSET)[-1].real
        assert value == expected
        assert value < 0

    def test_powder_gets_what_the_m_hands_it(self, recorded):
        beam_scan_point(11, _parameters(), NUTFRQS, SPIN_SYSTEM, beamdnp)
        (call,) = recorded['calls']
        assert call['spin_system'] is SPIN_SYSTEM
        assert call['pulse_sequence'] is beamdnp
        assert call['assumptions'] == 'esr'
        assert call['irr_powers'] == NUTFRQS[11]
        assert call['parameters']['offset'] == [OFFSET, 0]
        assert call['parameters']['grid'] == 'rep_2ang_800pts_sph'

    def test_the_sequence_is_the_broadcast_one(self, recorded):
        """The body calls the sequence it is handed, not a fixed one."""

        def other_sequence():
            return None

        beam_scan_point(0, _parameters(), NUTFRQS, SPIN_SYSTEM, other_sequence)
        assert recorded['calls'][0]['pulse_sequence'] is other_sequence

    def test_each_call_gets_a_parameter_dictionary_of_its_own(self, recorded):
        parameters = _parameters()
        for n in range(3):
            beam_scan_point(n, parameters, NUTFRQS, SPIN_SYSTEM, beamdnp)
        dictionaries = [call['parameters'] for call in recorded['calls']]
        assert len({id(dictionary) for dictionary in dictionaries}) == 3
        assert all(dictionary is not parameters for dictionary in dictionaries)
        assert [call['irr_powers'] for call in recorded['calls']] == [NUTFRQS[0], NUTFRQS[1], NUTFRQS[2]]

    def test_the_callers_parameters_are_not_written(self, recorded):
        parameters = _parameters()
        before = dict(parameters)
        beam_scan_point(2, parameters, NUTFRQS, SPIN_SYSTEM, beamdnp)
        assert 'irr_powers' not in parameters
        assert parameters == before
