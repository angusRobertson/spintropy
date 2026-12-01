"""The chirp call of examples/shaped_pulses/shaped_pulse_chirp_af.py carries the `.m`'s seven outputs.

`shaped_pulse_chirp_af.m` asks `chirp_pulse` for all seven outputs, which is what
keeps `chirp_pulse.m`'s `nargout<7` sampling error from firing on a waveform whose
phase jumps exceed pi. Python's arity is fixed, so the example says the same thing
with `cartesian_only=False`. The call is read from the example's source and made
here, so nothing runs a simulation, and the example's own arguments are what is
shown to need the keyword.

See `DIV: cfa5f258449676f370444e`.

Coverage: SCOPE31-PARTIAL -- this pins the example's one chirp call, not the
simulation around it, which the example corpus checks.
"""

from __future__ import annotations

import ast
import inspect

import pytest

from spintropy import chirp_pulse
from spintropy.examples.shaped_pulses import shaped_pulse_chirp_af as example_module


def _chirp_pulse_call():
    """The example's one `chirp_pulse(...)` call, parsed from its source."""

    tree = ast.parse(inspect.getsource(example_module))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'chirp_pulse'
    ]
    assert len(calls) == 1
    return calls[0]


def test_the_call_passes_cartesian_only_false():
    """The keyword is what stands in for the `.m`'s seven outputs."""

    keywords = {keyword.arg: ast.literal_eval(keyword.value) for keyword in _chirp_pulse_call().keywords}
    assert keywords == {'cartesian_only': False}


def test_the_example_arguments_need_the_keyword():
    """At these arguments the default raises, and `False` warns and returns the waveform."""

    arguments = [ast.literal_eval(argument) for argument in _chirp_pulse_call().args]
    assert arguments == [100, 0.1, 2000, 16, 'wurst']
    npts, dur, bwidth, smp, pulse_type = arguments

    with pytest.raises(ValueError, match='insufficient number of points to sample the pulse.'):
        chirp_pulse(npts, dur, bwidth, smp, pulse_type)

    with pytest.warns(UserWarning, match='insufficient number of points'):
        outputs = chirp_pulse(npts, dur, bwidth, smp, pulse_type, cartesian_only=False)
    assert len(outputs) == 7
