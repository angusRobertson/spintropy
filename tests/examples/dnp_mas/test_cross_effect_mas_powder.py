"""Tests for examples/dnp_mas/cross_effect_mas_powder.py: the printed enhancement.

The .m prints `num2str(answer)`, which gives about five significant digits, and
the complex value as a+bi. The example is far too slow for a unit test, so
`create()`, `basis()`, `state()` and `masdnp()` are replaced by stand-ins and the
printed line is read.

Coverage: PARTIAL -- the printed line only.
"""

from __future__ import annotations

import numpy as np

import spintropy.examples.dnp_mas.cross_effect_mas_powder as module


def _run_with_answer(monkeypatch, capsys, answer):
    """Run the example with masdnp() returning `answer`, and return what it printed."""
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'state', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(module, 'masdnp', lambda spin_system, parameters: answer)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    module.cross_effect_mas_powder()
    return capsys.readouterr().out


def test_a_real_answer_is_printed_to_five_significant_digits(monkeypatch, capsys):
    printed = _run_with_answer(monkeypatch, capsys, np.array([[123.456789012345]]))
    assert printed == 'Steady state DNP enhancement: 123.4568\n'


def test_a_complex_answer_is_printed_as_a_plus_bi(monkeypatch, capsys):
    printed = _run_with_answer(monkeypatch, capsys, np.array([[1.23456789012 + 0.5j]]))
    assert printed.startswith('Steady state DNP enhancement: 1.2346')
    assert '+0.5i' in printed.replace(' ', '')
    assert '[[' not in printed
