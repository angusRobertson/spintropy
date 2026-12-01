"""Tests for examples/nmr_paramag/carb_anh/s217c_lcurve.py: the printed smoothing parameter.

The .m prints `num2str(S)`, about five significant digits for this magnitude.
The regularisation scan and the L-curve analysis are replaced by stand-ins and
the printed line is read.

Coverage: PARTIAL -- the printed line only.
"""

from __future__ import annotations

import spintropy.examples.nmr_paramag.carb_anh.s217c_lcurve as module


def test_the_smoothing_parameter_is_printed_to_five_significant_digits(monkeypatch, capsys):
    monkeypatch.setattr(module, 'parfor', lambda *args: [(1.0, 2.0)] * 30)
    monkeypatch.setattr(module, 'lcurve', lambda *args: 0.4893900918477529)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    module.s217c_lcurve()
    assert capsys.readouterr().out == 'Suggested smoothing parameter: 0.48939\n'
