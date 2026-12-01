"""Contract tests for examples/nmr_paramag/calbindin/tm_1igv_lcurve.py.

The example is an L-curve scan: fifteen ipcs() solves on a 128**3 grid, which
take hours, followed by lcurve(), whose answer S the Spinach original prints.
The parity harness compares that S with MATLAB's, so the one property that
these tests pin is that the example hands spinach_capture() exactly the value
lcurve() returned, under the name S, once, at the end of the run.

The solves are replaced by stand-ins in the example's own namespace, so the
whole function body runs in milliseconds and every line from the data loads to
the capture is executed:

- parfor returns fifteen (err, reg) pairs chosen here, so the write-back into
  the preallocated err and reg arrays can be checked at the lcurve() call;
- lcurve returns a sentinel scalar that no other code path can produce, so a
  capture of anything else (lam, err, the printed string) fails;
- spinach_capture is a recorder, so the call is counted and its keys are read.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import spintropy.examples.nmr_paramag.calbindin.tm_1igv_lcurve as example_module

# A value lcurve() cannot return on its own, so only a pass-through matches it
SENTINEL_S = 0.123456789


def _run_with_stand_ins(monkeypatch):
    """Run the example with parfor, lcurve and spinach_capture replaced."""

    # Calls seen by each stand-in, in order
    parfor_calls = []
    lcurve_calls = []
    capture_calls = []

    # parfor stand-in: one (err, reg) pair per item, err = n and reg = 10 n
    def fake_parfor(body, items, broadcast):
        parfor_calls.append((body, list(items), broadcast))
        return [(float(n), 10.0 * n) for n in items]

    # lcurve stand-in: record the arrays it receives, return the sentinel
    def fake_lcurve(lam, err, reg, scale):
        lcurve_calls.append((np.array(lam), np.array(err), np.array(reg), scale))
        return SENTINEL_S

    # Capture stand-in: record every call's keyword arguments
    def fake_capture(**outputs):
        capture_calls.append(outputs)

    # Install the stand-ins where the example looks them up
    monkeypatch.setattr(example_module, 'parfor', fake_parfor)
    monkeypatch.setattr(example_module, 'lcurve', fake_lcurve)
    monkeypatch.setattr(example_module, 'spinach_capture', fake_capture, raising=False)

    # Run the whole example body
    example_module.tm_1igv_lcurve()
    return parfor_calls, lcurve_calls, capture_calls


def test_the_capture_records_the_lcurve_answer_as_s(monkeypatch):
    """spinach_capture(S=S) is called once, with what lcurve() returned."""

    # Run the example with the expensive calls stood in
    _, _, capture_calls = _run_with_stand_ins(monkeypatch)

    # One call, one key, and the key is the .m's variable name
    assert len(capture_calls) == 1, f'expected one capture call, saw {len(capture_calls)}'
    assert set(capture_calls[0]) == {'S'}

    # The captured value is lcurve()'s answer, untouched
    assert capture_calls[0]['S'] == SENTINEL_S


def test_the_capture_follows_the_whole_scan(monkeypatch):
    """The capture comes after the fifteen-point scan has reached lcurve()."""

    # Run the example with the expensive calls stood in
    parfor_calls, lcurve_calls, capture_calls = _run_with_stand_ins(monkeypatch)

    # The scan ran once over the fifteen regularisation parameters
    assert len(parfor_calls) == 1
    assert parfor_calls[0][1] == list(range(15))

    # lcurve() saw the .m's lam grid and the written-back err and reg
    assert len(lcurve_calls) == 1
    lam, err, reg, scale = lcurve_calls[0]
    np.testing.assert_allclose(lam, 10.0 ** np.linspace(-1.5, 1.0, 15), rtol=0, atol=0)
    np.testing.assert_array_equal(err, np.arange(15.0))
    np.testing.assert_array_equal(reg, 10.0 * np.arange(15.0))
    assert scale == 'log'

    # And the capture holds that call's answer
    assert [call['S'] for call in capture_calls] == [SENTINEL_S]
