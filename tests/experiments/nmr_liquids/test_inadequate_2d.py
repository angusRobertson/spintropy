"""Tests for experiments/nmr_liquids/inadequate_2d.py. SCOPE31-PARTIAL

Target: src/spintropy/experiments/nmr_liquids/inadequate_2d.py

`inadequate_2d.m` has a decoupling stage: an optional `parameters.decouple`,
defaulted to `{}` before the grumble, checked by the grumble, and applied as
`L=decouple(spin_system,L,[],parameters.decouple)` right after the Liouvillian
is composed. Its grumble also requires `spins` to be present in the system,
and `sweep` and `J` to be finite.

The claims pinned here, each against a reference that does not come from the
decoupling code under test:

- **Decoupling the protons is the same as switching the 13C-1H couplings off.**
  The pulses act on 13C only and there is no relaxation, so proton-involving
  states are reached only through the 13C-1H couplings. `decouple()` zeroes
  every row and column of L that involves a proton, which removes exactly those
  couplings and leaves the proton-free block untouched. So a 13C pair with a
  proton, run with `decouple=['1H']`, must return the FIDs of the same system
  with its 13C-1H couplings set to zero, run with no decoupling at all. The
  coupled run without decoupling is checked to differ, so the comparison has
  something to find.
- **Leaving `decouple` out, or passing `[]`, takes `decouple.m`'s early exit.**
  `inadequate_2d` is called directly on the H, R and K that `liquid()` builds,
  so an absent key reaches the sequence's own default rather than the
  context's. The reference is the same call with the decoupling stage replaced
  by the identity. `decouple()` must be called once, with `[]`, and hand back
  the very L it was given, with its grumble (the first line past the early
  exit) made to raise. This one guards the early exit; it would not detect a
  missing decoupling stage, which would also leave L alone.
- **The caller's parameters are not written into.** MATLAB's struct is a
  value, so the default `{}` cannot reach the caller; a Python dict would.
- **Every check in the live grumble refuses what it refuses in MATLAB, with
  MATLAB's message.**

Coverage: the decoupling stage and `_grumble`. The pulse sequence itself is
exercised end to end by the corpus example `nmr_liquids/inad_three_spin_2d`,
which agrees with MATLAB at 1.9e-13 in the corpus parity comparison.
"""

from __future__ import annotations

import importlib
import re
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, inadequate_2d, liquid

INADEQUATE_2D_MODULE = importlib.import_module('spintropy.experiments.nmr_liquids.inadequate_2d')
DECOUPLE_MODULE = importlib.import_module('spintropy.kernel.decouple')

NPOINTS = [4, 16]


def _system(ch_coupled: bool) -> dict:
    """A 13C pair and a proton, with both 13C-1H couplings on or both off."""

    # Two carbons one bond apart, and a proton one bond from the first of them
    j_one_bond, j_two_bond = (140.0, 6.0) if ch_coupled else (0.0, 0.0)
    sys_data = {'isotopes': ['13C', '13C', '1H'], 'magnet': 9.4, 'output': 'hush'}
    inter: dict[str, Any] = {'zeeman': {'scalar': [40.0, 60.0, 2.0]}}
    inter['coupling'] = {'scalar': [[None, 35.0, j_one_bond], [None, None, j_two_bond], [None, None, None]]}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys_data, inter)
    return basis(spin_system, bas)


def _parameters(**extra) -> dict:
    """INADEQUATE parameters on a small non-square grid."""
    parameters = {'offset': 5000, 'sweep': [8000, 4000], 'npoints': list(NPOINTS), 'spins': ['13C'], 'J': 35}
    parameters.update(extra)
    return parameters


def _run(ch_coupled: bool, **extra) -> dict:
    """Run inadequate_2d through the liquid context."""
    return liquid(_system(ch_coupled), inadequate_2d, _parameters(**extra), 'nmr')


def _distance(a: dict, b: dict) -> float:
    """Largest absolute difference across both States components."""
    return max(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))) for k in ('cos', 'sin'))


@pytest.fixture(scope='module')
def uncoupled() -> dict:
    """The reference: the same system with its 13C-1H couplings switched off."""
    return _run(False)


@pytest.fixture(scope='module')
def coupled() -> dict:
    """The coupled system with no decoupling."""
    return _run(True)


def test_the_proton_coupling_is_visible_without_decoupling(coupled, uncoupled):
    """The control: the 13C-1H coupling changes the FIDs, so the identity below is not vacuous.

    On this grid the reference reaches 0.184 and the coupling moves it by
    0.108, which is 58% of that.
    """
    for name in ('cos', 'sin'):
        assert np.shape(coupled[name]) == (NPOINTS[1], NPOINTS[0])
    scale = max(float(np.max(np.abs(uncoupled[k]))) for k in ('cos', 'sin'))
    assert scale > 0.1
    assert _distance(coupled, uncoupled) > 0.25 * scale


def test_decoupling_the_protons_equals_switching_their_couplings_off(uncoupled):
    """parameters['decouple']=['1H'] applies decouple() to L, as inadequate_2d.m does once L is composed."""
    decoupled = _run(True, decouple=['1H'])
    for name in ('cos', 'sin'):
        assert np.shape(decoupled[name]) == (NPOINTS[1], NPOINTS[0])
    assert _distance(decoupled, uncoupled) < 1e-10


@pytest.fixture(scope='module')
def handed_over() -> dict:
    """What liquid() hands the pulse sequence for the coupled system."""
    grabbed: dict[str, Any] = {}

    def grab(spin_system, parameters, H, R, K):
        grabbed.update(spin_system=spin_system, parameters=dict(parameters), H=H, R=R, K=K)
        return {}

    liquid(_system(True), grab, _parameters(), 'nmr')
    return grabbed


def _no_decoupling_stage(spin_system, L, rho, spins):
    """The decoupling stage removed outright: L and rho come back as they went in."""
    return L, rho


def _past_the_early_exit(*args, **kwargs):
    """Stands in for decouple()'s grumble, the first line after its early exit."""
    raise AssertionError('decouple() went past its early exit')


@pytest.mark.parametrize('extra', [pytest.param({}, id='absent'), pytest.param({'decouple': []}, id='empty')])
def test_no_decoupling_takes_the_early_exit_in_decouple(handed_over, extra, monkeypatch):
    """An absent or empty decouple list leaves L alone, through decouple.m's `if isempty(spins), return`.

    inadequate_2d is called directly, so an absent key reaches its own default,
    set before its grumble as in the .m, and not liquid()'s. The reference is
    the same call with the decoupling stage replaced by the identity, so it
    does not come from decouple(). decouple()'s grumble is made to raise, so
    the early exit is the only way through.
    """
    spin_system, H, R, K = (handed_over[k] for k in ('spin_system', 'H', 'R', 'K'))
    parameters = {k: v for k, v in handed_over['parameters'].items() if k != 'decouple'}
    parameters.update(extra)

    # The reference: no decoupling stage at all
    with monkeypatch.context() as patch:
        patch.setattr(INADEQUATE_2D_MODULE, 'decouple', _no_decoupling_stage)
        reference = inadequate_2d(spin_system, dict(parameters), H, R, K)

    # Under test: the real decouple(), which must return before its grumble
    real_decouple = INADEQUATE_2D_MODULE.decouple
    calls = []

    def spy(spin_system, L, rho, spins):
        L_out, rho_out = real_decouple(spin_system, L, rho, spins)
        calls.append((spins, L_out is L, rho_out is rho))
        return L_out, rho_out

    monkeypatch.setattr(INADEQUATE_2D_MODULE, 'decouple', spy)
    monkeypatch.setattr(DECOUPLE_MODULE, '_grumble', _past_the_early_exit)
    answer = inadequate_2d(spin_system, parameters, H, R, K)

    # One call, with an empty list, handing back the very objects it was given
    assert calls == [([], True, True)]
    for name in ('cos', 'sin'):
        assert np.shape(answer[name]) == (NPOINTS[1], NPOINTS[0])
    assert _distance(answer, reference) < 1e-12


def test_the_callers_parameters_are_not_written_into():
    """The default decouple list is set on a copy, as MATLAB's by-value struct is."""
    spin_system = _system(True)
    parameters = _parameters()
    dim = spin_system['bas']['basis'].shape[0]
    zero = sps.csc_matrix((dim, dim), dtype=complex)
    inadequate_2d(spin_system, parameters, zero, zero, zero)
    assert 'decouple' not in parameters


# fmt: off
GRUMBLE_CASES = [
    ({'sweep': [np.inf, 4000]},  'parameters["sweep"] must contain two positive real numbers.'),
    ({'sweep': [-8000, 4000]},   'parameters["sweep"] must contain two positive real numbers.'),
    ({'spins': [13]},            'parameters["spins"] must be a single-element cell array of character strings.'),
    ({'spins': ['15N']},         'parameters["spins"] refers to an isotope that is not present in the system.'),
    ({'decouple': '1H'},         'parameters["decouple"], if specified, must be a cell array.'),
    ({'decouple': ['15N']},      'parameters["decouple"] contains isotopes that are not present in the system.'),
    ({'npoints': [4.5, 6]},      'parameters["npoints"] must contain two positive integers.'),
    ({'npoints': [0, 6]},        'parameters["npoints"] must contain two positive integers.'),
    ({'J': np.nan},              'parameters["J"] must be a non-zero real scalar.'),
    ({'J': 0},                   'parameters["J"] must be a non-zero real scalar.'),
]
# fmt: on


@pytest.mark.parametrize(('extra', 'message'), GRUMBLE_CASES)
def test_grumble_refuses_what_the_live_grumble_refuses(extra, message):
    """Each check of inadequate_2d.m's grumble, with its message, before any propagation."""
    spin_system = _system(True)
    dim = spin_system['bas']['basis'].shape[0]
    zero = sps.csc_matrix((dim, dim), dtype=complex)
    with pytest.raises(ValueError, match=re.escape(message)):
        inadequate_2d(spin_system, _parameters(**extra), zero, zero, zero)
