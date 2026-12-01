"""Tests for experiments/nmr_liquids/noesyhsqc.py. SCOPE31-PARTIAL

Target: src/spintropy/experiments/nmr_liquids/noesyhsqc.py

`noesyhsqc.m` has chemical kinetics in the NOESY mixing time. It decouples K
from carbon along with L and R, builds `K_dec=decouple(spin_system,K,[],{'15N'})`
beside `L_dec` and `R_dec`, and propagates both mixing-time stacks under
`1i*R_dec+1i*K_dec`, so exchange acts in the period in which NOESY/EXSY
transfer happens.

The claims pinned here, against answers that do not come from the code under
test:

- **With no relaxation, the mixing time matters only through exchange.** If
  R = 0, the mixing generator `1i*R_dec+1i*K_dec` is `1i*K_dec`, and every
  other period is the same whatever `tmix` is. So for two NH groups that
  exchange, changing `tmix` must change the FIDs, and for the same two groups
  with the rate set to zero it must not change them at all. Mixing under
  `1j*R_dec = 0` alone, which is the identity map, would leave the FIDs
  independent of `tmix` in both cases.
- **The mixing generator is `1i*R_dec+1i*K_dec`, with K decoupled from both
  13C and 15N.** It is read off the `evolution()` call on a system whose
  exchanging parts each carry a 13C, and compared with the generator built
  here by calling `decouple()` directly. The 13C step is checked to change K,
  so code that skipped it would fail. That step changes no number the
  sequence returns, because the state never populates a carbon-involving
  state, so this is the only test that can see it.
- **Every check in the live grumble refuses what it refuses in MATLAB, with
  MATLAB's message.**

Coverage: the mixing period and `_grumble`. The rest of `noesyhsqc()` is
exercised end to end by `src/spintropy/tests/kernel/test_nmr_liquids_alignment_suite.py`.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, decouple, liquid, noesyhsqc
from spintropy.experiments.nmr_liquids import noesyhsqc as noesyhsqc_module

TMIX = 0.05


def _two_nh_groups(rate: float) -> dict:
    """Two amide NH groups in chemical exchange at the given rate, with no relaxation."""

    # Two NH groups with different shifts, one bond coupled within each group
    sys_data = {'isotopes': ['1H', '15N', '1H', '15N'], 'magnet': 14.1, 'output': 'hush'}
    inter: dict[str, Any] = {'zeeman': {'scalar': [8.0, 120.0, 8.6, 124.0]}}
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][1] = -92.0
    inter['coupling']['scalar'][2][3] = -92.0

    # Symmetric exchange between the two groups
    inter['chem'] = {'parts': [[0, 1], [2, 3]], 'rates': np.array([[-rate, rate], [rate, -rate]]), 'concs': [1.0, 1.0]}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys_data, inter)
    return basis(spin_system, bas)


def _two_nch_groups() -> dict:
    """Two exchanging groups that each carry a 1H, a 15N and a 13C."""

    # Proton, nitrogen and carbon in each group, coupled within the group
    sys_data = {'isotopes': ['1H', '15N', '13C', '1H', '15N', '13C'], 'magnet': 14.1, 'output': 'hush'}
    inter: dict[str, Any] = {'zeeman': {'scalar': [8.0, 120.0, 55.0, 8.6, 124.0, 58.0]}}
    inter['coupling'] = {'scalar': [[None] * 6 for _ in range(6)]}
    for h, n, c in ((0, 1, 2), (3, 4, 5)):
        inter['coupling']['scalar'][h][n] = -92.0
        inter['coupling']['scalar'][n][c] = -11.0
        inter['coupling']['scalar'][h][c] = 3.0

    # Symmetric exchange between the two groups
    inter['chem'] = {'parts': [[0, 1, 2], [3, 4, 5]], 'rates': np.array([[-20.0, 20.0], [20.0, -20.0]])}
    inter['chem']['concs'] = [1.0, 1.0]
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys_data, inter)
    return basis(spin_system, bas)


def _parameters(**extra) -> dict:
    """NOESY-HSQC parameters on a small grid that is different in each dimension."""
    parameters = {'tmix': TMIX, 'J': 90.0, 'npoints': [3, 2, 4], 'spins': ['1H', '15N', '1H']}
    parameters['offset'] = [4800, -12000, 4800]
    parameters['sweep'] = [1500, 1000, 1500]
    parameters.update(extra)
    return parameters


def _distance(a: dict, b: dict) -> float:
    """Largest absolute difference across the four States components."""
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in ('pos_pos', 'pos_neg', 'neg_pos', 'neg_neg'))


def _scale(a: dict) -> float:
    """Largest absolute value across the four States components."""
    return max(float(np.max(np.abs(a[k]))) for k in ('pos_pos', 'pos_neg', 'neg_pos', 'neg_neg'))


def test_exchange_acts_during_the_mixing_time():
    """With R = 0 and exchange on, tmix changes the FIDs, as mixing under 1i*K_dec must."""
    spin_system = _two_nh_groups(20.0)
    no_mixing = liquid(spin_system, noesyhsqc, _parameters(tmix=0.0), 'nmr')
    mixing = liquid(spin_system, noesyhsqc, _parameters(), 'nmr')
    assert np.shape(mixing['pos_pos']) == (3, 2, 4)
    assert _scale(no_mixing) > 0.01
    assert _distance(mixing, no_mixing) > 0.1 * _scale(no_mixing)


def test_without_exchange_the_mixing_time_is_inert():
    """The control: with R = 0 and the rate set to zero, tmix changes nothing."""
    spin_system = _two_nh_groups(0.0)
    no_mixing = liquid(spin_system, noesyhsqc, _parameters(tmix=0.0), 'nmr')
    mixing = liquid(spin_system, noesyhsqc, _parameters(), 'nmr')
    assert _scale(no_mixing) > 0.01
    assert _distance(mixing, no_mixing) < 1e-12


def test_the_mixing_generator_is_decoupled_relaxation_plus_kinetics(monkeypatch):
    """As in noesyhsqc.m, the tmix generator is 1i*R_dec+1i*K_dec, with K decoupled from 13C and 15N."""

    # Record the generator of every evolution() call that runs for the mixing time
    real_evolution = noesyhsqc_module.evolution
    generators = []

    def recording_evolution(spin_system, L, coil, rho, timestep, nsteps, output):
        if timestep == TMIX:
            generators.append(L)
        return real_evolution(spin_system, L, coil, rho, timestep, nsteps, output)

    monkeypatch.setattr(noesyhsqc_module, 'evolution', recording_evolution)

    # Capture the operators the context hands the sequence, then run it
    spin_system = _two_nch_groups()
    captured = liquid(spin_system, lambda ss, pars, H, R, K: {'R': R, 'K': K}, _parameters(), 'nmr')
    liquid(spin_system, noesyhsqc, _parameters(), 'nmr')

    # Build the expected generator by the .m's own sequence of decouple() calls
    R, _ = decouple(spin_system, captured['R'], None, ['13C'])
    K, _ = decouple(spin_system, captured['K'], None, ['13C'])
    R_dec, _ = decouple(spin_system, R, None, ['15N'])
    K_dec, _ = decouple(spin_system, K, None, ['15N'])
    expected = sps.csc_matrix(1j * R_dec + 1j * K_dec)

    # The carbon step must be visible, or this test could not catch its absence
    K_15n_only, _ = decouple(spin_system, captured['K'], None, ['15N'])
    assert abs(sps.csc_matrix(K_dec) - sps.csc_matrix(K_15n_only)).max() > 1.0
    assert abs(expected).max() > 1.0

    # Both mixing-time stacks must be propagated under exactly that generator
    assert len(generators) == 2
    for generator in generators:
        assert abs(sps.csc_matrix(generator) - expected).max() == 0.0


# fmt: off
GRUMBLE_CASES = [
    ({'sweep': [1500, np.inf, 1500]}, 'parameters["sweep"] must be a vector of three positive real numbers.'),
    ({'sweep': [1500, -1000, 1500]},  'parameters["sweep"] must be a vector of three positive real numbers.'),
    ({'J': np.inf},                   'parameters["J"] must be a non-zero real number.'),
    ({'J': 0.0},                      'parameters["J"] must be a non-zero real number.'),
    ({'tmix': np.nan},                'parameters["tmix"] must be a non-negative real number.'),
    ({'tmix': -0.01},                 'parameters["tmix"] must be a non-negative real number.'),
]
# fmt: on


@pytest.mark.parametrize(('extra', 'message'), GRUMBLE_CASES)
def test_grumble_refuses_what_the_live_grumble_refuses(extra, message):
    """Each numeric check of noesyhsqc.m's grumble, with its message, before any propagation."""
    spin_system = _two_nh_groups(20.0)
    dim = spin_system['bas']['basis'].shape[0]
    zero = sps.csc_matrix((dim, dim), dtype=complex)
    with pytest.raises(ValueError, match=re.escape(message)):
        noesyhsqc(spin_system, _parameters(**extra), zero, zero, zero)


def test_grumble_requires_both_protons_and_nitrogens():
    """A system without 15N is refused before any propagation, as noesyhsqc.m's grumble refuses it."""
    sys_data = {'isotopes': ['1H', '13C'], 'magnet': 14.1, 'output': 'hush'}
    inter = {'zeeman': {'scalar': [8.0, 55.0]}, 'coupling': {'scalar': [[None, 140.0], [None, None]]}}
    spin_system = basis(create(sys_data, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    dim = spin_system['bas']['basis'].shape[0]
    zero = sps.csc_matrix((dim, dim), dtype=complex)
    with pytest.raises(ValueError, match=re.escape('noesyhsqc requires both 1H and 15N isotopes to be present.')):
        noesyhsqc(spin_system, _parameters(), zero, zero, zero)
