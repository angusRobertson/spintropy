"""Tests for experiments/nmr_protein/hcanh.py: the caller's parameters are not written to.

hcanh.m fills in parameters.rho0 (Lz on the HA protons) and parameters.coil
(L+ on the HN protons) when the caller gave none. MATLAB passes the struct by
value, so the caller never gains either field. hnca.m and hncoca.m use the same
name rho0 for Lz on the HN protons, so in MATLAB an hnca call that follows an
hcanh call with the same struct still starts from the HN protons.

The library calls are replaced by stand-ins: state() returns a column filled
with a marker for its kind and spins and records its arguments, and the rest
pass their state through.

Coverage: SCOPE31-PARTIAL -- this pins the by-value behaviour and the
cross-experiment reuse of one dictionary. The pulse sequence and the grumble
messages are not covered.
"""

from __future__ import annotations

import importlib

import numpy as np

from spintropy import hcanh, hnca

HNCA = importlib.import_module('spintropy.experiments.nmr_protein.hnca')
HCANH = importlib.import_module('spintropy.experiments.nmr_protein.hcanh')

DIM = 3
LABELS = ['H', 'HA', 'CA', 'C', 'N', 'H']
SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}, 'comp': {'labels': LABELS}, 'sys': {'output': 'hush'}}


def _matrices():
    zero = np.zeros((DIM, DIM))
    return zero, zero, zero


def _install_stand_ins(monkeypatch):
    seen: dict[str, list] = {'states': []}

    def fake_state(spin_system, kind, spins, *rest):
        seen['states'].append((kind, tuple(spins)))
        marker = 1.0 if kind == 'Lz' else 2.0
        return np.full((DIM, 1), marker + 10.0 * sum(spins))

    for module in (HNCA, HCANH):
        monkeypatch.setattr(module, 'state', fake_state)
        monkeypatch.setattr(module, 'operator', lambda spin_system, kind, spins: np.eye(DIM))
        monkeypatch.setattr(module, 'coherence', lambda spin_system, rho, spec: rho)
        monkeypatch.setattr(module, 'step', lambda spin_system, operator, rho, angle: rho)
        monkeypatch.setattr(module, 'evolution', lambda spin_system, L, coil, rho, *rest: rho)
        monkeypatch.setattr(module, 'decouple', lambda spin_system, L, rho, spins: (L, rho))
        monkeypatch.setattr(module, 'stitch', lambda *args: np.ones((2, 2, 2)))
    return seen


def _parameters():
    return {'npoints': [2, 2, 2], 'sweep': [1e3, 1e3, 1e3], 'spins': ['1H', '15N', '1H']}


class TestTheCallersParametersAreNotWritten:
    """MATLAB's parameters.rho0=... and parameters.coil=... edit a local copy of the struct."""

    def test_the_callers_dictionary_gains_no_key(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        parameters = _parameters()
        hcanh(SPIN_SYSTEM, parameters, *_matrices())
        assert sorted(parameters) == ['npoints', 'spins', 'sweep']

    def test_the_default_states_are_still_built_on_the_ha_and_hn_protons(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        hcanh(SPIN_SYSTEM, _parameters(), *_matrices())
        assert ('Lz', (1,)) in seen['states']
        assert ('L+', (0, 5)) in seen['states']

    def test_the_result_is_the_four_stitched_blocks(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        fid = hcanh(SPIN_SYSTEM, _parameters(), *_matrices())
        assert sorted(fid) == ['neg_neg', 'neg_pos', 'pos_neg', 'pos_pos']
        np.testing.assert_array_equal(fid['pos_pos'], np.ones((2, 2, 2)))

    def test_an_hnca_call_with_the_same_dictionary_starts_from_the_hn_protons(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        parameters = _parameters()
        hcanh(SPIN_SYSTEM, parameters, *_matrices())
        hnca(SPIN_SYSTEM, parameters, *_matrices())
        assert ('Lz', (0, 5)) in seen['states']
