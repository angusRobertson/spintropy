"""Tests for experiments/nmr_protein/hncoca.py: the caller's parameters are not written to.

hncoca.m fills in parameters.rho0 (Lz on the HN protons) and parameters.coil
when the caller gave none. MATLAB passes the struct by value, so the caller
never gains either field. hcanh.m uses the same name rho0 for Lz on the HA
protons, so in MATLAB an hcanh call that follows an hncoca call with the same
struct still starts from the HA protons.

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

from spintropy import hcanh, hncoca

HNCOCA = importlib.import_module('spintropy.experiments.nmr_protein.hncoca')
HCANH = importlib.import_module('spintropy.experiments.nmr_protein.hcanh')

DIM = 3
LABELS = ['H', 'HA', 'CA', 'C', 'N', 'H']
ISOTOPES = ['1H', '1H', '13C', '13C', '15N', '1H']
SPIN_SYSTEM = {
    'bas': {'formalism': 'sphten-liouv'},
    'comp': {'labels': LABELS, 'isotopes': ISOTOPES},
    'sys': {'output': 'hush'},
}


def _matrices():
    zero = np.zeros((DIM, DIM))
    return zero, zero, zero


def _install_stand_ins(monkeypatch):
    seen: dict[str, list] = {'states': []}

    def fake_state(spin_system, kind, spins, *rest):
        seen['states'].append((kind, tuple(spins)))
        marker = 1.0 if kind == 'Lz' else 2.0
        return np.full((DIM, 1), marker + 10.0 * sum(spins))

    for module in (HNCOCA, HCANH):
        monkeypatch.setattr(module, 'state', fake_state)
        monkeypatch.setattr(module, 'operator', lambda spin_system, kind, spins: np.eye(DIM))
        monkeypatch.setattr(module, 'coherence', lambda spin_system, rho, spec: rho)
        monkeypatch.setattr(module, 'step', lambda spin_system, operator, rho, angle: rho)
        monkeypatch.setattr(module, 'evolution', lambda spin_system, L, coil, rho, *rest: rho)
        monkeypatch.setattr(module, 'decouple', lambda spin_system, L, rho, spins: (L, rho))
        monkeypatch.setattr(module, 'stitch', lambda *args: np.ones((2, 2, 2)))
    return seen


def _hncoca_parameters():
    return {'npoints': [2, 2, 2], 'sweep': [1e3, 1e3, 1e3], 'tau': [1e-3, 1e-3, 1e-3, 1e-3]}


def _hcanh_parameters():
    return {'npoints': [2, 2, 2], 'sweep': [1e3, 1e3, 1e3], 'spins': ['1H', '15N', '1H']}


class TestTheCallersParametersAreNotWritten:
    """MATLAB's parameters.rho0=... and parameters.coil=... edit a local copy of the struct."""

    def test_the_callers_dictionary_gains_no_key(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        parameters = _hncoca_parameters()
        hncoca(SPIN_SYSTEM, parameters, *_matrices())
        assert sorted(parameters) == ['npoints', 'sweep', 'tau']

    def test_the_default_states_are_still_built_on_the_hn_protons(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        hncoca(SPIN_SYSTEM, _hncoca_parameters(), *_matrices())
        assert ('Lz', (0, 5)) in seen['states']
        assert ('L+', (0, 5)) in seen['states']

    def test_the_result_is_the_four_stitched_blocks(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        fid = hncoca(SPIN_SYSTEM, _hncoca_parameters(), *_matrices())
        assert sorted(fid) == ['neg_neg', 'neg_pos', 'pos_neg', 'pos_pos']
        np.testing.assert_array_equal(fid['pos_pos'], np.ones((2, 2, 2)))

    def test_an_hcanh_call_with_the_same_dictionary_starts_from_the_ha_protons(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        parameters = {**_hncoca_parameters(), **_hcanh_parameters()}
        hncoca(SPIN_SYSTEM, parameters, *_matrices())
        hcanh(SPIN_SYSTEM, parameters, *_matrices())
        assert ('Lz', (1,)) in seen['states']
