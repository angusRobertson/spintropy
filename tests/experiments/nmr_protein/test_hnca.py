"""Tests for experiments/nmr_protein/hnca.py: the caller's parameters are not written to.

hnca.m fills in parameters.rho0 (Lz on the HN protons) and parameters.coil
when the caller gave none. MATLAB passes the struct by value, so the caller
never gains either field. hcanh.m uses the same two names for different states
(Lz on the HA protons as rho0), so in MATLAB an hcanh call that follows an hnca
call with the same struct still starts from the HA protons.

In the first class the library calls are replaced by stand-ins: state() returns
a column filled with a marker for its kind and spins and records its arguments,
and the rest pass their state through. The second class runs both sequences on
a real five-spin system.

Coverage: SCOPE31-PARTIAL -- this pins the by-value behaviour and the
cross-experiment reuse of one dictionary. The pulse sequence and the grumble
messages are not covered.
"""

from __future__ import annotations

import importlib

import numpy as np
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, hcanh, hnca, state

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


def _hnca_parameters():
    return {'npoints': [2, 2, 2], 'sweep': [1e3, 1e3, 1e3]}


def _hcanh_parameters():
    return {'npoints': [2, 2, 2], 'sweep': [1e3, 1e3, 1e3], 'spins': ['1H', '15N', '1H']}


class TestTheCallersParametersAreNotWritten:
    """MATLAB's parameters.rho0=... and parameters.coil=... edit a local copy of the struct."""

    def test_the_callers_dictionary_gains_no_key(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        parameters = _hnca_parameters()
        hnca(SPIN_SYSTEM, parameters, *_matrices())
        assert sorted(parameters) == ['npoints', 'sweep']

    def test_the_default_states_are_still_built_on_the_hn_protons(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        hnca(SPIN_SYSTEM, _hnca_parameters(), *_matrices())
        assert ('Lz', (0, 5)) in seen['states']
        assert ('L+', (0, 5)) in seen['states']

    def test_the_result_is_the_four_stitched_blocks(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        fid = hnca(SPIN_SYSTEM, _hnca_parameters(), *_matrices())
        assert sorted(fid) == ['neg_neg', 'neg_pos', 'pos_neg', 'pos_pos']
        np.testing.assert_array_equal(fid['pos_pos'], np.ones((2, 2, 2)))

    def test_an_hcanh_call_with_the_same_dictionary_starts_from_the_ha_protons(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        parameters = _hcanh_parameters()
        hnca(SPIN_SYSTEM, parameters, *_matrices())
        hcanh(SPIN_SYSTEM, parameters, *_matrices())
        assert ('Lz', (1,)) in seen['states']


def _real_five_spin_system():
    """The spin system of the hcanh_simple example, with nothing replaced by a stand-in."""
    sys = {
        'magnet': 14.1,
        'isotopes': ['15N', '13C', '1H', '13C', '1H'],
        'labels': ['N', 'CA', 'H', 'C', 'HA'],
        'output': 'hush',
    }
    couplings = [[None] * 5 for _ in range(5)]
    couplings[0][2] = 92
    couplings[0][1] = 11
    couplings[0][3] = 15
    couplings[1][3] = 55
    couplings[1][4] = 140
    inter = {'zeeman': {'scalar': [110, 60, 8, 180, 4]}, 'coupling': {'scalar': couplings}}
    return basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})


class TestTheFailingCallWithNothingReplaced:
    """The reported call itself: hnca, then hcanh with the same dictionary, on a real five-spin system."""

    def test_hcanh_after_hnca_gives_the_fid_of_hcanh_alone(self):
        spin_system = _real_five_spin_system()
        H, _ = hamiltonian(assume(spin_system, 'nmr'))
        zero = sps.csc_matrix(H.shape, dtype=complex)

        def sequence_parameters():
            return {'npoints': [3, 3, 3], 'sweep': [5000.0, 3000.0, 5000.0], 'spins': ['1H', '15N', '1H']}

        fresh = hcanh(spin_system, sequence_parameters(), H, zero, zero)

        shared = sequence_parameters()
        hnca(spin_system, shared, H, zero, zero)
        assert sorted(shared) == ['npoints', 'spins', 'sweep']
        after_hnca = hcanh(spin_system, shared, H, zero, zero)

        # The start state must matter here, or the comparison below proves nothing
        amide_start = sequence_parameters()
        amide_start['rho0'] = state(spin_system, 'Lz', [2], 'cheap')
        from_amide_protons = hcanh(spin_system, amide_start, H, zero, zero)
        assert np.max(np.abs(fresh['pos_pos'] - from_amide_protons['pos_pos'])) > 1e-6 * np.max(
            np.abs(fresh['pos_pos'])
        )

        for block in ('pos_pos', 'pos_neg', 'neg_pos', 'neg_neg'):
            np.testing.assert_array_equal(after_hnca[block], fresh[block])
