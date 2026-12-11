"""Tests for examples/nmr_liquids/pansy_dual_ch.py: what its isotopomer loop hands parfor. SCOPE31-PARTIAL

Target: src/spintropy/examples/nmr_liquids/pansy_dual_ch.py

The example is run as far as its parfor call. The name parfor in the example's module is replaced by a recorder that
keeps what it is handed and stops the run there, so the spin system is built and diluted for real and no isotopomer
is simulated.

The claims:

- each isotopomer that dilute() returns is one item of the loop: the same objects, in the same order;
- the broadcast is the basis specification, the parameters, the parent spin system, the pulse sequence and the
  apodisation window, and it holds no isotopomer;
- what every worker is sent is as many bytes for two isotopomers as for all of them;
- the body, the reduction and the preallocated accumulator are those of the loop in pansy_dual_ch.m.

Coverage: the parfor call. The simulation is not run here.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from spintropy import pansy_cosy
from spintropy.examples.nmr_liquids import pansy_dual_ch as module
from spintropy.examples.nmr_liquids.isotopomer_dual_fid import isotopomer_dual_fid

# The isotopomers the example's molecule has, and the spins of the molecule itself
ISOTOPOMERS = 10
PARENT_SPINS = 26

# The apodisation window of pansy_dual_ch.m
WINDOW = [['sqcos'], ['sqcos']]

# The functions the example calls, taken before any test replaces them
REAL_DILUTE = module.dilute


class _StopAtTheLoop(Exception):
    """Raised by the recorder, so that the example ends at its parfor call."""


def _run_to_the_loop(monkeypatch, keep=None):
    """Run the example up to its parfor call; return what dilute() gave and what parfor was handed."""

    kept = {}

    # Hand on the isotopomers, or the first few of them when asked
    def dilute_spy(*args, **kwargs):
        subsystems = REAL_DILUTE(*args, **kwargs)
        kept['subsystems'] = subsystems if keep is None else subsystems[:keep]
        return kept['subsystems']

    # Keep the call and stop
    def recorder(body, items, broadcast=(), **options):
        kept.update(body=body, items=items, broadcast=broadcast, options=options)
        raise _StopAtTheLoop

    monkeypatch.setattr(module, 'dilute', dilute_spy)
    monkeypatch.setattr(module, 'parfor', recorder)
    with pytest.raises(_StopAtTheLoop):
        module.pansy_dual_ch()
    return kept


def test_each_isotopomer_is_an_item_and_the_broadcast_holds_none(monkeypatch):
    """An item goes to the one worker that runs it and the broadcast to every worker, so each isotopomer travels as
    its own item and the broadcast keeps the five things every iteration reads whole."""
    kept = _run_to_the_loop(monkeypatch)

    # One item per isotopomer: the objects dilute() returned, in its order
    assert kept['body'] is isotopomer_dual_fid
    assert kept['items'] is kept['subsystems']
    assert len(kept['items']) == ISOTOPOMERS

    # The broadcast: basis specification, parameters, parent spin system, pulse sequence, window
    bas, parameters, spin_system, sequence, window = kept['broadcast']
    assert 'formalism' in bas
    assert 'zerofill' in parameters
    assert spin_system['comp']['nspins'] == PARENT_SPINS
    assert sequence is pansy_cosy
    assert window == WINDOW

    # No isotopomer is in it, and every isotopomer is smaller than the parent
    for isotopomer in kept['items']:
        assert all(element is not isotopomer for element in kept['broadcast'])
        assert isotopomer['comp']['nspins'] < PARENT_SPINS


def test_what_every_worker_is_sent_does_not_grow_with_the_isotopomers(monkeypatch):
    """The broadcast is pickled once and installed in every worker of the pool: it is as many bytes for two
    isotopomers as for all of them."""
    few = _run_to_the_loop(monkeypatch, keep=2)
    every = _run_to_the_loop(monkeypatch)
    assert len(few['items']) == 2
    assert len(every['items']) == ISOTOPOMERS

    # The parent spin system, pickled on its own, and the rest of the broadcast
    assert len(few['broadcast']) == len(every['broadcast']) == 5
    assert len(pickle.dumps(few['broadcast'][2])) == len(pickle.dumps(every['broadcast'][2]))
    rest_of_few = pickle.dumps(few['broadcast'][:2] + few['broadcast'][3:])
    rest_of_every = pickle.dumps(every['broadcast'][:2] + every['broadcast'][3:])
    assert rest_of_few == rest_of_every
    assert len(rest_of_every) < 1000


def test_the_fold_is_the_one_the_loop_has(monkeypatch):
    """The loop of pansy_dual_ch.m adds each isotopomer's two spectra to two accumulators, pairwise."""
    kept = _run_to_the_loop(monkeypatch, keep=2)
    assert set(kept['options']) == {'reduction', 'initial'}
    assert kept['options']['reduction']((1, 2), (10, 20)) == (11, 22)

    # The two preallocated accumulators
    zerofill = kept['broadcast'][1]['zerofill']
    spec_a, spec_b = kept['options']['initial']
    assert spec_a.shape == (zerofill[0], zerofill[0])
    assert spec_b.shape == (zerofill[1], zerofill[0])
    assert spec_a.dtype == spec_b.dtype == np.dtype(complex)
    assert not spec_a.any() and not spec_b.any()
