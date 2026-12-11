"""Tests for examples/nmr_liquids/inad_three_spin_2d.py: the plotted axis, the decoupling field and the loop's items.

The .m plots with a copy of its parameters whose F1 offset is doubled, so that
the double-quantum axis is calibrated, and it sets `parameters.decouple={}`. The
simulation is replaced by stand-ins and what reaches `plot_2d` and `parfor` is read.

The last section runs the example as far as its parfor call. The name parfor in
the example's module is replaced by a recorder that keeps what it is handed and
stops the run there, so the spin system is built and diluted for real and no
isotopomer is simulated:

- each isotopomer that dilute() returns is one item of the loop: the same objects, in the same order;
- the broadcast is the basis specification, the parameters, the parent spin system, the pulse sequence and the
  apodisation window, and it holds no isotopomer;
- what every worker is sent is as many bytes for two isotopomers as for all of them;
- the body, the reduction and the preallocated accumulator are those of the loop in inad_three_spin_2d.m.

Coverage: PARTIAL -- the plotting parameters, the decoupling field and the parfor call.
"""

from __future__ import annotations

import operator
import pickle

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.nmr_liquids.inad_three_spin_2d as module
from spintropy import inadequate_2d
from spintropy.examples.nmr_liquids.isotopomer_states_cos_plus_sin import isotopomer_states_cos_plus_sin

# The isotopomers the example's molecule has, and the spins of the molecule itself
ISOTOPOMERS = 3
PARENT_SPINS = 3

# The apodisation window of inad_three_spin_2d.m
WINDOW = [['cos'], ['cos']]

# The functions the example calls, taken before any test replaces them
REAL_DILUTE = module.dilute


@pytest.fixture
def seen(monkeypatch):
    """Run the example on stand-ins; record the parameters parfor and plot_2d received."""
    record: dict = {}

    def recording_parfor(function, items, arguments, **keywords):
        record['simulation_parameters'] = arguments[1]
        record['simulation_parameters_before'] = dict(arguments[1])
        return keywords['initial']

    def recording_plot_2d(spin_system, spectrum, parameters, *arguments):
        record['plot_parameters'] = parameters

    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'dilute', lambda *args, **kwargs: [])
    monkeypatch.setattr(module, 'parfor', recording_parfor)
    monkeypatch.setattr(module, 'plot_2d', recording_plot_2d)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.inad_three_spin_2d()
    plt.close('all')
    return record


def test_the_f1_offset_of_the_plot_is_doubled(seen):
    assert list(seen['plot_parameters']['offset']) == [2 * 17604.78, 17604.78]


def test_the_simulation_keeps_the_scalar_offset(seen):
    assert seen['simulation_parameters']['offset'] == 17604.78


def test_the_simulation_parameters_carry_an_empty_decoupling_list(seen):
    assert seen['simulation_parameters']['decouple'] == []


def test_the_plot_parameters_are_a_copy(seen):
    assert seen['plot_parameters'] is not seen['simulation_parameters']
    assert np.isscalar(seen['simulation_parameters']['offset'])


def test_the_double_quantum_axis_is_centred_on_twice_the_single_quantum_axis(monkeypatch):
    # A double-quantum coherence of two like spins precesses at the sum of their offsets, so
    # the real plot_2d must draw F1 about 200 ppm where F2 stays about the 100 ppm carrier
    def peak_spectrum(function, items, arguments, **keywords):
        spectrum = np.zeros_like(keywords['initial'])
        spectrum[4096, 256] = 1.0
        spectrum[4100, 260] = -1.0
        return spectrum

    monkeypatch.setattr(module, 'dilute', lambda *args, **kwargs: [])
    monkeypatch.setattr(module, 'parfor', peak_spectrum)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.inad_three_spin_2d()
    axes = plt.gcf().axes[0]
    f1_centre = np.mean(axes.get_ylim())
    f2_centre = np.mean(axes.get_xlim())
    plt.close('all')
    assert f2_centre == pytest.approx(100.0, abs=1.0)
    assert f1_centre == pytest.approx(200.0, abs=1.0)


# --------------------------------------------------------------------------
# inad_three_spin_2d.m indexes subsystems by the loop variable: a worker is sent its own isotopomers
# --------------------------------------------------------------------------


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
        module.inad_three_spin_2d()
    return kept


def test_each_isotopomer_is_an_item_and_the_broadcast_holds_none(monkeypatch):
    """An item goes to the one worker that runs it and the broadcast to every worker, so each isotopomer travels as
    its own item and the broadcast keeps the five things every iteration reads whole."""
    kept = _run_to_the_loop(monkeypatch)

    # One item per isotopomer: the objects dilute() returned, in its order
    assert kept['body'] is isotopomer_states_cos_plus_sin
    assert kept['items'] is kept['subsystems']
    assert len(kept['items']) == ISOTOPOMERS

    # The broadcast: basis specification, parameters, parent spin system, pulse sequence, window
    bas, parameters, spin_system, sequence, window = kept['broadcast']
    assert 'formalism' in bas
    assert 'zerofill' in parameters
    assert spin_system['comp']['nspins'] == PARENT_SPINS
    assert sequence is inadequate_2d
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
    """The loop of inad_three_spin_2d.m adds each isotopomer's spectrum to zeros(zerofill(2),zerofill(1))."""
    kept = _run_to_the_loop(monkeypatch, keep=2)
    assert set(kept['options']) == {'reduction', 'initial'}
    assert kept['options']['reduction'] is operator.add

    # The preallocated accumulator
    zerofill = kept['broadcast'][1]['zerofill']
    initial = kept['options']['initial']
    assert initial.shape == (zerofill[1], zerofill[0])
    assert initial.dtype == np.dtype(float)
    assert not initial.any()
