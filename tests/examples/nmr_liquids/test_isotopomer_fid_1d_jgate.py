"""Contract tests for examples/nmr_liquids/isotopomer_fid_1d_jgate.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first thing asserted is that the body and
everything inad_cyprinol and inad_sucrose broadcast to it survive the
transport parfor needs.

The second thing asserted is the gate, which is the only arithmetic this body
owns. inad_cyprinol.m computes

    c_idx=find(cellfun(@(x)strcmp(x,'13C'),subsystems{n}.comp.isotopes));
    J=trace(get_coupling(subsystems{n},c_idx(1),c_idx(2)))/3;
    if abs(J)>2*pi*1.0

and every part of that is load-bearing: dropping the /3 triples J, taking the
second and third 13C spins instead of the first two reads a different pair,
matching '1H' reads a different pair again, and a non-strict comparison admits
an item the .m rejects. Each has its own test, written so that the wrong
implementation gives the opposite verdict rather than a near miss.

The four statements INSIDE the gate belong to isotopomer_fid_1d and are tested
there. What is asserted here is that they are reached by delegation, with all
seven arguments forwarded unchanged and the result returned unaltered, and
that a rejected item returns the exact additive identity of the accumulator
the call sites preallocate.

No test runs a simulation: inad_cyprinol and inad_sucrose are minutes-tier.

Coverage: the gate and the transport contract.
"""

from __future__ import annotations

import inspect
import operator
import pickle

import numpy as np
import pytest

from spintropy import inadequate, parfor
from spintropy.examples.nmr_liquids import isotopomer_fid_1d_jgate as jgate_module
from spintropy.examples.nmr_liquids.isotopomer_fid_1d import isotopomer_fid_1d
from spintropy.examples.nmr_liquids.isotopomer_fid_1d_jgate import isotopomer_fid_1d_jgate
from spintropy.kernel.utilities import parallel

# The two examples both zerofill to 8192; a shorter one keeps the arrays cheap
# while leaving the scalar-not-a-list shape of the .m intact.
ZEROFILL = 16

PARAMETERS = {'zerofill': ZEROFILL, 'spins': ['13C'], 'J': 50}

WINDOW = [['exp', 6]]


def _isotropic(value):
    """A 3x3 coupling tensor whose trace is 3*value, so that J is value."""
    return value * np.eye(3)


def _subsystem(isotopes, couplings):
    """The smallest dict get_coupling and the gate both accept.

    `couplings` maps (n, k) to a 3x3 tensor, in the forward direction only;
    get_coupling adds the forward and backward entries, so the backward slot
    is left empty exactly as dilute() would leave it.
    """
    nspins = len(isotopes)
    matrix = [[None] * nspins for _ in range(nspins)]
    for (n, k), tensor in couplings.items():
        matrix[n][k] = tensor
    return {'comp': {'isotopes': isotopes}, 'inter': {'coupling': {'matrix': matrix}}}


def _two_carbons(j_value):
    """A 1H-13C-13C system whose only coupling is between the two carbons."""
    return _subsystem(['1H', '13C', '13C'], {(1, 2): _isotropic(j_value)})


def _run(subsystems, delegate_result=None, record=None):
    """Call the body on item 0 with a recording stand-in for the delegate."""

    def _delegate(*args):
        if record is not None:
            record.append(args)
        return delegate_result

    original = jgate_module.isotopomer_fid_1d
    jgate_module.isotopomer_fid_1d = _delegate
    try:
        return isotopomer_fid_1d_jgate(0, subsystems, {}, PARAMETERS, {'parent': True}, inadequate, WINDOW)
    finally:
        jgate_module.isotopomer_fid_1d = original


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(isotopomer_fid_1d_jgate)) is isotopomer_fid_1d_jgate

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert isotopomer_fid_1d_jgate.__qualname__ == 'isotopomer_fid_1d_jgate'
        assert isotopomer_fid_1d_jgate.__closure__ is None

    def test_the_pulse_sequence_handle_pickles(self):
        """inad_cyprinol.m already passes @inadequate into liquid()."""
        assert pickle.loads(pickle.dumps(inadequate)) is inadequate

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple inad_cyprinol.py hands parfor, minus the heavy parts."""
        broadcast: tuple = (
            [_two_carbons(2 * np.pi * 50.0)],
            {'formalism': 'sphten-liouv'},
            PARAMETERS,
            {'sys': {}},
            inadequate,
            WINDOW,
        )
        assert parallel._refuse_unpicklable(isotopomer_fid_1d_jgate, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ([{'a': 1}], {}, {}, {}, lambda spin_system, parameters: None, [])
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(isotopomer_fid_1d_jgate, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheJCouplingGate:
    """`abs(J)>2*pi*1.0` on `trace(get_coupling(n,c_idx(1),c_idx(2)))/3`."""

    def test_a_strong_coupling_runs_the_simulation(self):
        sentinel = np.arange(ZEROFILL, dtype=complex)
        assert _run([_two_carbons(2 * np.pi * 50.0)], sentinel) is sentinel

    def test_a_weak_coupling_contributes_nothing(self):
        result = _run([_two_carbons(2 * np.pi * 0.5)], np.arange(ZEROFILL, dtype=complex))
        assert np.array_equal(result, np.zeros(ZEROFILL, dtype=complex))

    def test_the_threshold_is_two_pi_hertz_and_not_one(self):
        """A body comparing abs(J) against 1.0 rad/s would admit this item."""
        record: list = []
        _run([_two_carbons(2.0)], record=record)
        assert record == []

    def test_the_trace_is_divided_by_three(self):
        """Trace 3*2*pi*0.9 -> J=2*pi*0.9, rejected. Without the /3 it passes."""
        record: list = []
        _run([_two_carbons(2 * np.pi * 0.9)], record=record)
        assert record == []

    def test_the_comparison_is_strict(self):
        """`>` in the .m, not `>=`: an item exactly on the threshold is out."""
        record: list = []
        _run([_two_carbons(2 * np.pi * 1.0)], record=record)
        assert record == []

    def test_the_gate_takes_the_absolute_value(self):
        """A negative J of the same size runs, as abs() in the .m demands."""
        record: list = []
        _run([_two_carbons(-2 * np.pi * 50.0)], record=record)
        assert len(record) == 1

    def test_the_first_two_carbons_are_the_pair(self):
        """c_idx[0], c_idx[1]. Using the second and third carbons reads the
        uncoupled pair here and would reject the item."""
        subsystem = _subsystem(['13C', '13C', '13C'], {(0, 1): _isotropic(2 * np.pi * 50.0)})
        record: list = []
        _run([subsystem], record=record)
        assert len(record) == 1

    def test_a_coupling_between_the_later_carbons_is_not_the_one_tested(self):
        """The mirror of the previous test: only spins 1 and 2 are coupled, and
        the gate looks at spins 0 and 1, so the item is rejected."""
        subsystem = _subsystem(['13C', '13C', '13C'], {(1, 2): _isotropic(2 * np.pi * 50.0)})
        record: list = []
        _run([subsystem], record=record)
        assert record == []

    def test_the_isotope_label_is_13c(self):
        """Selecting on '1H' would pick spins 0 and 1, which are uncoupled."""
        subsystem = _subsystem(['1H', '1H', '13C', '13C'], {(2, 3): _isotropic(2 * np.pi * 50.0)})
        record: list = []
        _run([subsystem], record=record)
        assert len(record) == 1

    def test_the_item_index_selects_the_subsystem(self):
        """A body ignoring n would gate every item on the first isotopomer."""
        subsystems = [_two_carbons(2 * np.pi * 0.1), _two_carbons(2 * np.pi * 50.0)]
        record = []

        def _delegate(*args):
            record.append(args)
            return np.zeros(ZEROFILL, dtype=complex)

        original = jgate_module.isotopomer_fid_1d
        jgate_module.isotopomer_fid_1d = _delegate
        try:
            isotopomer_fid_1d_jgate(1, subsystems, {}, PARAMETERS, {}, inadequate, WINDOW)
        finally:
            jgate_module.isotopomer_fid_1d = original

        assert len(record) == 1
        assert record[0][0] == 1


class TestTheDelegation:
    """The four statements inside the gate are isotopomer_fid_1d's, not a copy."""

    def test_the_delegate_is_the_one_dimensional_body(self):
        """A swap to the fft2 body would silently change the transform rank."""
        assert jgate_module.isotopomer_fid_1d is isotopomer_fid_1d

    def test_every_argument_is_forwarded_unchanged_and_in_order(self):
        subsystems = [_two_carbons(2 * np.pi * 50.0)]
        bas = {'formalism': 'sphten-liouv'}
        spin_system = {'parent': True}
        record = []

        def _delegate(*args):
            record.append(args)
            return np.zeros(ZEROFILL, dtype=complex)

        original = jgate_module.isotopomer_fid_1d
        jgate_module.isotopomer_fid_1d = _delegate
        try:
            isotopomer_fid_1d_jgate(0, subsystems, bas, PARAMETERS, spin_system, inadequate, WINDOW)
        finally:
            jgate_module.isotopomer_fid_1d = original

        assert record[0] == (0, subsystems, bas, PARAMETERS, spin_system, inadequate, WINDOW)

    def test_the_parent_spin_system_reaches_the_delegate_not_the_subsystem(self):
        """inad_cyprinol.m apodises with the PARENT spin_system. The delegate
        is what calls apodisation, so the parent must arrive there intact."""
        subsystems = [_two_carbons(2 * np.pi * 50.0)]
        spin_system = {'parent': True}
        record: list = []
        _run(subsystems, np.zeros(ZEROFILL, dtype=complex), record=record)
        assert record[0][4] is not subsystems[0]
        assert record[0][4] == spin_system

    def test_the_result_is_returned_unaltered(self):
        """No fftshift, no real(), no scaling on the way back out."""
        sentinel = np.arange(ZEROFILL, dtype=complex) + 1j
        assert _run([_two_carbons(2 * np.pi * 50.0)], sentinel) is sentinel


class TestTheRejectedItemIsTheAdditiveIdentity:
    """The one divergence from the .m: the gate returns a value, not nothing."""

    def test_it_matches_the_preallocation_the_examples_pass_as_initial(self):
        rejected = _run([_two_carbons(0.0)])
        initial = np.zeros(PARAMETERS['zerofill'], dtype=complex)
        assert rejected.shape == initial.shape
        assert rejected.dtype == initial.dtype

    def test_adding_it_changes_nothing(self):
        rejected = _run([_two_carbons(0.0)])
        accumulator = np.arange(ZEROFILL, dtype=complex) + 3j
        assert np.array_equal(accumulator + rejected, accumulator)

    def test_the_fold_over_a_wholly_rejected_range_returns_the_preallocation(self):
        """Every isotopomer gated out, as the .m leaves `spectrum` untouched."""
        subsystems = [_two_carbons(2 * np.pi * 0.1) for _ in range(4)]
        initial = np.zeros(ZEROFILL, dtype=complex)
        spectrum = parfor(
            isotopomer_fid_1d_jgate,
            range(len(subsystems)),
            (subsystems, {}, PARAMETERS, {}, inadequate, WINDOW),
            serial=True,
            reduction=operator.add,
            initial=initial,
        )
        assert np.array_equal(spectrum, initial)

    def test_the_fold_reproduces_the_serial_accumulation(self):
        """A mixed range: the sum must equal the .m's if-guarded accumulation."""
        subsystems = [
            _two_carbons(2 * np.pi * 0.1),
            _two_carbons(2 * np.pi * 50.0),
            _two_carbons(2 * np.pi * 0.9),
            _two_carbons(2 * np.pi * 20.0),
        ]
        initial = np.zeros(ZEROFILL, dtype=complex)
        contribution = np.arange(ZEROFILL, dtype=complex) + 2j

        def _delegate(*args):
            return contribution

        original = jgate_module.isotopomer_fid_1d
        jgate_module.isotopomer_fid_1d = _delegate
        try:
            spectrum = parfor(
                isotopomer_fid_1d_jgate,
                range(len(subsystems)),
                (subsystems, {}, PARAMETERS, {}, inadequate, WINDOW),
                serial=True,
                reduction=operator.add,
                initial=initial,
            )
        finally:
            jgate_module.isotopomer_fid_1d = original

        assert np.array_equal(spectrum, 2 * contribution)

    def test_the_preallocation_is_not_mutated_by_the_fold(self):
        """`initial` is the example's own `spectrum`; damaging it would silently
        double-count on a second call."""
        subsystems = [_two_carbons(2 * np.pi * 0.1) for _ in range(3)]
        initial = np.zeros(ZEROFILL, dtype=complex)
        parfor(
            isotopomer_fid_1d_jgate,
            range(len(subsystems)),
            (subsystems, {}, PARAMETERS, {}, inadequate, WINDOW),
            serial=True,
            reduction=operator.add,
            initial=initial,
        )
        assert np.array_equal(initial, np.zeros(ZEROFILL, dtype=complex))


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError a minute into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(isotopomer_fid_1d_jgate).parameters)
        assert names == ['n', 'subsystems', 'bas', 'parameters', 'spin_system', 'sequence', 'window']

    def test_it_presents_the_same_call_shape_as_the_ungated_body(self):
        """The two are siblings; a reader must be able to swap one for the other."""
        assert list(inspect.signature(isotopomer_fid_1d_jgate).parameters) == list(
            inspect.signature(isotopomer_fid_1d).parameters
        )
