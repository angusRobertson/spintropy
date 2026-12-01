"""Contract tests for examples/nmr_liquids/isotopomer_dual_fid.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first thing asserted is not what the body computes --
`liquid()` is tested elsewhere, and running it here would cost minutes -- but
that the body and everything the call site broadcasts to it **survive the
transport parfor needs**.

The second thing asserted is the arithmetic that the corpus cannot see. This
body is the dual-receiver one: two detector fields, two accumulators of
different declared shapes, and two `fft2` calls whose zerofill arguments are
deliberately asymmetric in `pansy_dual_ch.m`. At the only call site both
zerofill entries are 512, so a transposed or swapped index order would run
clean and produce a plausible picture. The shape claims are therefore driven
here with an unequal zerofill, against stub kernel calls.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, including the pulse-sequence
  handle, which is the one element that looks like it should not;
- `fid.aa` is transformed with `(zerofill[0], zerofill[0])` and `fid.ab` with
  `(zerofill[1], zerofill[0])`, and the two are never combined;
- `apodisation` is handed the PARENT spin_system, not the subsystem;
- the call site's pairwise reduction reproduces the serial accumulation, and
  `operator.add` in its place provably does not.

Coverage: the transport and shape contract.
"""

from __future__ import annotations

import operator
import pickle

import numpy as np
import pytest
from numpy.fft import fft2, fftshift

from conftest import needs_a_pool
from spintropy import pansy_cosy, parfor
from spintropy.examples.nmr_liquids import isotopomer_dual_fid as module
from spintropy.examples.nmr_liquids.isotopomer_dual_fid import isotopomer_dual_fid
from spintropy.kernel.utilities import parallel


def _pair_algorithm(n, pairs):
    """Stand-in for the real body: the same 2-tuple shape, without a simulation."""
    return pairs[n]


def _pairwise_add(acc, item):
    """The call site's reduction, as a picklable module-level twin."""
    return (acc[0] + item[0], acc[1] + item[1])


@pytest.fixture
def stubbed_kernel(monkeypatch):
    """Drive the body without a simulation, recording what it hands each call.

    `basis`, `liquid` and `apodisation` are bound into the body's module at
    import time, so patching the module attribute is what the body sees.
    """

    seen: dict = {'apodisation': []}

    def fake_basis(subsystem, bas):
        return ('basis-of', subsystem, bas)

    def fake_liquid(subsystem, sequence, parameters, medium):
        seen['liquid'] = (subsystem, sequence, parameters, medium)
        return {'aa': np.arange(4.0).reshape(2, 2) + 1.0, 'ab': np.arange(4.0).reshape(2, 2) + 10.0}

    def fake_apodisation(spin_system, fid, window):
        seen['apodisation'].append((spin_system, fid, window))
        return 2.0 * fid

    monkeypatch.setattr(module, 'basis', fake_basis)
    monkeypatch.setattr(module, 'liquid', fake_liquid)
    monkeypatch.setattr(module, 'apodisation', fake_apodisation)
    return seen


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(isotopomer_dual_fid)) is isotopomer_dual_fid

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert isotopomer_dual_fid.__qualname__ == 'isotopomer_dual_fid'
        assert isotopomer_dual_fid.__closure__ is None

    def test_the_pulse_sequence_handle_pickles(self):
        """The one broadcast element that looks like it should not.

        The .m already passes @pansy_cosy as an argument to liquid(),
        so lifting it into the broadcast is faithful -- but only because a
        spintropy function is importable and pickles by qualified name.
        """
        assert pickle.loads(pickle.dumps(pansy_cosy)) is pansy_cosy

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple pansy_dual_ch.py hands parfor, minus the heavy parts."""
        broadcast: tuple = (
            [{'a': 1}],
            {'formalism': 'sphten-liouv'},
            {'zerofill': [512, 512]},
            {'sys': {}},
            pansy_cosy,
            [['sqcos'], ['sqcos']],
        )
        assert parallel._refuse_unpicklable(isotopomer_dual_fid, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ([{'a': 1}], {}, {}, {}, lambda spin_system, parameters: None, [])
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(isotopomer_dual_fid, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheTwoTransformsKeepTheirOwnShapes:
    """pansy_dual_ch.m's two transforms, where the two zerofill argument lists differ."""

    def test_the_two_spectra_take_the_shapes_the_m_declares(self, stubbed_kernel):
        """Unequal zerofill, which the only call site cannot supply."""
        parameters = {'zerofill': [8, 16]}
        spec_a, spec_b = isotopomer_dual_fid(
            0, [{'sub': 0}], {}, parameters, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        assert spec_a.shape == (8, 8)
        assert spec_b.shape == (16, 8)

    def test_neither_spectrum_is_the_other_transposed(self, stubbed_kernel):
        """A swapped index order would give (16,8) and (8,8) -- also plausible."""
        parameters = {'zerofill': [8, 16]}
        spec_a, spec_b = isotopomer_dual_fid(
            0, [{'sub': 0}], {}, parameters, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        assert spec_a.shape != spec_b.shape
        assert spec_b.shape[0] == parameters['zerofill'][1]
        assert spec_b.shape[1] == parameters['zerofill'][0]

    def test_each_spectrum_is_the_fftshifted_transform_of_its_own_field(self, stubbed_kernel):
        """Pins fftshift, and pins aa to spec_a rather than to spec_b."""
        parameters = {'zerofill': [8, 16]}
        spec_a, spec_b = isotopomer_dual_fid(
            0, [{'sub': 0}], {}, parameters, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        apodised_aa = 2.0 * (np.arange(4.0).reshape(2, 2) + 1.0)
        apodised_ab = 2.0 * (np.arange(4.0).reshape(2, 2) + 10.0)
        assert np.array_equal(spec_a, fftshift(fft2(apodised_aa, s=(8, 8))))
        assert np.array_equal(spec_b, fftshift(fft2(apodised_ab, s=(16, 8))))

    def test_the_two_halves_are_never_combined(self, stubbed_kernel):
        """The States bodies fold two fields into one accumulator; this one does not."""
        parameters = {'zerofill': [8, 8]}
        spec_a, spec_b = isotopomer_dual_fid(
            0, [{'sub': 0}], {}, parameters, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        assert not np.array_equal(spec_a, spec_b)
        assert np.array_equal(spec_a, fftshift(fft2(2.0 * (np.arange(4.0).reshape(2, 2) + 1.0), s=(8, 8))))


class TestTheMatlabIdiomsThatLookLikeDefects:
    """Preserved on purpose; "correcting" either one is a divergence."""

    def test_apodisation_receives_the_parent_spin_system(self, stubbed_kernel):
        """pansy_dual_ch.m passes spin_system, not the subsystem."""
        parent = {'parent': True}
        isotopomer_dual_fid(0, [{'sub': 0}], {}, {'zerofill': [8, 8]}, parent, pansy_cosy, [['sqcos'], ['sqcos']])
        calls = stubbed_kernel['apodisation']
        assert len(calls) == 2
        assert all(call[0] is parent for call in calls)
        assert stubbed_kernel['liquid'][0] != parent

    def test_both_receivers_get_the_same_window(self, stubbed_kernel):
        window = [['sqcos'], ['sqcos']]
        isotopomer_dual_fid(0, [{'sub': 0}], {}, {'zerofill': [8, 8]}, {'parent': True}, pansy_cosy, window)
        assert [call[2] for call in stubbed_kernel['apodisation']] == [window, window]

    def test_the_sequence_and_medium_reach_liquid_unchanged(self, stubbed_kernel):
        isotopomer_dual_fid(
            0, [{'sub': 0}], {}, {'zerofill': [8, 8]}, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        _, sequence, _, medium = stubbed_kernel['liquid']
        assert sequence is pansy_cosy
        assert medium == 'nmr'


class TestTheCallSiteReduction:
    """The pairwise fold mirrors the .m's two reduction variables."""

    def test_the_fold_reproduces_the_serial_accumulation(self):
        pairs = [(np.full((4, 4), n + 1, dtype=complex), np.full((2, 4), n + 100, dtype=complex)) for n in range(5)]
        initial = (np.zeros((4, 4), dtype=complex), np.zeros((2, 4), dtype=complex))

        spec_a, spec_b = initial
        for block_a, block_b in pairs:
            spec_a = spec_a + block_a
            spec_b = spec_b + block_b

        folded_a, folded_b = parfor(
            _pair_algorithm, range(len(pairs)), (pairs,), serial=True, reduction=_pairwise_add, initial=initial
        )
        assert np.array_equal(folded_a, spec_a)
        assert np.array_equal(folded_b, spec_b)

    def test_operator_add_would_concatenate_instead_of_summing(self):
        """Guard on the divergence: this is why the reduction is a lambda.

        operator.add on a 2-tuple is tuple concatenation, so it returns a
        growing tuple of arrays rather than two summed spectra -- silently.
        """
        pairs = [(np.ones((2, 2)), np.ones((3, 2))) for _ in range(4)]
        initial = (np.zeros((2, 2)), np.zeros((3, 2)))
        wrong = parfor(
            _pair_algorithm, range(len(pairs)), (pairs,), serial=True, reduction=operator.add, initial=initial
        )
        assert len(wrong) == 2 * len(pairs) + 2

    def test_the_preallocations_are_not_mutated_by_the_fold(self):
        """`initial` holds the example's own arrays; damaging them would
        silently double-count on a second call."""
        pairs = [(np.ones((3, 3), dtype=complex), np.ones((2, 3), dtype=complex)) for _ in range(4)]
        initial = (np.zeros((3, 3), dtype=complex), np.zeros((2, 3), dtype=complex))
        parfor(_pair_algorithm, range(len(pairs)), (pairs,), serial=True, reduction=_pairwise_add, initial=initial)
        assert np.array_equal(initial[0], np.zeros((3, 3), dtype=complex))
        assert np.array_equal(initial[1], np.zeros((2, 3), dtype=complex))

    @needs_a_pool
    def test_both_paths_fold_to_the_same_pair(self):
        """Item-order folding, so the two paths agree exactly, not approximately."""
        pairs = [
            (np.full((4, 4), 1 / (n + 3), dtype=complex), np.full((2, 4), 1 / (n + 7), dtype=complex)) for n in range(6)
        ]
        initial = (np.zeros((4, 4), dtype=complex), np.zeros((2, 4), dtype=complex))
        serial = parfor(
            _pair_algorithm, range(len(pairs)), (pairs,), serial=True, reduction=_pairwise_add, initial=initial
        )
        concurrent = parfor(
            _pair_algorithm, range(len(pairs)), (pairs,), serial=False, reduction=_pairwise_add, initial=initial
        )
        assert np.array_equal(serial[0], concurrent[0])
        assert np.array_equal(serial[1], concurrent[1])


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError a minute into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(isotopomer_dual_fid).parameters)
        assert names == ['n', 'subsystems', 'bas', 'parameters', 'spin_system', 'sequence', 'window']

    def test_it_returns_a_pair(self, stubbed_kernel):
        result = isotopomer_dual_fid(
            0, [{'sub': 0}], {}, {'zerofill': [8, 8]}, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        assert isinstance(result, tuple)
        assert len(result) == 2
