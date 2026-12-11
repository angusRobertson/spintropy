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

The last class runs the body unstubbed on a molecule of five spins. Each
isotopomer is the item of its own iteration, the answer is the one the same
statements give with no loop, and the item is left as it was.

Coverage: the transport and shape contract.
"""

from __future__ import annotations

import copy
import operator
import pickle

import numpy as np
import pytest
from numpy.fft import fft2, fftshift

from conftest import needs_a_pool
from spintropy import apodisation, basis, create, dilute, liquid, pansy_cosy, parfor
from spintropy.examples.nmr_liquids import isotopomer_dual_fid as module
from spintropy.examples.nmr_liquids.isotopomer_dual_fid import isotopomer_dual_fid
from spintropy.kernel.utilities import parallel


def _pair_algorithm(pair):
    """Stand-in for the real body: the same 2-tuple shape, without a simulation."""
    return pair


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
            {'formalism': 'sphten-liouv'},
            {'zerofill': [512, 512]},
            {'sys': {}},
            pansy_cosy,
            [['sqcos'], ['sqcos']],
        )
        assert parallel._refuse_unpicklable(isotopomer_dual_fid, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ({}, {}, {}, lambda spin_system, parameters: None, [])
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(isotopomer_dual_fid, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheTwoTransformsKeepTheirOwnShapes:
    """pansy_dual_ch.m's two transforms, where the two zerofill argument lists differ."""

    def test_the_two_spectra_take_the_shapes_the_m_declares(self, stubbed_kernel):
        """Unequal zerofill, which the only call site cannot supply."""
        parameters = {'zerofill': [8, 16]}
        spec_a, spec_b = isotopomer_dual_fid(
            {'sub': 0, 'comp': {}, 'inter': {}}, {}, parameters, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        assert spec_a.shape == (8, 8)
        assert spec_b.shape == (16, 8)

    def test_neither_spectrum_is_the_other_transposed(self, stubbed_kernel):
        """A swapped index order would give (16,8) and (8,8) -- also plausible."""
        parameters = {'zerofill': [8, 16]}
        spec_a, spec_b = isotopomer_dual_fid(
            {'sub': 0, 'comp': {}, 'inter': {}}, {}, parameters, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        assert spec_a.shape != spec_b.shape
        assert spec_b.shape[0] == parameters['zerofill'][1]
        assert spec_b.shape[1] == parameters['zerofill'][0]

    def test_each_spectrum_is_the_fftshifted_transform_of_its_own_field(self, stubbed_kernel):
        """Pins fftshift, and pins aa to spec_a rather than to spec_b."""
        parameters = {'zerofill': [8, 16]}
        spec_a, spec_b = isotopomer_dual_fid(
            {'sub': 0, 'comp': {}, 'inter': {}}, {}, parameters, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        apodised_aa = 2.0 * (np.arange(4.0).reshape(2, 2) + 1.0)
        apodised_ab = 2.0 * (np.arange(4.0).reshape(2, 2) + 10.0)
        assert np.array_equal(spec_a, fftshift(fft2(apodised_aa, s=(8, 8))))
        assert np.array_equal(spec_b, fftshift(fft2(apodised_ab, s=(16, 8))))

    def test_the_two_halves_are_never_combined(self, stubbed_kernel):
        """The States bodies fold two fields into one accumulator; this one does not."""
        parameters = {'zerofill': [8, 8]}
        spec_a, spec_b = isotopomer_dual_fid(
            {'sub': 0, 'comp': {}, 'inter': {}}, {}, parameters, {'parent': True}, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        assert not np.array_equal(spec_a, spec_b)
        assert np.array_equal(spec_a, fftshift(fft2(2.0 * (np.arange(4.0).reshape(2, 2) + 1.0), s=(8, 8))))


class TestTheMatlabIdiomsThatLookLikeDefects:
    """Preserved on purpose; "correcting" either one is a divergence."""

    def test_apodisation_receives_the_parent_spin_system(self, stubbed_kernel):
        """pansy_dual_ch.m passes spin_system, not the subsystem."""
        parent = {'parent': True}
        isotopomer_dual_fid(
            {'sub': 0, 'comp': {}, 'inter': {}}, {}, {'zerofill': [8, 8]}, parent, pansy_cosy, [['sqcos'], ['sqcos']]
        )
        calls = stubbed_kernel['apodisation']
        assert len(calls) == 2
        assert all(call[0] is parent for call in calls)
        assert stubbed_kernel['liquid'][0] != parent

    def test_both_receivers_get_the_same_window(self, stubbed_kernel):
        window = [['sqcos'], ['sqcos']]
        isotopomer_dual_fid(
            {'sub': 0, 'comp': {}, 'inter': {}}, {}, {'zerofill': [8, 8]}, {'parent': True}, pansy_cosy, window
        )
        assert [call[2] for call in stubbed_kernel['apodisation']] == [window, window]

    def test_the_sequence_and_medium_reach_liquid_unchanged(self, stubbed_kernel):
        isotopomer_dual_fid(
            {'sub': 0, 'comp': {}, 'inter': {}},
            {},
            {'zerofill': [8, 8]},
            {'parent': True},
            pansy_cosy,
            [['sqcos'], ['sqcos']],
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

        folded_a, folded_b = parfor(_pair_algorithm, pairs, (), serial=True, reduction=_pairwise_add, initial=initial)
        assert np.array_equal(folded_a, spec_a)
        assert np.array_equal(folded_b, spec_b)

    def test_operator_add_would_concatenate_instead_of_summing(self):
        """Guard on the divergence: this is why the reduction is a lambda.

        operator.add on a 2-tuple is tuple concatenation, so it returns a
        growing tuple of arrays rather than two summed spectra -- silently.
        """
        pairs = [(np.ones((2, 2)), np.ones((3, 2))) for _ in range(4)]
        initial = (np.zeros((2, 2)), np.zeros((3, 2)))
        wrong = parfor(_pair_algorithm, pairs, (), serial=True, reduction=operator.add, initial=initial)
        assert len(wrong) == 2 * len(pairs) + 2

    def test_the_preallocations_are_not_mutated_by_the_fold(self):
        """`initial` holds the example's own arrays; damaging them would
        silently double-count on a second call."""
        pairs = [(np.ones((3, 3), dtype=complex), np.ones((2, 3), dtype=complex)) for _ in range(4)]
        initial = (np.zeros((3, 3), dtype=complex), np.zeros((2, 3), dtype=complex))
        parfor(_pair_algorithm, pairs, (), serial=True, reduction=_pairwise_add, initial=initial)
        assert np.array_equal(initial[0], np.zeros((3, 3), dtype=complex))
        assert np.array_equal(initial[1], np.zeros((2, 3), dtype=complex))

    @needs_a_pool
    def test_both_paths_fold_to_the_same_pair(self):
        """Item-order folding, so the two paths agree exactly, not approximately."""
        pairs = [
            (np.full((4, 4), 1 / (n + 3), dtype=complex), np.full((2, 4), 1 / (n + 7), dtype=complex)) for n in range(6)
        ]
        initial = (np.zeros((4, 4), dtype=complex), np.zeros((2, 4), dtype=complex))
        serial = parfor(_pair_algorithm, pairs, (), serial=True, reduction=_pairwise_add, initial=initial)
        concurrent = parfor(_pair_algorithm, pairs, (), serial=False, reduction=_pairwise_add, initial=initial)
        assert np.array_equal(serial[0], concurrent[0])
        assert np.array_equal(serial[1], concurrent[1])


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError a minute into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(isotopomer_dual_fid).parameters)
        assert names == ['isotopomer', 'bas', 'parameters', 'spin_system', 'sequence', 'window']

    def test_it_returns_a_pair(self, stubbed_kernel):
        result = isotopomer_dual_fid(
            {'sub': 0, 'comp': {}, 'inter': {}},
            {},
            {'zerofill': [8, 8]},
            {'parent': True},
            pansy_cosy,
            [['sqcos'], ['sqcos']],
        )
        assert isinstance(result, tuple)
        assert len(result) == 2


# --------------------------------------------------------------------------
# Each isotopomer is its own item: the body takes one spin system, and leaves it as it was
# --------------------------------------------------------------------------

# An IK-1 basis, so that basis() builds its coupling and proximity graphs and writes them into the spin system
SMALL_BAS = {
    'formalism': 'sphten-liouv',
    'approximation': 'IK-1',
    'connectivity': 'scalar_couplings',
    'prox_level': 1,
    'inter_level': 3,
}

# Sequence parameters and apodisation window for the small molecule below
SMALL_PARAMETERS = {
    'sweep': [1800, 9000],
    'offset': [900, 4500],
    'npoints': [16, 16],
    'zerofill': [32, 32],
    'spins': ['1H', '13C'],
    'axis_units': 'ppm',
}
SMALL_WINDOW = [['sqcos'], ['sqcos']]


def _small_molecule():
    """Two protons and three carbons, each carbon coupled to a proton, and its three isotopomers of one carbon."""

    # The spin system; the first and third carbons are coupled by half a hertz
    sys = {
        'magnet': 11.7,
        'isotopes': ['1H', '1H', '13C', '13C', '13C'],
        'output': 'hush',
        'enable': ['greedy'],
        'tols': {'prox_cutoff': 4.0},
    }
    scalar = [[None] * 5 for _ in range(5)]
    scalar[0][1] = 7.0
    scalar[0][2] = 140.0
    scalar[0][3] = 4.0
    scalar[1][3] = 145.0
    scalar[1][4] = 6.0
    scalar[2][3] = 35.0
    scalar[2][4] = 0.5
    scalar[3][4] = 40.0
    inter = {
        'zeeman': {'scalar': [1.2, 3.4, 20.0, 45.0, 70.0]},
        'coupling': {'scalar': scalar},
        'coordinates': [[1.09, 0.0, 0.0], [-1.09, 1.54, 0.0], [0.0, 0.0, 0.0], [0.0, 1.54, 0.0], [0.0, 2.31, 1.33]],
    }

    # The parent and its isotopomers
    spin_system = create(sys, inter)
    return spin_system, dilute(spin_system, '13C')


def _everything_reachable(value, path='isotopomer', found=None):
    """The identity of every dictionary, list and value reachable from a spin system, by its path."""
    found = {} if found is None else found
    found[path] = id(value)
    if isinstance(value, dict):
        for key in value:
            _everything_reachable(value[key], f'{path}[{key!r}]', found)
    elif isinstance(value, list):
        for number, element in enumerate(value):
            _everything_reachable(element, f'{path}[{number}]', found)
    return found


def _straight_line(isotopomer, spin_system):
    """The statements of the .m loop body for one isotopomer, on a deep copy of it and with no loop."""
    subsystem = basis(copy.deepcopy(isotopomer), SMALL_BAS)
    fid = liquid(subsystem, pansy_cosy, SMALL_PARAMETERS, 'nmr')
    fid_aa = apodisation(spin_system, fid['aa'], SMALL_WINDOW)
    fid_ab = apodisation(spin_system, fid['ab'], SMALL_WINDOW)
    spec_a = np.fft.fftshift(np.fft.fft2(fid_aa, s=(SMALL_PARAMETERS['zerofill'][0], SMALL_PARAMETERS['zerofill'][0])))
    spec_b = np.fft.fftshift(np.fft.fft2(fid_ab, s=(SMALL_PARAMETERS['zerofill'][1], SMALL_PARAMETERS['zerofill'][0])))
    return spec_a, spec_b


def _pairwise_sum(acc, item):
    """The reduction of the dual-receiver loop."""
    return (acc[0] + item[0], acc[1] + item[1])


class TestTheIsotopomerIsTheItem:
    """The loop hands the body one isotopomer's spin system, which goes to the one worker that runs it."""

    def test_the_answer_is_the_straight_line_one_for_every_isotopomer(self):
        spin_system, subsystems = _small_molecule()
        assert len(subsystems) == 3
        for isotopomer in subsystems:
            out = isotopomer_dual_fid(isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, pansy_cosy, SMALL_WINDOW)
            expected = _straight_line(isotopomer, spin_system)
            assert np.any(expected[0] != 0) and np.any(expected[1] != 0)
            assert np.array_equal(out[0], expected[0])
            assert np.array_equal(out[1], expected[1])

    def test_the_body_leaves_its_isotopomer_as_it_was(self):
        """basis() writes the basis into the dictionary it is given, and its graphs and symmetry fields into two
        dictionaries inside that one. The body hands it copies of the three, so the caller's isotopomer has the
        same keys, the same objects and the same bytes afterwards, as a loop body's item must."""
        spin_system, subsystems = _small_molecule()
        isotopomer = subsystems[0]
        before = _everything_reachable(isotopomer)
        pickled_before = pickle.dumps(isotopomer)
        isotopomer_dual_fid(isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, pansy_cosy, SMALL_WINDOW)
        assert _everything_reachable(isotopomer) == before
        assert pickle.dumps(isotopomer) == pickled_before

    def test_basis_would_have_written_into_three_of_its_dictionaries(self):
        """Guard on the premise: handed the isotopomer itself, basis() adds the basis to it, the symmetry fields to
        its comp and the coupling graph to its inter, and replaces the proximity graph there. It writes nowhere
        else, so copies of those three dictionaries are enough."""
        _, subsystems = _small_molecule()
        isotopomer = subsystems[0]
        before = _everything_reachable(isotopomer)
        basis(isotopomer, SMALL_BAS)
        after = _everything_reachable(isotopomer)

        # What is new, and what was replaced
        added = {path for path in after if path not in before}
        replaced = {path for path in before if after[path] != before[path]}
        assert set(before) <= set(after)
        assert "isotopomer['bas']" in added
        assert {path for path in added if not path.startswith("isotopomer['bas']")} == {
            "isotopomer['comp']['sym_group']",
            "isotopomer['comp']['sym_spins']",
            "isotopomer['comp']['sym_a1g_only']",
            "isotopomer['inter']['conmatrix']",
        }
        assert replaced == {"isotopomer['inter']['proxmatrix']"}

    @needs_a_pool
    def test_the_pool_folds_to_the_serial_sum_and_the_isotopomers_stay_as_they_were(self):
        """Each isotopomer is pickled to the worker that runs it, and the fold is in item order on both paths.
        The two sums agree to rounding and not always to the bit: a worker computes on one thread and this
        process on as many as it has processors."""
        spin_system, subsystems = _small_molecule()
        broadcast = (SMALL_BAS, SMALL_PARAMETERS, spin_system, pansy_cosy, SMALL_WINDOW)
        pickled_before = [pickle.dumps(isotopomer) for isotopomer in subsystems]
        serial = parfor(
            isotopomer_dual_fid,
            subsystems,
            broadcast,
            serial=True,
            reduction=_pairwise_sum,
            initial=(np.zeros((32, 32), dtype=complex), np.zeros((32, 32), dtype=complex)),
        )
        concurrent = parfor(
            isotopomer_dual_fid,
            subsystems,
            broadcast,
            serial=False,
            reduction=_pairwise_sum,
            initial=(np.zeros((32, 32), dtype=complex), np.zeros((32, 32), dtype=complex)),
        )
        assert np.any(serial[0] != 0) and np.any(serial[1] != 0)
        np.testing.assert_allclose(concurrent[0], serial[0], rtol=0, atol=1e-9 * np.max(np.abs(serial[0])))
        np.testing.assert_allclose(concurrent[1], serial[1], rtol=0, atol=1e-9 * np.max(np.abs(serial[1])))
        assert [pickle.dumps(isotopomer) for isotopomer in subsystems] == pickled_before
