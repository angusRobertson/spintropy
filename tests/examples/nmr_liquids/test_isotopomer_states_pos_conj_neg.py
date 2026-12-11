"""Contract tests for examples/nmr_liquids/isotopomer_states_pos_conj_neg.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is that the body and
everything the seven call sites broadcast to it **survive the transport parfor
needs**.

The second is arithmetic, and it is tested here because the body is shared. One
function serves clip_hsqc_camphor, clip_hsqc_sucrose, ct_hsqc_strychnine,
ct_hsqc_sucrose, hsqc_cyprinol, hsqc_strychnine and hsqc_sucrose, so a slip in
it is a slip in seven spectra at once, and every slip available here is silent:
a transposed zerofill pairing, a conjugation on the wrong term, a sign flip in
the States combination, and apodisation handed the subsystem instead of the
parent spin_system all produce an array of exactly the right shape and dtype.
For those claims `liquid()` is stubbed out -- these examples are
minutes-to-hours tier and `liquid()` is tested at its own mirrored path.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the examples build pickles too, including the pulse-sequence
  handle, which is the one element that looks like it should not;
- F2 runs along axis 0 with zerofill[1] and F1 along axis 1 with zerofill[0],
  the crossed pairing hsqc_strychnine.m uses;
- the States signal is `f1_pos + conj(f1_neg)` -- conjugation on the neg term
  only, and a plus, as in hsqc_strychnine.m;
- apodisation receives the PARENT spin_system, not the subsystem, as in
  hsqc_strychnine.m, and the same window for both terms;
- the call site's reduction is the mirror of the .m preallocation, and folds
  in item order, so the two paths give the same sum.

The last class runs the body unstubbed on a molecule of five spins. Each
isotopomer is the item of its own iteration, the answer is the one the same
statements give with no loop, and the item is left as it was.

Coverage: the transport and arithmetic contract.
"""

from __future__ import annotations

import copy
import inspect
import operator
import pickle

import numpy as np
import pytest
from numpy.fft import fft, fftshift

from conftest import needs_a_pool
from spintropy import apodisation, basis, create, dilute, hsqc, liquid, parfor
from spintropy.examples.nmr_liquids import isotopomer_states_pos_conj_neg as body_module
from spintropy.examples.nmr_liquids.isotopomer_states_pos_conj_neg import isotopomer_states_pos_conj_neg
from spintropy.kernel.utilities import parallel

# Deliberately not square, and not equal to each other: a transposed zerofill
# pairing is invisible at the 512x512 every real call site uses.
ZEROFILL = [8, 4]

# Deliberately not square either, so an axis swap upstream of the transforms
# cannot survive by accident.
RAW_SHAPE = (3, 2)


def _raw(seed):
    """A distinct, fully complex fid term. Nothing here is real or symmetric."""
    n = RAW_SHAPE[0] * RAW_SHAPE[1]
    ramp = np.arange(n, dtype=float) + seed
    return (ramp + 1j * (2.0 * ramp + seed * seed)).reshape(RAW_SHAPE)


POS_RAW = _raw(1)
NEG_RAW = _raw(7)


class _Recorder:
    """Stubs for the three spintropy calls the body makes, and their log."""

    def __init__(self):
        self.apodisation_calls = []
        self.liquid_calls = []
        self.basis_calls = []

    def basis(self, subsystem, bas):
        self.basis_calls.append((subsystem, bas))
        return {'tag': 'subsystem-of-' + subsystem['tag'], 'bas': bas}

    def liquid(self, subsystem, sequence, parameters, mode):
        self.liquid_calls.append((subsystem, sequence, parameters, mode))
        return {'pos': POS_RAW.copy(), 'neg': NEG_RAW.copy()}

    def apodisation(self, spin_system, fid, window):
        self.apodisation_calls.append((spin_system, fid, window))
        # Not the identity: a body that skips apodisation must fail.
        return fid * (3.0 - 1j)


@pytest.fixture
def stubbed(monkeypatch):
    """Replace basis/liquid/apodisation in the body's own namespace."""
    recorder = _Recorder()
    monkeypatch.setattr(body_module, 'basis', recorder.basis)
    monkeypatch.setattr(body_module, 'liquid', recorder.liquid)
    monkeypatch.setattr(body_module, 'apodisation', recorder.apodisation)
    return recorder


PARENT = {'tag': 'parent'}
ISOTOPOMER = {'tag': 'iso0', 'comp': {'isotopes': ['1H', '13C']}, 'inter': {'proxmatrix': 'graph'}}
PARAMETERS = {'zerofill': ZEROFILL}
WINDOW = [['sqcos'], ['sqcos']]


def _run(window=WINDOW):
    return isotopomer_states_pos_conj_neg(ISOTOPOMER, {'formalism': 'sphten-liouv'}, PARAMETERS, PARENT, hsqc, window)


def _apodised(raw):
    return raw * (3.0 - 1j)


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(isotopomer_states_pos_conj_neg)) is isotopomer_states_pos_conj_neg

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert isotopomer_states_pos_conj_neg.__qualname__ == 'isotopomer_states_pos_conj_neg'
        assert isotopomer_states_pos_conj_neg.__closure__ is None

    def test_the_pulse_sequence_handle_pickles(self):
        """The one broadcast element that looks like it should not.

        The .m already passes @hsqc as an argument to liquid(), so
        lifting it into the broadcast is faithful -- but only because a
        spintropy function is importable and pickles by qualified name.
        """
        assert pickle.loads(pickle.dumps(hsqc)) is hsqc

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple hsqc_strychnine.py hands parfor, minus the heavy parts."""
        broadcast: tuple = (
            {'formalism': 'sphten-liouv'},
            {'zerofill': [512, 512]},
            {'sys': {}},
            hsqc,
            [['sqcos'], ['sqcos']],
        )
        assert parallel._refuse_unpicklable(isotopomer_states_pos_conj_neg, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ({}, {}, {}, lambda spin_system, parameters: None, [])
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(isotopomer_states_pos_conj_neg, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheTransformPairing:
    """F2 along axis 0 with zerofill[1]; F1 along axis 1 with zerofill[0]."""

    def test_the_output_shape_is_zerofill_reversed(self, stubbed):
        """(zerofill[1], zerofill[0]) -- the shape the .m preallocates."""
        assert _run().shape == (ZEROFILL[1], ZEROFILL[0])

    def test_swapping_the_two_zerofill_lengths_would_be_caught(self, stubbed):
        """zerofill[0] on axis 0 and zerofill[1] on axis 1 gives (8, 4) here.

        It gives (512, 512) at every real call site, where nothing would catch
        it -- which is why this test uses a non-square zerofill.
        """
        f1_pos = fftshift(fft(_apodised(POS_RAW), ZEROFILL[0], axis=0), axes=0)
        f1_neg = fftshift(fft(_apodised(NEG_RAW), ZEROFILL[0], axis=0), axes=0)
        wrong = fftshift(fft(f1_pos + np.conj(f1_neg), ZEROFILL[1], axis=1), axes=1)
        assert wrong.shape == (ZEROFILL[0], ZEROFILL[1])
        assert _run().shape != wrong.shape

    def test_the_result_matches_the_transliteration_exactly(self, stubbed):
        """The whole body, written out again, straight from hsqc_strychnine.m's parfor body."""
        f1_pos = fftshift(fft(_apodised(POS_RAW), ZEROFILL[1], axis=0), axes=0)
        f1_neg = fftshift(fft(_apodised(NEG_RAW), ZEROFILL[1], axis=0), axes=0)
        expected = fftshift(fft(f1_pos + np.conj(f1_neg), ZEROFILL[0], axis=1), axes=1)
        assert np.array_equal(_run(), expected)

    def test_doing_f1_before_f2_would_be_caught(self, stubbed):
        """The sharpest silent failure available here.

        Transforming F1 first, combining, then transforming F2 keeps every
        length on its own axis, so the result is (4, 8) exactly as the correct
        order is -- at a square zerofill it is (512, 512) either way. Only the
        numbers differ, because conj() does not commute with an fft.
        """
        f1_pos = fftshift(fft(_apodised(POS_RAW), ZEROFILL[0], axis=1), axes=1)
        f1_neg = fftshift(fft(_apodised(NEG_RAW), ZEROFILL[0], axis=1), axes=1)
        wrong = fftshift(fft(f1_pos + np.conj(f1_neg), ZEROFILL[1], axis=0), axes=0)
        assert wrong.shape == _run().shape
        assert not np.allclose(_run(), wrong)

    def test_the_transforms_are_not_a_single_fft2(self, stubbed):
        """isotopomer_fid's fft2 form has nowhere to put the conj, and differs."""
        pair = np.fft.fft2(_apodised(POS_RAW) + np.conj(_apodised(NEG_RAW)), s=(ZEROFILL[1], ZEROFILL[0]))
        assert not np.allclose(_run(), np.fft.fftshift(pair))


class TestTheStatesCombination:
    """`f1_pos + conj(f1_neg)`: conjugation on the neg term only, and a plus."""

    def _f1(self):
        f1_pos = fftshift(fft(_apodised(POS_RAW), ZEROFILL[1], axis=0), axes=0)
        f1_neg = fftshift(fft(_apodised(NEG_RAW), ZEROFILL[1], axis=0), axes=0)
        return f1_pos, f1_neg

    def test_conjugating_the_pos_term_instead_would_be_caught(self, stubbed):
        f1_pos, f1_neg = self._f1()
        wrong = fftshift(fft(np.conj(f1_pos) + f1_neg, ZEROFILL[0], axis=1), axes=1)
        assert not np.allclose(_run(), wrong)

    def test_a_minus_instead_of_a_plus_would_be_caught(self, stubbed):
        """The sign that would make a merge with the hoesy body a shipping F1 mirror."""
        f1_pos, f1_neg = self._f1()
        wrong = fftshift(fft(f1_pos - np.conj(f1_neg), ZEROFILL[0], axis=1), axes=1)
        assert not np.allclose(_run(), wrong)

    def test_dropping_the_conjugation_would_be_caught(self, stubbed):
        f1_pos, f1_neg = self._f1()
        wrong = fftshift(fft(f1_pos + f1_neg, ZEROFILL[0], axis=1), axes=1)
        assert not np.allclose(_run(), wrong)

    def test_the_hoesy_style_real_recombination_would_be_caught(self, stubbed):
        """`real(a) - 1i*real(b)` is why isotopomer_states_cos_minus_sin is split
        out rather than merged into this body."""
        f1_pos, f1_neg = self._f1()
        wrong = fftshift(fft(np.real(f1_pos) - 1j * np.real(f1_neg), ZEROFILL[0], axis=1), axes=1)
        assert not np.allclose(_run(), wrong)


class TestApodisationGetsTheParentSpinSystem:
    """hsqc_strychnine.m's apodisation call -- a MATLAB idiom that must not be 'corrected'."""

    def test_both_terms_are_apodised_with_the_parent(self, stubbed):
        _run()
        assert len(stubbed.apodisation_calls) == 2
        for spin_system, _, _ in stubbed.apodisation_calls:
            assert spin_system is PARENT

    def test_the_subsystem_is_never_what_apodisation_sees(self, stubbed):
        """The plausible 'fix', and the one this test exists to refuse."""
        _run()
        subsystem = stubbed.liquid_calls[0][0]
        assert subsystem['tag'] == 'subsystem-of-iso0'
        for spin_system, _, _ in stubbed.apodisation_calls:
            assert spin_system is not subsystem

    def test_the_pos_and_neg_terms_get_the_same_window(self, stubbed):
        _run()
        assert [call[2] for call in stubbed.apodisation_calls] == [WINDOW, WINDOW]

    def test_the_window_reaches_apodisation_unchanged(self, stubbed):
        """Four call sites pass sqcos and three pass cos; the body must not
        assume either."""
        _run(window=[['cos'], ['cos']])
        assert [call[2] for call in stubbed.apodisation_calls] == [[['cos'], ['cos']]] * 2

    def test_the_terms_are_apodised_before_the_transform(self, stubbed):
        _run()
        assert np.array_equal(stubbed.apodisation_calls[0][1], POS_RAW)
        assert np.array_equal(stubbed.apodisation_calls[1][1], NEG_RAW)


class TestTheBroadcastReachesTheRightCallees:
    """A wrong isotopomer or a dropped sequence handle is a wrong spectrum."""

    def test_the_isotopomer_is_what_gets_a_basis(self, stubbed):
        _run()
        assert len(stubbed.basis_calls) == 1
        assert stubbed.basis_calls[0][0] == ISOTOPOMER

    def test_basis_gets_dictionaries_of_its_own(self, stubbed):
        """basis() writes into the dictionary it is given and into its comp and inter. The body hands it copies of
        those three, holding the caller's own values, so the item is left as it was."""
        _run()
        passed = stubbed.basis_calls[0][0]
        assert passed is not ISOTOPOMER
        assert passed['comp'] is not ISOTOPOMER['comp']
        assert passed['inter'] is not ISOTOPOMER['inter']
        assert passed['tag'] is ISOTOPOMER['tag']
        assert passed['comp']['isotopes'] is ISOTOPOMER['comp']['isotopes']
        assert passed['inter']['proxmatrix'] is ISOTOPOMER['inter']['proxmatrix']

    def test_the_sequence_handle_reaches_liquid(self, stubbed):
        _run()
        subsystem, sequence, parameters, mode = stubbed.liquid_calls[0]
        assert sequence is hsqc
        assert parameters is PARAMETERS
        assert mode == 'nmr'


def _spectrum_algorithm(block):
    """Stand-in for the real body: the same shape, without a simulation."""
    return block


class TestTheCallSiteReduction:
    """`reduction=operator.add, initial=spectrum` mirrors the .m accumulation."""

    def test_the_fold_reproduces_the_serial_accumulation(self):
        blocks = [np.full((4, 4), n + 1, dtype=complex) for n in range(5)]
        initial = np.zeros((4, 4), dtype=complex)

        spectrum = initial
        for block in blocks:
            spectrum = spectrum + block

        folded = parfor(_spectrum_algorithm, blocks, (), serial=True, reduction=operator.add, initial=initial)
        assert np.array_equal(folded, spectrum)

    def test_the_preallocation_is_not_mutated_by_the_fold(self):
        """`initial` is the example's own `spectrum` array; damaging it would
        silently double-count on a second call."""
        blocks = [np.ones((3, 3), dtype=complex) for _ in range(4)]
        initial = np.zeros((3, 3), dtype=complex)
        parfor(_spectrum_algorithm, blocks, (), serial=True, reduction=operator.add, initial=initial)
        assert np.array_equal(initial, np.zeros((3, 3), dtype=complex))

    @needs_a_pool
    def test_both_paths_fold_to_the_same_array(self):
        """Item-order folding, so the two paths agree exactly, not approximately."""
        blocks = [np.full((4, 4), 1 / (n + 3), dtype=complex) for n in range(6)]
        initial = np.zeros((4, 4), dtype=complex)
        serial = parfor(_spectrum_algorithm, blocks, (), serial=True, reduction=operator.add, initial=initial)
        concurrent = parfor(_spectrum_algorithm, blocks, (), serial=False, reduction=operator.add, initial=initial)
        assert np.array_equal(serial, concurrent)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError a minute into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(isotopomer_states_pos_conj_neg).parameters)
        assert names == ['isotopomer', 'bas', 'parameters', 'spin_system', 'sequence', 'window']

    def test_it_matches_the_pilot_body_argument_for_argument(self):
        """Both bodies are called the same way; a divergence would be a trap."""
        from spintropy.examples.nmr_liquids.isotopomer_fid import isotopomer_fid

        assert list(inspect.signature(isotopomer_states_pos_conj_neg).parameters) == list(
            inspect.signature(isotopomer_fid).parameters
        )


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
    'J': 140,
    'sweep': [6000, 2000],
    'offset': [5500, 1000],
    'npoints': [16, 16],
    'zerofill': [32, 32],
    'spins': ['13C', '1H'],
    'decouple_f1': ['1H'],
    'decouple_f2': ['13C'],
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
    fid = liquid(subsystem, hsqc, SMALL_PARAMETERS, 'nmr')
    fid_pos = apodisation(spin_system, fid['pos'], SMALL_WINDOW)
    fid_neg = apodisation(spin_system, fid['neg'], SMALL_WINDOW)
    f1_pos = np.fft.fftshift(np.fft.fft(fid_pos, SMALL_PARAMETERS['zerofill'][1], axis=0), axes=0)
    f1_neg = np.fft.fftshift(np.fft.fft(fid_neg, SMALL_PARAMETERS['zerofill'][1], axis=0), axes=0)
    return np.fft.fftshift(np.fft.fft(f1_pos + np.conj(f1_neg), SMALL_PARAMETERS['zerofill'][0], axis=1), axes=1)


class TestTheIsotopomerIsTheItem:
    """The loop hands the body one isotopomer's spin system, which goes to the one worker that runs it."""

    def test_the_answer_is_the_straight_line_one_for_every_isotopomer(self):
        spin_system, subsystems = _small_molecule()
        assert len(subsystems) == 3
        for isotopomer in subsystems:
            out = isotopomer_states_pos_conj_neg(
                isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, hsqc, SMALL_WINDOW
            )
            expected = _straight_line(isotopomer, spin_system)
            assert np.any(expected != 0)
            assert np.array_equal(out, expected)

    def test_the_body_leaves_its_isotopomer_as_it_was(self):
        """basis() writes the basis into the dictionary it is given, and its graphs and symmetry fields into two
        dictionaries inside that one. The body hands it copies of the three, so the caller's isotopomer has the
        same keys, the same objects and the same bytes afterwards, as a loop body's item must."""
        spin_system, subsystems = _small_molecule()
        isotopomer = subsystems[0]
        before = _everything_reachable(isotopomer)
        pickled_before = pickle.dumps(isotopomer)
        isotopomer_states_pos_conj_neg(isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, hsqc, SMALL_WINDOW)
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
        broadcast = (SMALL_BAS, SMALL_PARAMETERS, spin_system, hsqc, SMALL_WINDOW)
        pickled_before = [pickle.dumps(isotopomer) for isotopomer in subsystems]
        serial = parfor(
            isotopomer_states_pos_conj_neg,
            subsystems,
            broadcast,
            serial=True,
            reduction=operator.add,
            initial=np.zeros((32, 32), dtype=complex),
        )
        concurrent = parfor(
            isotopomer_states_pos_conj_neg,
            subsystems,
            broadcast,
            serial=False,
            reduction=operator.add,
            initial=np.zeros((32, 32), dtype=complex),
        )
        assert np.any(serial != 0)
        np.testing.assert_allclose(concurrent, serial, rtol=0, atol=1e-9 * np.max(np.abs(serial)))
        assert [pickle.dumps(isotopomer) for isotopomer in subsystems] == pickled_before
