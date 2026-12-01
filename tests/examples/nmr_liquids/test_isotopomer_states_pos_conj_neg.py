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
`liquid()` is stubbed out -- these examples are minutes-to-hours tier and
`liquid()` is tested at its own mirrored path.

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

Coverage: the transport and arithmetic contract.
"""

from __future__ import annotations

import inspect
import operator
import pickle

import numpy as np
import pytest
from numpy.fft import fft, fftshift

from conftest import needs_a_pool
from spintropy import hsqc, parfor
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
SUBSYSTEMS = [{'tag': 'iso0'}, {'tag': 'iso1'}]
PARAMETERS = {'zerofill': ZEROFILL}
WINDOW = [['sqcos'], ['sqcos']]


def _run(window=WINDOW, n=0):
    return isotopomer_states_pos_conj_neg(
        n, SUBSYSTEMS, {'formalism': 'sphten-liouv'}, PARAMETERS, PARENT, hsqc, window
    )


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
            [{'a': 1}],
            {'formalism': 'sphten-liouv'},
            {'zerofill': [512, 512]},
            {'sys': {}},
            hsqc,
            [['sqcos'], ['sqcos']],
        )
        assert parallel._refuse_unpicklable(isotopomer_states_pos_conj_neg, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ([{'a': 1}], {}, {}, {}, lambda spin_system, parameters: None, [])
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
    """A wrong item index or a dropped sequence handle is a wrong spectrum."""

    def test_the_item_indexes_the_subsystem_list(self, stubbed):
        _run(n=1)
        assert stubbed.basis_calls[0][0] is SUBSYSTEMS[1]

    def test_the_sequence_handle_reaches_liquid(self, stubbed):
        _run()
        subsystem, sequence, parameters, mode = stubbed.liquid_calls[0]
        assert sequence is hsqc
        assert parameters is PARAMETERS
        assert mode == 'nmr'


def _spectrum_algorithm(n, blocks):
    """Stand-in for the real body: the same shape, without a simulation."""
    return blocks[n]


class TestTheCallSiteReduction:
    """`reduction=operator.add, initial=spectrum` mirrors the .m accumulation."""

    def test_the_fold_reproduces_the_serial_accumulation(self):
        blocks = [np.full((4, 4), n + 1, dtype=complex) for n in range(5)]
        initial = np.zeros((4, 4), dtype=complex)

        spectrum = initial
        for block in blocks:
            spectrum = spectrum + block

        folded = parfor(
            _spectrum_algorithm, range(len(blocks)), (blocks,), serial=True, reduction=operator.add, initial=initial
        )
        assert np.array_equal(folded, spectrum)

    def test_the_preallocation_is_not_mutated_by_the_fold(self):
        """`initial` is the example's own `spectrum` array; damaging it would
        silently double-count on a second call."""
        blocks = [np.ones((3, 3), dtype=complex) for _ in range(4)]
        initial = np.zeros((3, 3), dtype=complex)
        parfor(_spectrum_algorithm, range(len(blocks)), (blocks,), serial=True, reduction=operator.add, initial=initial)
        assert np.array_equal(initial, np.zeros((3, 3), dtype=complex))

    @needs_a_pool
    def test_both_paths_fold_to_the_same_array(self):
        """Item-order folding, so the two paths agree exactly, not approximately."""
        blocks = [np.full((4, 4), 1 / (n + 3), dtype=complex) for n in range(6)]
        initial = np.zeros((4, 4), dtype=complex)
        serial = parfor(
            _spectrum_algorithm, range(len(blocks)), (blocks,), serial=True, reduction=operator.add, initial=initial
        )
        concurrent = parfor(
            _spectrum_algorithm, range(len(blocks)), (blocks,), serial=False, reduction=operator.add, initial=initial
        )
        assert np.array_equal(serial, concurrent)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError a minute into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(isotopomer_states_pos_conj_neg).parameters)
        assert names == ['n', 'subsystems', 'bas', 'parameters', 'spin_system', 'sequence', 'window']

    def test_it_matches_the_pilot_body_argument_for_argument(self):
        """Both bodies are called the same way; a divergence would be a trap."""
        from spintropy.examples.nmr_liquids.isotopomer_fid import isotopomer_fid

        assert list(inspect.signature(isotopomer_states_pos_conj_neg).parameters) == list(
            inspect.signature(isotopomer_fid).parameters
        )
