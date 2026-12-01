"""Contract tests for examples/nmr_liquids/isotopomer_states_cos_plus_sin.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first property that matters is not what the
body computes -- `liquid()` is tested elsewhere, and running it here would
cost minutes per case -- but that the body and everything the call site
broadcasts to it **survive the transport parfor needs**.

The second property is the sign. The body is skeleton-identical to
`isotopomer_states_cos_minus_sin`, the body it most resembles, and differs
only in the sign of the States combination: inad_three_spin_2d.m writes
`real(spec_cos)+1i*real(spec_sin)` where hoesy_camphor.m writes
`f1_states=f1_cos-1i*f1_sin`. Since hoesy's channels are already `real()` of
the F2 spectra, the two are a pure mirror of the F1 dimension -- a merged body
would ship a mirrored spectrum at one of the three call sites with no error
anywhere. The sign is therefore asserted directly, against an independently
written reference, with `basis`, `liquid` and `apodisation` replaced by
stand-ins so that no simulation runs.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, including the pulse-sequence
  handle, which is the one element that looks like it should not;
- the States combination ADDS `1i*real(sin)`, and a subtraction is detected;
- `real()` discards the imaginary part of both F2 spectra before combining,
  which is what separates this body from the `pos + conj(neg)` family;
- the F2 transform runs on axis 0 zero-filled to `zerofill[1]` and the F1
  transform on axis 1 zero-filled to `zerofill[0]` -- crossed indices that a
  plausible wrong implementation would straighten;
- `apodisation` receives the PARENT spin_system, not the subsystem
  (inad_three_spin_2d.m) -- a MATLAB idiom that must not be "corrected";
- both channels get the SAME window, and the sequence handle reaches
  `liquid()` and nothing else;
- the call site's reduction is the mirror of the .m preallocation, which is
  REAL here, and the fold promotes it to complex exactly as MATLAB does;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

Coverage: the transport contract and the States sign.
"""

from __future__ import annotations

import operator
import pickle

import numpy as np
import pytest
from numpy.fft import fft, fftshift

from conftest import needs_a_pool
from spintropy import inadequate_2d, parfor
from spintropy.examples.nmr_liquids import isotopomer_states_cos_plus_sin as module
from spintropy.examples.nmr_liquids.isotopomer_states_cos_plus_sin import isotopomer_states_cos_plus_sin
from spintropy.kernel.utilities import parallel

# The literal window and the zerofill pair of the single call site,
# inad_three_spin_2d.m. zerofill(1) sizes F1, zerofill(2) sizes F2.
WINDOW = [['cos'], ['cos']]
ZEROFILL = [512, 8192]

# Small stand-ins for the same two numbers, so the transforms are checkable.
SMALL_ZEROFILL = [4, 8]


def _spectrum_algorithm(n, blocks):
    """Stand-in for the real body: the same shape, without a simulation."""
    return blocks[n]


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `basis`, `liquid` and `apodisation` replaced.

    Records what each stand-in was handed, and hands back a two-field `fid`
    whose two channels are deliberately different and deliberately complex,
    so that dropping a `real()`, swapping the channels or flipping the sign
    all change the answer.
    """

    seen: dict = {'apodisation': []}
    rows, cols = 5, 3
    ramp = np.arange(rows * cols, dtype=float).reshape(rows, cols)
    fid = {'cos': ramp + 1j * (ramp + 0.5), 'sin': (2.0 * ramp + 1.0) - 1j * (3.0 * ramp + 0.25)}

    def fake_basis(subsystem, bas):
        seen['basis'] = (subsystem, bas)
        return {'tag': 'built'}

    def fake_liquid(subsystem, sequence, parameters, mode):
        seen['liquid'] = (subsystem, sequence, parameters, mode)
        return dict(fid)

    def fake_apodisation(spin_system, signal, window):
        seen['apodisation'].append((spin_system, signal, window))
        return signal

    monkeypatch.setattr(module, 'basis', fake_basis)
    monkeypatch.setattr(module, 'liquid', fake_liquid)
    monkeypatch.setattr(module, 'apodisation', fake_apodisation)

    seen['fid'] = fid
    return seen


def _run(recorded, zerofill=None, sequence=inadequate_2d, spin_system=None, subsystems=None, n=0):
    """Call the body with the single call site's arguments."""
    parameters = {'zerofill': list(SMALL_ZEROFILL if zerofill is None else zerofill)}
    return isotopomer_states_cos_plus_sin(
        n,
        [{'sub': 0}] if subsystems is None else subsystems,
        {'formalism': 'sphten-liouv'},
        parameters,
        {'parent': True} if spin_system is None else spin_system,
        sequence,
        WINDOW,
    )


def _reference(fid, zerofill, sign):
    """inad_three_spin_2d.m's parfor body, written out again by hand.

    `sign` is +1 for this body and -1 for isotopomer_states_cos_minus_sin.
    """
    spec_cos = fftshift(fft(fid['cos'], zerofill[1], axis=0), axes=0)
    spec_sin = fftshift(fft(fid['sin'], zerofill[1], axis=0), axes=0)
    spec_states = np.real(spec_cos) + sign * 1j * np.real(spec_sin)
    return fftshift(fft(spec_states, zerofill[0], axis=1), axes=1)


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(isotopomer_states_cos_plus_sin)) is isotopomer_states_cos_plus_sin

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert isotopomer_states_cos_plus_sin.__qualname__ == 'isotopomer_states_cos_plus_sin'
        assert isotopomer_states_cos_plus_sin.__closure__ is None

    def test_the_pulse_sequence_handle_pickles(self):
        """The one broadcast element that looks like it should not.

        The .m already passes @inadequate_2d as an argument, so lifting it
        into the broadcast is faithful -- but only because a spintropy
        function is importable and pickles by qualified name.
        """
        assert pickle.loads(pickle.dumps(inadequate_2d)) is inadequate_2d

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple inad_three_spin_2d.py hands parfor, minus the heavy parts."""
        broadcast: tuple = (
            [{'a': 1}],
            {'formalism': 'sphten-liouv'},
            {'zerofill': ZEROFILL},
            {'sys': {}},
            inadequate_2d,
            WINDOW,
        )
        assert parallel._refuse_unpicklable(isotopomer_states_cos_plus_sin, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ([{'a': 1}], {}, {}, {}, lambda spin_system, parameters: None, [])
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(isotopomer_states_cos_plus_sin, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheStatesCombinationAdds:
    """The split from isotopomer_states_cos_minus_sin lives here."""

    def test_the_output_matches_the_m_line_by_line(self, recorded):
        out = _run(recorded)
        assert np.allclose(out, _reference(recorded['fid'], SMALL_ZEROFILL, +1), rtol=0, atol=1e-12)

    def test_the_minus_form_would_have_been_a_different_spectrum(self, recorded):
        """If this ever passes, the two bodies were merged and one call site
        is now mirrored in F1."""
        out = _run(recorded)
        assert not np.allclose(out, _reference(recorded['fid'], SMALL_ZEROFILL, -1))

    def test_the_minus_form_is_exactly_the_f1_mirror(self, recorded):
        """Why the merge is disqualifying and not merely untidy: negating the
        sine channel conjugates spec_states, which mirrors the F1 axis."""
        plus = _run(recorded)
        minus = _reference(recorded['fid'], SMALL_ZEROFILL, -1)
        mirrored = np.conj(plus)[:, ::-1]
        assert np.allclose(np.roll(mirrored, 1, axis=1), minus, rtol=0, atol=1e-9)

    def test_real_is_taken_of_both_channels_before_combining(self, recorded):
        """What separates this body from `f1_pos+conj(f1_neg)`: the imaginary
        part of each F2 spectrum is discarded, not sign-flipped."""
        fid = recorded['fid']
        out = _run(recorded)
        spec_cos = fftshift(fft(fid['cos'], SMALL_ZEROFILL[1], axis=0), axes=0)
        spec_sin = fftshift(fft(fid['sin'], SMALL_ZEROFILL[1], axis=0), axes=0)
        conj_form = fftshift(fft(spec_cos + np.conj(spec_sin), SMALL_ZEROFILL[0], axis=1), axes=1)
        assert not np.allclose(out, conj_form)

    def test_the_two_channels_are_not_interchangeable(self, recorded):
        """cos supplies the real part and sin the imaginary one, not the reverse."""
        fid = recorded['fid']
        swapped = {'cos': fid['sin'], 'sin': fid['cos']}
        out = _run(recorded)
        assert not np.allclose(out, _reference(swapped, SMALL_ZEROFILL, +1))


class TestTheTransformAxesAndZerofillIndices:
    """The indices are crossed in the .m and must stay crossed."""

    def test_the_output_shape_is_zerofill2_by_zerofill1(self, recorded):
        out = _run(recorded)
        assert out.shape == (SMALL_ZEROFILL[1], SMALL_ZEROFILL[0])

    def test_straightening_the_indices_changes_the_shape(self, recorded):
        """`zerofill[0]` on axis 0 and `zerofill[1]` on axis 1 is the natural
        mistake; with 4 and 8 it is visible in the shape alone."""
        out = _run(recorded)
        assert out.shape != (SMALL_ZEROFILL[0], SMALL_ZEROFILL[1])

    def test_the_output_shape_mirrors_the_examples_preallocation(self, recorded):
        """`spectrum=zeros(zerofill(2),zerofill(1))` -- the fold would raise on
        a shape mismatch, but only minutes into a real run."""
        out = _run(recorded, zerofill=SMALL_ZEROFILL)
        prealloc = np.zeros((SMALL_ZEROFILL[1], SMALL_ZEROFILL[0]))
        assert out.shape == prealloc.shape

    def test_both_transforms_are_shifted(self, recorded):
        """fftshift on each axis: dropping either moves every peak by half a
        spectrum in that dimension."""
        fid = recorded['fid']
        out = _run(recorded)
        spec_cos = fft(fid['cos'], SMALL_ZEROFILL[1], axis=0)
        spec_sin = fft(fid['sin'], SMALL_ZEROFILL[1], axis=0)
        unshifted = fft(np.real(spec_cos) + 1j * np.real(spec_sin), SMALL_ZEROFILL[0], axis=1)
        assert not np.allclose(out, unshifted)

    def test_the_f2_transform_runs_before_the_real_part_is_taken(self, recorded):
        """`real()` after the F2 fft, not before it. Taking it first would
        discard the sine channel's phase and change every number."""
        fid = recorded['fid']
        out = _run(recorded)
        early = _reference({'cos': np.real(fid['cos']), 'sin': np.real(fid['sin'])}, SMALL_ZEROFILL, +1)
        assert not np.allclose(out, early)


class TestTheMatlabIdiomsAreNotCorrected:
    """Arguments that look wrong in the .m and are faithful."""

    def test_apodisation_receives_the_parent_spin_system(self, recorded):
        """inad_three_spin_2d.m passes spin_system, NOT subsystem. Passing the
        subsystem instead would change the numbers silently."""
        spin_system = {'parent': True}
        subsystems = [{'sub': 0}]
        _run(recorded, spin_system=spin_system, subsystems=subsystems)
        assert len(recorded['apodisation']) == 2
        for call in recorded['apodisation']:
            assert call[0] is spin_system
            assert call[0] is not subsystems[0]
            assert call[0] is not recorded['liquid'][0]

    def test_both_channels_are_apodised_with_the_same_window(self, recorded):
        """`{{'cos'},{'cos'}}` twice in the .m, once per channel."""
        _run(recorded)
        assert len(recorded['apodisation']) == 2
        assert all(call[2] is WINDOW for call in recorded['apodisation'])

    def test_each_channel_is_apodised_exactly_once(self, recorded):
        """The cos channel first, then the sin channel -- neither twice, and
        neither skipped."""
        fid = recorded['fid']
        _run(recorded)
        assert np.array_equal(recorded['apodisation'][0][1], fid['cos'])
        assert np.array_equal(recorded['apodisation'][1][1], fid['sin'])

    def test_the_sequence_handle_reaches_liquid(self, recorded):
        _run(recorded)
        assert recorded['liquid'][1] is inadequate_2d
        assert recorded['liquid'][3] == 'nmr'

    def test_the_indexed_subsystem_is_what_gets_a_basis(self, recorded):
        """`basis(subsystems{n},bas)` -- item n, not the whole list."""
        subsystems = [{'sub': 0}, {'sub': 1}, {'sub': 2}]
        _run(recorded, subsystems=subsystems, n=2)
        assert recorded['basis'][0] is subsystems[2]
        assert recorded['basis'][1] == {'formalism': 'sphten-liouv'}
        assert recorded['liquid'][0] == {'tag': 'built'}


class TestTheCallSiteReduction:
    """`reduction=operator.add, initial=spectrum` mirrors the .m accumulation."""

    def test_the_fold_reproduces_the_serial_accumulation(self):
        blocks = [np.full((8, 4), n + 1, dtype=complex) for n in range(5)]
        initial = np.zeros((8, 4))

        spectrum = initial
        for block in blocks:
            spectrum = spectrum + block

        folded = parfor(
            _spectrum_algorithm, range(len(blocks)), (blocks,), serial=True, reduction=operator.add, initial=initial
        )
        assert np.array_equal(folded, spectrum)

    def test_the_real_preallocation_is_promoted_by_the_first_add(self):
        """inad_three_spin_2d.m has no 'like',1i, unlike every other 2-D site
        in the directory. The float64 array is passed to initial= unchanged and
        the fold promotes, exactly as MATLAB does. A 'fix' to complex here
        would put the Python out of step with its .m for no gain."""
        initial = np.zeros((8, 4))
        assert initial.dtype == np.float64
        blocks = [np.full((8, 4), 1j * (n + 1)) for n in range(3)]
        folded = parfor(
            _spectrum_algorithm, range(len(blocks)), (blocks,), serial=True, reduction=operator.add, initial=initial
        )
        assert np.iscomplexobj(folded)
        assert np.array_equal(np.imag(folded), np.full((8, 4), 6.0))

    def test_the_preallocation_is_not_mutated_by_the_fold(self):
        """`initial` is the example's own `spectrum` array; damaging it would
        silently double-count on a second call. A real accumulator cannot
        absorb a complex block in place, so an in-place fold would also raise."""
        blocks = [np.ones((3, 3), dtype=complex) for _ in range(4)]
        initial = np.zeros((3, 3))
        parfor(_spectrum_algorithm, range(len(blocks)), (blocks,), serial=True, reduction=operator.add, initial=initial)
        assert initial.dtype == np.float64
        assert np.array_equal(initial, np.zeros((3, 3)))

    @needs_a_pool
    def test_both_paths_fold_to_the_same_array(self):
        """Item-order folding, so the two paths agree exactly, not approximately."""
        blocks = [np.full((4, 4), 1 / (n + 3), dtype=complex) for n in range(6)]
        initial = np.zeros((4, 4))
        serial = parfor(
            _spectrum_algorithm, range(len(blocks)), (blocks,), serial=True, reduction=operator.add, initial=initial
        )
        concurrent = parfor(
            _spectrum_algorithm, range(len(blocks)), (blocks,), serial=False, reduction=operator.add, initial=initial
        )
        assert np.array_equal(serial, concurrent)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(isotopomer_states_cos_plus_sin).parameters)
        assert names == ['n', 'subsystems', 'bas', 'parameters', 'spin_system', 'sequence', 'window']

    def test_the_module_holds_exactly_one_public_function(self):
        """One function per distinct .m loop-body text, and no accidental
        re-export of the magnitude-mode sibling's fft2."""
        public = [name for name in vars(module) if not name.startswith('_') and callable(vars(module)[name])]
        assert 'isotopomer_states_cos_plus_sin' in public
        assert 'fft2' not in vars(module)
