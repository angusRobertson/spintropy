"""Contract tests for examples/nmr_liquids/isotopomer_states_cos_minus_sin.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first thing to prove is that the body and
everything the call site broadcasts to it **survive the transport parfor
needs**.

The second thing to prove is that the arithmetic is the .m's arithmetic. This
body is one of four in a family that differ from each other only in the last
two statements, and three of the ways to get it wrong are invisible in the two
examples that call it:

- `f1_cos - 1i*f1_sin` against `+1i` mirrors the F1 axis and nothing else;
- `zerofill(2)` on the F2 transform and `zerofill(1)` on the F1 transform is a
  crossing that both call sites hide, because both set `zerofill=[512 512]`;
- `real()` is taken on each F2 spectrum BEFORE the two are combined, so the
  imaginary part of the cos channel is discarded rather than kept.

Each of those is asserted against a fake `liquid()` on a NON-square zerofill,
and each is also asserted to differ from the plausible wrong variant, so that
none of the assertions can pass vacuously.

`liquid()` itself is never called: both callers are minutes-to-hours tier.

Coverage: the transport contract and the arithmetic skeleton.
"""

from __future__ import annotations

import inspect
import operator
import pickle

import numpy as np
import pytest
from numpy.fft import fft, fftshift

from spintropy import hoesy, parfor
from spintropy.examples.nmr_liquids import isotopomer_states_cos_minus_sin as body_module
from spintropy.examples.nmr_liquids.isotopomer_states_cos_minus_sin import isotopomer_states_cos_minus_sin
from spintropy.kernel.utilities import parallel

# The .m sets zerofill=[512 512] at both call sites, which makes every axis
# and index confusion invisible. These tests use a rectangle instead.
ZEROFILL = [8, 6]
NPOINTS = (4, 3)


def _channels():
    """Two complex FIDs whose imaginary parts are large and unequal."""
    rng = np.random.default_rng(20260729)
    shape = NPOINTS
    cos = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    sin = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return cos, sin


def _install_fakes(monkeypatch, calls):
    """Replace basis/liquid/apodisation with recorders. No simulation runs."""
    cos, sin = _channels()

    def fake_basis(subsystem, bas):
        calls['basis'].append((subsystem, bas))
        return {'tag': 'built-basis', 'from': subsystem}

    def fake_liquid(subsystem, sequence, parameters, mode):
        calls['liquid'].append((subsystem, sequence, parameters, mode))
        return {'cos': cos.copy(), 'sin': sin.copy()}

    def fake_apodisation(spin_system, fid, window):
        calls['apodisation'].append((spin_system, fid, window))
        return fid

    monkeypatch.setattr(body_module, 'basis', fake_basis)
    monkeypatch.setattr(body_module, 'liquid', fake_liquid)
    monkeypatch.setattr(body_module, 'apodisation', fake_apodisation)
    return cos, sin


def _run(monkeypatch, calls):
    """Call the body once with the broadcast the hoesy examples build."""
    cos, sin = _install_fakes(monkeypatch, calls)
    parent = {'sys': 'the parent spin system'}
    subsystems = [{'iso': 0}, {'iso': 1}]
    parameters = {'zerofill': ZEROFILL, 'spins': ['1H', '13C']}
    out = isotopomer_states_cos_minus_sin(
        1,
        subsystems,
        {'formalism': 'sphten-liouv'},
        parameters,
        parent,
        hoesy,
        [['sqcos'], ['sqcos']],
    )
    return out, cos, sin, parent, subsystems


def _f2(channel):
    """The .m's real(fftshift(fft(x,zerofill(2),1),1))."""
    return np.real(fftshift(fft(channel, ZEROFILL[1], axis=0), axes=0))


def _f1(states):
    """The .m's fftshift(fft(x,zerofill(1),2),2)."""
    return fftshift(fft(states, ZEROFILL[0], axis=1), axes=1)


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(isotopomer_states_cos_minus_sin)) is isotopomer_states_cos_minus_sin

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert isotopomer_states_cos_minus_sin.__qualname__ == 'isotopomer_states_cos_minus_sin'
        assert isotopomer_states_cos_minus_sin.__closure__ is None

    def test_the_pulse_sequence_handle_pickles(self):
        """@hoesy is a broadcast element, and only works because it is importable."""
        assert pickle.loads(pickle.dumps(hoesy)) is hoesy

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple hoesy_camphor.py hands parfor, minus the heavy parts."""
        broadcast: tuple = (
            [{'a': 1}],
            {'formalism': 'sphten-liouv'},
            {'zerofill': [512, 512]},
            {'sys': {}},
            hoesy,
            [['sqcos'], ['sqcos']],
        )
        assert parallel._refuse_unpicklable(isotopomer_states_cos_minus_sin, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ([{'a': 1}], {}, {}, {}, lambda spin_system, parameters: None, [])
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(isotopomer_states_cos_minus_sin, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError a minute into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(isotopomer_states_cos_minus_sin).parameters)
        assert names == ['n', 'subsystems', 'bas', 'parameters', 'spin_system', 'sequence', 'window']


class TestItReproducesTheMatlabArithmetic:
    """hoesy_camphor.m's parfor body, statement by statement, on a fake simulation."""

    def test_the_whole_body_matches_the_m_expression(self, monkeypatch):
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        out, cos, sin, _, _ = _run(monkeypatch, calls)
        expected = _f1(_f2(cos) - 1j * _f2(sin))
        assert np.allclose(out, expected, rtol=0, atol=1e-12)

    def test_the_sign_is_minus_and_a_plus_would_be_caught(self, monkeypatch):
        """The split from isotopomer_states_cos_plus_sin, asserted.

        `+1i` mirrors the F1 axis and changes nothing else, so it would survive
        every shape check. It must not survive this one.
        """
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        out, cos, sin, _, _ = _run(monkeypatch, calls)
        plus = _f1(_f2(cos) + 1j * _f2(sin))
        assert not np.allclose(out, plus, rtol=0, atol=1e-8)
        assert np.allclose(out, _f1(_f2(cos) - 1j * _f2(sin)), rtol=0, atol=1e-12)

    def test_real_is_taken_before_the_combination_not_after(self, monkeypatch):
        """`real(F2cos) - 1i*real(F2sin)`, not the complex F2 spectra combined."""
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        out, cos, sin, _, _ = _run(monkeypatch, calls)
        complex_f2_cos = fftshift(fft(cos, ZEROFILL[1], axis=0), axes=0)
        complex_f2_sin = fftshift(fft(sin, ZEROFILL[1], axis=0), axes=0)
        kept_imaginary = _f1(complex_f2_cos - 1j * complex_f2_sin)
        assert not np.allclose(out, kept_imaginary, rtol=0, atol=1e-8)

    def test_the_zerofill_indices_are_crossed(self, monkeypatch):
        """F2 takes zerofill(2) along dim 1, F1 takes zerofill(1) along dim 2.

        Both examples set zerofill=[512 512], so only a rectangle can see this.
        """
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        out, _, _, _, _ = _run(monkeypatch, calls)
        assert out.shape == (ZEROFILL[1], ZEROFILL[0])
        assert out.shape != (ZEROFILL[0], ZEROFILL[1])

    def test_the_transforms_are_not_taken_on_the_swapped_axes(self, monkeypatch):
        """F2 along axis 0 then F1 along axis 1, not the other way round.

        Two ways to swap them, and both must be excluded: carrying each
        zerofill with its axis transposes the answer outright, while carrying
        each zerofill with its transform keeps the shape and changes the
        numbers.
        """
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        out, cos, sin, _, _ = _run(monkeypatch, calls)

        def swapped(zerofill_f2, zerofill_f1):
            f2_cos = np.real(fftshift(fft(cos, zerofill_f2, axis=1), axes=1))
            f2_sin = np.real(fftshift(fft(sin, zerofill_f2, axis=1), axes=1))
            return fftshift(fft(f2_cos - 1j * f2_sin, zerofill_f1, axis=0), axes=0)

        zerofill_with_the_axis = swapped(ZEROFILL[1], ZEROFILL[0])
        assert zerofill_with_the_axis.shape == (ZEROFILL[0], ZEROFILL[1])
        assert out.shape != zerofill_with_the_axis.shape

        zerofill_with_the_transform = swapped(ZEROFILL[0], ZEROFILL[1])
        assert zerofill_with_the_transform.shape == out.shape
        assert not np.allclose(out, zerofill_with_the_transform, rtol=0, atol=1e-8)

    def test_both_transforms_are_fftshifted(self, monkeypatch):
        """Dropping either fftshift keeps the shape and rolls the spectrum."""
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        out, cos, sin, _, _ = _run(monkeypatch, calls)

        no_f2_shift_cos = np.real(fft(cos, ZEROFILL[1], axis=0))
        no_f2_shift_sin = np.real(fft(sin, ZEROFILL[1], axis=0))
        no_f2_shift = _f1(no_f2_shift_cos - 1j * no_f2_shift_sin)
        assert not np.allclose(out, no_f2_shift, rtol=0, atol=1e-8)

        no_f1_shift = fft(_f2(cos) - 1j * _f2(sin), ZEROFILL[0], axis=1)
        assert not np.allclose(out, no_f1_shift, rtol=0, atol=1e-8)


class TestItPreservesTheMatlabIdioms:
    """Things in the .m that look like defects and must not be tidied."""

    def test_apodisation_gets_the_parent_spin_system_not_the_subsystem(self, monkeypatch):
        """hoesy_camphor.m passes spin_system, never subsystem."""
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        _, _, _, parent, _ = _run(monkeypatch, calls)
        assert len(calls['apodisation']) == 2
        built_basis = calls['liquid'][0][0]
        for passed_spin_system, _fid, _window in calls['apodisation']:
            assert passed_spin_system is parent
            assert passed_spin_system is not built_basis

    def test_both_channels_get_the_same_window(self, monkeypatch):
        """{{'sqcos'},{'sqcos'}} on fid.cos and on fid.sin alike."""
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        _run(monkeypatch, calls)
        windows = [window for _s, _f, window in calls['apodisation']]
        assert windows == [[['sqcos'], ['sqcos']], [['sqcos'], ['sqcos']]]

    def test_the_indexed_subsystem_is_the_one_that_is_built(self, monkeypatch):
        """subsystems{n} in the .m; subsystems[n] here, and no other."""
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        _, _, _, _, subsystems = _run(monkeypatch, calls)
        assert len(calls['basis']) == 1
        assert calls['basis'][0][0] is subsystems[1]

    def test_the_sequence_reaches_liquid_as_the_second_argument(self, monkeypatch):
        """liquid(subsystem,@hoesy,parameters,'nmr'), with 'nmr' last."""
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        _run(monkeypatch, calls)
        _subsystem, sequence, _parameters, mode = calls['liquid'][0]
        assert sequence is hoesy
        assert mode == 'nmr'


class TestTheCallSiteReduction:
    """`reduction=operator.add, initial=spectrum` mirrors the .m accumulation."""

    def test_the_fold_reproduces_the_serial_accumulation(self):
        blocks = [np.full((ZEROFILL[1], ZEROFILL[0]), n + 1, dtype=complex) for n in range(5)]
        initial = np.zeros((ZEROFILL[1], ZEROFILL[0]), dtype=complex)

        spectrum = initial
        for block in blocks:
            spectrum = spectrum + block

        folded = parfor(
            _pick_block, range(len(blocks)), (blocks,), serial=True, reduction=operator.add, initial=initial
        )
        assert np.array_equal(folded, spectrum)

    def test_the_preallocation_is_not_mutated_by_the_fold(self):
        """`initial` is the example's own `spectrum` array; damaging it would
        silently double-count on a second call."""
        blocks = [np.ones((3, 3), dtype=complex) for _ in range(4)]
        initial = np.zeros((3, 3), dtype=complex)
        parfor(_pick_block, range(len(blocks)), (blocks,), serial=True, reduction=operator.add, initial=initial)
        assert np.array_equal(initial, np.zeros((3, 3), dtype=complex))


def _pick_block(n, blocks):
    """Stand-in for the real body: the same shape, without a simulation."""
    return blocks[n]
