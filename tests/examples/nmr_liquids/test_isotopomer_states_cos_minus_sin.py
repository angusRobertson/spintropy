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

Those tests never call `liquid()` itself: both callers are minutes-to-hours
tier.

The last class runs the body unstubbed on a molecule of five spins. Each
isotopomer is the item of its own iteration, the answer is the one the same
statements give with no loop, and the item is left as it was.

Coverage: the transport contract and the arithmetic skeleton.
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
from spintropy import apodisation, basis, create, dilute, hoesy, liquid, parfor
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
    isotopomer = {'iso': 1, 'comp': {'isotopes': ['1H', '13C']}, 'inter': {'proxmatrix': 'graph'}}
    parameters = {'zerofill': ZEROFILL, 'spins': ['1H', '13C']}
    out = isotopomer_states_cos_minus_sin(
        isotopomer,
        {'formalism': 'sphten-liouv'},
        parameters,
        parent,
        hoesy,
        [['sqcos'], ['sqcos']],
    )
    return out, cos, sin, parent, isotopomer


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
            {'formalism': 'sphten-liouv'},
            {'zerofill': [512, 512]},
            {'sys': {}},
            hoesy,
            [['sqcos'], ['sqcos']],
        )
        assert parallel._refuse_unpicklable(isotopomer_states_cos_minus_sin, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ({}, {}, {}, lambda spin_system, parameters: None, [])
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(isotopomer_states_cos_minus_sin, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError a minute into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(isotopomer_states_cos_minus_sin).parameters)
        assert names == ['isotopomer', 'bas', 'parameters', 'spin_system', 'sequence', 'window']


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

    def test_the_isotopomer_is_the_one_that_is_built(self, monkeypatch):
        """subsystems{n} in the .m; the item here, and no other."""
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        _, _, _, _, isotopomer = _run(monkeypatch, calls)
        assert len(calls['basis']) == 1
        assert calls['basis'][0][0] == isotopomer

    def test_basis_gets_dictionaries_of_its_own(self, monkeypatch):
        """basis() writes into the dictionary it is given and into its comp and inter. The body hands it copies of
        those three, holding the caller's own values, so the item is left as it was."""
        calls: dict = {'basis': [], 'liquid': [], 'apodisation': []}
        _, _, _, _, isotopomer = _run(monkeypatch, calls)
        passed = calls['basis'][0][0]
        assert passed is not isotopomer
        assert passed['comp'] is not isotopomer['comp']
        assert passed['inter'] is not isotopomer['inter']
        assert passed['comp']['isotopes'] is isotopomer['comp']['isotopes']
        assert passed['inter']['proxmatrix'] is isotopomer['inter']['proxmatrix']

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

        folded = parfor(_pick_block, blocks, (), serial=True, reduction=operator.add, initial=initial)
        assert np.array_equal(folded, spectrum)

    def test_the_preallocation_is_not_mutated_by_the_fold(self):
        """`initial` is the example's own `spectrum` array; damaging it would
        silently double-count on a second call."""
        blocks = [np.ones((3, 3), dtype=complex) for _ in range(4)]
        initial = np.zeros((3, 3), dtype=complex)
        parfor(_pick_block, blocks, (), serial=True, reduction=operator.add, initial=initial)
        assert np.array_equal(initial, np.zeros((3, 3), dtype=complex))


def _pick_block(block):
    """Stand-in for the real body: the same shape, without a simulation."""
    return block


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
    'tmix': 0.5,
    'sweep': [1800, 9000],
    'offset': [900, 4500],
    'npoints': [16, 16],
    'zerofill': [32, 32],
    'spins': ['1H', '13C'],
    'decouple_f1': ['13C'],
    'axis_units': 'ppm',
    'needs': ['rho_eq'],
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

    # Relaxation theory, which the sequence's mixing time needs
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'IME'
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [50e-12]
    inter['temperature'] = 298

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
    fid = liquid(subsystem, hoesy, SMALL_PARAMETERS, 'nmr')
    fid_cos = apodisation(spin_system, fid['cos'], SMALL_WINDOW)
    fid_sin = apodisation(spin_system, fid['sin'], SMALL_WINDOW)
    f1_cos = np.real(np.fft.fftshift(np.fft.fft(fid_cos, SMALL_PARAMETERS['zerofill'][1], axis=0), axes=0))
    f1_sin = np.real(np.fft.fftshift(np.fft.fft(fid_sin, SMALL_PARAMETERS['zerofill'][1], axis=0), axes=0))
    return np.fft.fftshift(np.fft.fft(f1_cos - 1j * f1_sin, SMALL_PARAMETERS['zerofill'][0], axis=1), axes=1)


class TestTheIsotopomerIsTheItem:
    """The loop hands the body one isotopomer's spin system, which goes to the one worker that runs it."""

    def test_the_answer_is_the_straight_line_one_for_every_isotopomer(self):
        spin_system, subsystems = _small_molecule()
        assert len(subsystems) == 3
        for isotopomer in subsystems:
            out = isotopomer_states_cos_minus_sin(
                isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, hoesy, SMALL_WINDOW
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
        isotopomer_states_cos_minus_sin(isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, hoesy, SMALL_WINDOW)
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
        broadcast = (SMALL_BAS, SMALL_PARAMETERS, spin_system, hoesy, SMALL_WINDOW)
        pickled_before = [pickle.dumps(isotopomer) for isotopomer in subsystems]
        serial = parfor(
            isotopomer_states_cos_minus_sin,
            subsystems,
            broadcast,
            serial=True,
            reduction=operator.add,
            initial=np.zeros((32, 32), dtype=complex),
        )
        concurrent = parfor(
            isotopomer_states_cos_minus_sin,
            subsystems,
            broadcast,
            serial=False,
            reduction=operator.add,
            initial=np.zeros((32, 32), dtype=complex),
        )
        assert np.any(serial != 0)
        np.testing.assert_allclose(concurrent, serial, rtol=0, atol=1e-9 * np.max(np.abs(serial)))
        assert [pickle.dumps(isotopomer) for isotopomer in subsystems] == pickled_before
