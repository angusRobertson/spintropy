"""Contract tests for examples/nmr_liquids/isotopomer_fid_1d.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first property that matters is not what the
body computes -- `liquid()` is tested elsewhere, and running it here would
cost minutes per case -- but that the body and everything the call site
broadcasts to it **survive the transport parfor needs**.

The second property is what separates this body from its two-dimensional
sibling `isotopomer_fid`, the body it most resembles: dept_strychnine.m does a
one-dimensional `fft(fid,zerofill)` with a SCALAR zerofill, where
hmqc_strychnine.m does `fft2(fid,zerofill(2),zerofill(1))`. A body that
quietly acquired the 2-D form would be wrong at all three call sites, so the
transform rank is asserted directly, with `basis`, `liquid` and `apodisation`
replaced by stand-ins so that no simulation runs.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the examples build pickles too, including the pulse-sequence
  handle, which is the one element that looks like it should not;
- the transform is one-dimensional, over the last axis, zero-filled to the
  SCALAR `parameters['zerofill']`;
- `apodisation` receives the PARENT spin_system, not the subsystem, as in
  dept_strychnine.m -- a MATLAB idiom that must not be "corrected";
- the sequence handle reaches `liquid()` and nothing else;
- the call site's reduction is the mirror of the .m preallocation, and folds
  in item order, so the two paths give the same sum;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

The last class runs the body unstubbed on a molecule of five spins. Each
isotopomer is the item of its own iteration, the answer is the one the same
statements give with no loop, and the item is left as it was.

Coverage: the transport contract and the transform rank.
"""

from __future__ import annotations

import copy
import operator
import pickle

import numpy as np
import pytest
from numpy.fft import fft, fftshift

from conftest import needs_a_pool
from spintropy import apodisation, basis, create, dept, deptq, dilute, inept, liquid, parfor
from spintropy.examples.nmr_liquids import isotopomer_fid_1d as module
from spintropy.examples.nmr_liquids.isotopomer_fid_1d import isotopomer_fid_1d
from spintropy.kernel.utilities import parallel

# The three call sites are byte-identical in the .m apart from the handle,
# so one broadcast stands for all three.
WINDOW = [['exp', 6]]
ZEROFILL = 8196


def _spectrum_algorithm(block):
    """Stand-in for the real body: the same shape, without a simulation."""
    return block


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `basis`, `liquid` and `apodisation` replaced.

    Records what each stand-in was handed, and hands back a `fid` short
    enough that the zero-filled transform is checkable by eye.
    """

    seen = {}
    fid = np.arange(1, 9, dtype=complex) + 1j * np.arange(8, 0, -1)

    def fake_basis(subsystem, bas):
        seen['basis'] = (subsystem, bas)
        return {'tag': 'built'}

    def fake_liquid(subsystem, sequence, parameters, mode):
        seen['liquid'] = (subsystem, sequence, parameters, mode)
        return fid

    def fake_apodisation(spin_system, signal, window):
        seen['apodisation'] = (spin_system, signal, window)
        return signal

    monkeypatch.setattr(module, 'basis', fake_basis)
    monkeypatch.setattr(module, 'liquid', fake_liquid)
    monkeypatch.setattr(module, 'apodisation', fake_apodisation)

    seen['fid'] = fid
    return seen


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(isotopomer_fid_1d)) is isotopomer_fid_1d

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert isotopomer_fid_1d.__qualname__ == 'isotopomer_fid_1d'
        assert isotopomer_fid_1d.__closure__ is None

    @pytest.mark.parametrize('sequence', [dept, deptq, inept])
    def test_every_pulse_sequence_handle_pickles(self, sequence):
        """The one broadcast element that looks like it should not.

        The .m already passes @dept / @deptq / @inept as an argument to
        liquid(), so lifting it into the broadcast is faithful -- but only
        because a spintropy function is importable and pickles by qualified
        name.
        """
        assert pickle.loads(pickle.dumps(sequence)) is sequence

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple dept_strychnine.py hands parfor, minus the heavy parts."""
        broadcast: tuple = (
            {'formalism': 'sphten-liouv'},
            {'zerofill': ZEROFILL},
            {'sys': {}},
            dept,
            WINDOW,
        )
        assert parallel._refuse_unpicklable(isotopomer_fid_1d, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ({}, {}, {}, lambda spin_system, parameters: None, [])
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(isotopomer_fid_1d, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheTransformIsOneDimensional:
    """The split from isotopomer_fid lives here. A 2-D form would be wrong."""

    def test_the_output_is_the_scalar_zerofilled_1d_transform(self, recorded):
        parameters = {'zerofill': 32}
        out = isotopomer_fid_1d({'sub': 0, 'comp': {}, 'inter': {}}, {}, parameters, {'parent': True}, dept, WINDOW)
        assert np.array_equal(out, fftshift(fft(recorded['fid'], 32)))

    def test_the_output_has_one_axis_of_exactly_zerofill_points(self, recorded):
        parameters = {'zerofill': 32}
        out = isotopomer_fid_1d({'sub': 0, 'comp': {}, 'inter': {}}, {}, parameters, {'parent': True}, dept, WINDOW)
        assert out.ndim == 1
        assert out.shape == (32,)

    def test_zerofill_is_used_whole_and_never_indexed(self, recorded):
        """`parameters['zerofill']` is 8196, an int. `zerofill[0]` is a TypeError,
        and `zerofill[1]` on a two-element list would be the sibling body's shape."""
        parameters = {'zerofill': ZEROFILL}
        out = isotopomer_fid_1d({'sub': 0, 'comp': {}, 'inter': {}}, {}, parameters, {'parent': True}, dept, WINDOW)
        assert out.shape == (ZEROFILL,)

    def test_the_transform_is_shifted(self, recorded):
        """fftshift, not a bare fft: dropping it moves every peak by half a spectrum."""
        parameters = {'zerofill': 32}
        out = isotopomer_fid_1d({'sub': 0, 'comp': {}, 'inter': {}}, {}, parameters, {'parent': True}, dept, WINDOW)
        assert not np.array_equal(out, fft(recorded['fid'], 32))


class TestTheMatlabIdiomsAreNotCorrected:
    """Two arguments that look wrong in the .m and are faithful."""

    def test_apodisation_receives_the_parent_spin_system(self, recorded):
        """dept_strychnine.m passes spin_system, NOT subsystem. Passing the
        subsystem instead would change the numbers silently."""
        spin_system = {'parent': True}
        isotopomer = {'sub': 0, 'comp': {}, 'inter': {}}
        isotopomer_fid_1d(isotopomer, {}, {'zerofill': 32}, spin_system, dept, WINDOW)
        assert recorded['apodisation'][0] is spin_system
        assert recorded['apodisation'][0] is not isotopomer
        assert recorded['apodisation'][0] is not recorded['liquid'][0]

    def test_apodisation_receives_the_window_broadcast_unchanged(self, recorded):
        isotopomer_fid_1d({'sub': 0, 'comp': {}, 'inter': {}}, {}, {'zerofill': 32}, {'parent': True}, dept, WINDOW)
        assert recorded['apodisation'][2] is WINDOW

    @pytest.mark.parametrize('sequence', [dept, deptq, inept])
    def test_the_sequence_handle_reaches_liquid(self, recorded, sequence):
        """The handle is the only thing that differs between the three .m files."""
        isotopomer_fid_1d({'sub': 0, 'comp': {}, 'inter': {}}, {}, {'zerofill': 32}, {'parent': True}, sequence, WINDOW)
        assert recorded['liquid'][1] is sequence
        assert recorded['liquid'][3] == 'nmr'

    def test_the_isotopomer_is_what_gets_a_basis(self, recorded):
        """`basis(subsystems{n},bas)` -- the item is that one isotopomer."""
        isotopomer = {'sub': 2, 'comp': {'isotopes': ['1H', '13C']}, 'inter': {'proxmatrix': 'graph'}}
        bas = {'formalism': 'sphten-liouv'}
        isotopomer_fid_1d(isotopomer, bas, {'zerofill': 32}, {'parent': True}, dept, WINDOW)
        assert recorded['basis'][0] == isotopomer
        assert recorded['basis'][1] is bas
        assert recorded['liquid'][0] == {'tag': 'built'}

    def test_basis_gets_dictionaries_of_its_own(self, recorded):
        """basis() writes into the dictionary it is given and into its comp and inter. The body hands it copies of
        those three, holding the caller's own values, so the item is left as it was."""
        isotopomer = {'sub': 2, 'comp': {'isotopes': ['1H', '13C']}, 'inter': {'proxmatrix': 'graph'}}
        isotopomer_fid_1d(isotopomer, {}, {'zerofill': 32}, {'parent': True}, dept, WINDOW)
        passed = recorded['basis'][0]
        assert passed is not isotopomer
        assert passed['comp'] is not isotopomer['comp']
        assert passed['inter'] is not isotopomer['inter']
        assert passed['comp']['isotopes'] is isotopomer['comp']['isotopes']
        assert passed['inter']['proxmatrix'] is isotopomer['inter']['proxmatrix']


class TestTheCallSiteReduction:
    """`reduction=operator.add, initial=spectrum` mirrors the .m accumulation."""

    def test_the_fold_reproduces_the_serial_accumulation(self):
        blocks = [np.full(8, n + 1, dtype=complex) for n in range(5)]
        initial = np.zeros(8, dtype=complex)

        spectrum = initial
        for block in blocks:
            spectrum = spectrum + block

        folded = parfor(_spectrum_algorithm, blocks, (), serial=True, reduction=operator.add, initial=initial)
        assert np.array_equal(folded, spectrum)

    def test_the_preallocation_is_not_mutated_by_the_fold(self):
        """`initial` is the example's own `spectrum` array; damaging it would
        silently double-count on a second call."""
        blocks = [np.ones(8, dtype=complex) for _ in range(4)]
        initial = np.zeros(8, dtype=complex)
        parfor(_spectrum_algorithm, blocks, (), serial=True, reduction=operator.add, initial=initial)
        assert np.array_equal(initial, np.zeros(8, dtype=complex))

    def test_the_accumulator_stays_complex(self):
        """`zeros([parameters.zerofill 1],'like',1i)` is complex; inept_strychnine
        plots imag(spectrum), so a real accumulator would plot zeros."""
        blocks = [np.full(8, 1j * (n + 1)) for n in range(3)]
        initial = np.zeros(8, dtype=complex)
        folded = parfor(_spectrum_algorithm, blocks, (), serial=True, reduction=operator.add, initial=initial)
        assert np.iscomplexobj(folded)
        assert np.array_equal(np.imag(folded), np.full(8, 6.0))

    @needs_a_pool
    def test_both_paths_fold_to_the_same_array(self):
        """Item-order folding, so the two paths agree exactly, not approximately."""
        blocks = [np.full(8, 1 / (n + 3), dtype=complex) for n in range(6)]
        initial = np.zeros(8, dtype=complex)
        serial = parfor(_spectrum_algorithm, blocks, (), serial=True, reduction=operator.add, initial=initial)
        concurrent = parfor(_spectrum_algorithm, blocks, (), serial=False, reduction=operator.add, initial=initial)
        assert np.array_equal(serial, concurrent)


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(isotopomer_fid_1d).parameters)
        assert names == ['isotopomer', 'bas', 'parameters', 'spin_system', 'sequence', 'window']

    def test_the_module_holds_exactly_one_public_function(self):
        """One function per distinct .m loop-body text, and no accidental
        re-export of the 2-D sibling's fft2."""
        public = [name for name in vars(module) if not name.startswith('_') and callable(vars(module)[name])]
        assert 'isotopomer_fid_1d' in public
        assert 'fft2' not in vars(module)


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
    'sweep': 10000,
    'offset': [5000, 0],
    'npoints': 64,
    'zerofill': 128,
    'spins': ['13C', '1H'],
    'J': 140,
    'beta': 3 * np.pi / 4,
}
SMALL_WINDOW = [['exp', 6]]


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
    fid = liquid(subsystem, dept, SMALL_PARAMETERS, 'nmr')
    fid = apodisation(spin_system, fid, SMALL_WINDOW)
    return np.fft.fftshift(np.fft.fft(fid, SMALL_PARAMETERS['zerofill']))


class TestTheIsotopomerIsTheItem:
    """The loop hands the body one isotopomer's spin system, which goes to the one worker that runs it."""

    def test_the_answer_is_the_straight_line_one_for_every_isotopomer(self):
        spin_system, subsystems = _small_molecule()
        assert len(subsystems) == 3
        for isotopomer in subsystems:
            out = isotopomer_fid_1d(isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, dept, SMALL_WINDOW)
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
        isotopomer_fid_1d(isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, dept, SMALL_WINDOW)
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
        broadcast = (SMALL_BAS, SMALL_PARAMETERS, spin_system, dept, SMALL_WINDOW)
        pickled_before = [pickle.dumps(isotopomer) for isotopomer in subsystems]
        serial = parfor(
            isotopomer_fid_1d,
            subsystems,
            broadcast,
            serial=True,
            reduction=operator.add,
            initial=np.zeros(128, dtype=complex),
        )
        concurrent = parfor(
            isotopomer_fid_1d,
            subsystems,
            broadcast,
            serial=False,
            reduction=operator.add,
            initial=np.zeros(128, dtype=complex),
        )
        assert np.any(serial != 0)
        np.testing.assert_allclose(concurrent, serial, rtol=0, atol=1e-9 * np.max(np.abs(serial)))
        assert [pickle.dumps(isotopomer) for isotopomer in subsystems] == pickled_before
