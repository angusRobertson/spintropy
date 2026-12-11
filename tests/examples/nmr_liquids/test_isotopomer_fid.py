"""Contract tests for examples/nmr_liquids/isotopomer_fid.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the property that matters most is not what the body
computes -- `liquid()` is tested elsewhere, and running it here would cost a
minute per case -- but that the body and everything the call site broadcasts
to it **survive the transport parfor needs**.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the examples build pickles too, including the pulse-sequence
  handle, which is the one element that looks like it should not;
- the call site's reduction is the mirror of the .m preallocation, and folds
  in item order, so the two paths give the same sum;
- a lambda written in the body's place is still refused, with advice -- the
  guard on the premise;
- the four statements of the .m body are routed exactly as the .m routes them:
  the zerofill index order into fft2, the shift over both axes, and the
  parent spin_system into apodisation. Those are checked against stubs, so
  no simulation runs.

The last class runs the body unstubbed on a molecule of five spins. Each
isotopomer is the item of its own iteration, the answer is the one the same
statements give with no loop, and the item is left as it was.

Coverage: the transport contract and the eight-example fan-out.
"""

from __future__ import annotations

import copy
import ast
import operator
import pathlib
import pickle

import numpy as np
import pytest

from conftest import needs_a_pool
from spintropy import apodisation, basis, create, dilute, hmqc, liquid, parfor
from spintropy.examples.nmr_liquids import isotopomer_fid as isotopomer_fid_module
from spintropy.examples.nmr_liquids.isotopomer_fid import isotopomer_fid
from spintropy.kernel.utilities import parallel

EXAMPLES = pathlib.Path(isotopomer_fid_module.__file__).parent

# The eight .m files whose parfor bodies this one function serves. They are
# character-identical apart from the sequence handle, which the .m already
# passes as an argument to liquid().
CALL_SITES = {
    'hetcor_strychnine.py': 'hetcor',
    'hetcor_sucrose.py': 'hetcor',
    'hmbc_camphor.py': 'hmbc',
    'hmbc_cyprinol.py': 'hmbc',
    'hmbc_sucrose.py': 'hmbc',
    'hmqc_cyprinol.py': 'hmqc',
    'hmqc_strychnine.py': 'hmqc',
    'hmqc_sucrose.py': 'hmqc',
}


def _spectrum_algorithm(block):
    """Stand-in for the real body: the same shape, without a simulation."""
    return block


def _stub_the_simulation(monkeypatch, fid):
    """Replace basis/liquid/apodisation with recorders that return `fid`.

    Nothing physical runs: what is under test is how the body wires the four
    .m statements together, which is the part a rewrite would get wrong.
    """
    seen = {}

    def fake_basis(subsystem, bas):
        seen['basis'] = (subsystem, bas)
        return ('built', subsystem)

    def fake_liquid(subsystem, sequence, parameters, kind):
        seen['liquid'] = (subsystem, sequence, parameters, kind)
        return fid

    def fake_apodisation(spin_system, the_fid, window):
        seen['apodisation'] = (spin_system, the_fid, window)
        return the_fid

    monkeypatch.setattr(isotopomer_fid_module, 'basis', fake_basis)
    monkeypatch.setattr(isotopomer_fid_module, 'liquid', fake_liquid)
    monkeypatch.setattr(isotopomer_fid_module, 'apodisation', fake_apodisation)
    return seen


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(isotopomer_fid)) is isotopomer_fid

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert isotopomer_fid.__qualname__ == 'isotopomer_fid'
        assert isotopomer_fid.__closure__ is None

    def test_the_pulse_sequence_handle_pickles(self):
        """The one broadcast element that looks like it should not.

        The .m already passes @hmqc as an argument to liquid(), so
        lifting it into the broadcast is faithful -- but only because a
        spintropy function is importable and pickles by qualified name.
        """
        assert pickle.loads(pickle.dumps(hmqc)) is hmqc

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple hmqc_cyprinol.py hands parfor, minus the heavy parts."""
        broadcast: tuple = (
            {'formalism': 'sphten-liouv'},
            {'zerofill': [512, 512]},
            {'sys': {}},
            hmqc,
            [['cos'], ['cos']],
        )
        assert parallel._refuse_unpicklable(isotopomer_fid, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ({}, {}, {}, lambda spin_system, parameters: None, [])
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(isotopomer_fid, broadcast)
        assert 'functools.partial' in str(caught.value)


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
        import inspect

        names = list(inspect.signature(isotopomer_fid).parameters)
        assert names == ['isotopomer', 'bas', 'parameters', 'spin_system', 'sequence', 'window']


class TestTheBodyRoutesTheFourStatementsAsTheDotMDoes:
    """The arithmetic, against stubs. Deliberately non-square zerofill.

    `parameters.zerofill` is [512 512] at all eight sites, which makes every
    axis-order error invisible there. These cases use [8 4] so that a
    transposed shape order, a single-axis fftshift, or the subsystem reaching
    apodisation all change the answer.
    """

    fid = np.arange(9, dtype=complex).reshape(3, 3) + 1j * np.arange(9, 0, -1).reshape(3, 3)
    parameters = {'zerofill': [8, 4]}
    isotopomer = {'name': 'sub1', 'comp': {'isotopes': ['1H', '13C']}, 'inter': {'proxmatrix': 'graph'}}

    def _run(self, monkeypatch):
        seen = _stub_the_simulation(monkeypatch, self.fid)
        out = isotopomer_fid(self.isotopomer, {'level': 3}, self.parameters, 'PARENT', hmqc, [['cos'], ['cos']])
        return seen, out

    def test_the_zerofill_indices_are_not_transposed(self, monkeypatch):
        """.m is fft2(fid,zerofill(2),zerofill(1)) -- rows from the SECOND element."""
        _, out = self._run(monkeypatch)
        assert out.shape == (self.parameters['zerofill'][1], self.parameters['zerofill'][0])
        assert out.shape == (4, 8)

    def test_the_transform_matches_the_dot_m_expression(self, monkeypatch):
        _, out = self._run(monkeypatch)
        expected = np.fft.fftshift(np.fft.fft2(self.fid, s=(4, 8)))
        assert np.array_equal(out, expected)

    def test_the_shift_covers_both_axes(self, monkeypatch):
        """MATLAB fftshift on a matrix swaps quadrants; one axis only is wrong."""
        _, out = self._run(monkeypatch)
        raw = np.fft.fft2(self.fid, s=(4, 8))
        assert not np.array_equal(out, np.fft.fftshift(raw, axes=0))
        assert not np.array_equal(out, np.fft.fftshift(raw, axes=1))

    def test_apodisation_gets_the_parent_spin_system_not_the_subsystem(self, monkeypatch):
        """A MATLAB idiom shared by all eight .m files; correcting it is a divergence."""
        seen, _ = self._run(monkeypatch)
        assert seen['apodisation'][0] == 'PARENT'
        assert seen['apodisation'][0] != seen['liquid'][0]

    def test_basis_gets_the_isotopomer_and_liquid_gets_its_output(self, monkeypatch):
        seen, _ = self._run(monkeypatch)
        assert seen['basis'] == (self.isotopomer, {'level': 3})
        assert seen['liquid'][0] == ('built', self.isotopomer)

    def test_basis_gets_dictionaries_of_its_own(self, monkeypatch):
        """basis() writes into the dictionary it is given and into its comp and inter. The body hands it copies of
        those three, holding the caller's own values, so the item is left as it was."""
        seen, _ = self._run(monkeypatch)
        passed = seen['basis'][0]
        assert passed is not self.isotopomer
        assert passed['comp'] is not self.isotopomer['comp']
        assert passed['inter'] is not self.isotopomer['inter']
        assert passed['name'] is self.isotopomer['name']
        assert passed['comp']['isotopes'] is self.isotopomer['comp']['isotopes']
        assert passed['inter']['proxmatrix'] is self.isotopomer['inter']['proxmatrix']

    def test_the_sequence_handle_and_the_nmr_literal_reach_liquid(self, monkeypatch):
        """.m is liquid(subsystem,@hmqc,parameters,'nmr')."""
        seen, _ = self._run(monkeypatch)
        assert seen['liquid'][1] is hmqc
        assert seen['liquid'][2] is self.parameters
        assert seen['liquid'][3] == 'nmr'

    def test_the_window_reaches_apodisation_unchanged(self, monkeypatch):
        seen, _ = self._run(monkeypatch)
        assert seen['apodisation'][2] == [['cos'], ['cos']]


class TestEveryCallSiteStillDelegatesHere:
    """The eight examples whose .m parfor bodies this function replaces.

    A site that quietly reverts to an inline loop would still pass its own
    parity check and would silently lose the parallelism this file exists for.
    """

    @pytest.mark.parametrize('filename, sequence', sorted(CALL_SITES.items()))
    def test_the_site_calls_parfor_with_this_body_and_its_own_sequence(self, filename, sequence):
        tree = ast.parse((EXAMPLES / filename).read_text())

        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
        ]
        assert len(calls) == 1, f'{filename} should have exactly one parfor call'

        call = calls[0]
        assert isinstance(call.args[0], ast.Name) and call.args[0].id == 'isotopomer_fid'

        # The items are the isotopomers themselves
        assert isinstance(call.args[1], ast.Name) and call.args[1].id == 'subsystems'

        # The broadcast tuple, positionally: bas, parameters, spin_system,
        # <sequence>, window. No isotopomer is in it.
        broadcast = call.args[2]
        assert isinstance(broadcast, ast.Tuple)
        assert len(broadcast.elts) == 5
        assert [element.id for element in broadcast.elts[:3]] == ['bas', 'parameters', 'spin_system']
        assert broadcast.elts[3].id == sequence
        assert ast.literal_eval(broadcast.elts[4]) == [['cos'], ['cos']]

        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        assert set(keywords) == {'reduction', 'initial'}
        assert ast.unparse(keywords['reduction']) == 'operator.add'
        assert keywords['initial'].id == 'spectrum'

    @pytest.mark.parametrize('filename', sorted(CALL_SITES))
    def test_the_preallocation_survives_as_the_fold_initial(self, filename):
        """`initial=` must be the .m's own zeros(zerofill(2),zerofill(1),'like',1i)."""
        source = (EXAMPLES / filename).read_text()
        assert "np.zeros((parameters['zerofill'][1]," in source
        assert "parameters['zerofill'][0]), dtype=complex)" in source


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
SMALL_WINDOW = [['cos'], ['cos']]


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
    fid = liquid(subsystem, hmqc, SMALL_PARAMETERS, 'nmr')
    fid = apodisation(spin_system, fid, SMALL_WINDOW)
    return np.fft.fftshift(np.fft.fft2(fid, s=(SMALL_PARAMETERS['zerofill'][1], SMALL_PARAMETERS['zerofill'][0])))


class TestTheIsotopomerIsTheItem:
    """The loop hands the body one isotopomer's spin system, which goes to the one worker that runs it."""

    def test_the_answer_is_the_straight_line_one_for_every_isotopomer(self):
        spin_system, subsystems = _small_molecule()
        assert len(subsystems) == 3
        for isotopomer in subsystems:
            out = isotopomer_fid(isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, hmqc, SMALL_WINDOW)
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
        isotopomer_fid(isotopomer, SMALL_BAS, SMALL_PARAMETERS, spin_system, hmqc, SMALL_WINDOW)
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
        broadcast = (SMALL_BAS, SMALL_PARAMETERS, spin_system, hmqc, SMALL_WINDOW)
        pickled_before = [pickle.dumps(isotopomer) for isotopomer in subsystems]
        serial = parfor(
            isotopomer_fid,
            subsystems,
            broadcast,
            serial=True,
            reduction=operator.add,
            initial=np.zeros((32, 32), dtype=complex),
        )
        concurrent = parfor(
            isotopomer_fid,
            subsystems,
            broadcast,
            serial=False,
            reduction=operator.add,
            initial=np.zeros((32, 32), dtype=complex),
        )
        assert np.any(serial != 0)
        np.testing.assert_allclose(concurrent, serial, rtol=0, atol=1e-9 * np.max(np.abs(serial)))
        assert [pickle.dumps(isotopomer) for isotopomer in subsystems] == pickled_before
