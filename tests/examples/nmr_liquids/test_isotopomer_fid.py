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

Coverage: the transport contract and the eight-example fan-out.
"""

from __future__ import annotations

import ast
import operator
import pathlib
import pickle

import numpy as np
import pytest

from conftest import needs_a_pool
from spintropy import hmqc, parfor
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


def _spectrum_algorithm(n, blocks):
    """Stand-in for the real body: the same shape, without a simulation."""
    return blocks[n]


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
            [{'a': 1}],
            {'formalism': 'sphten-liouv'},
            {'zerofill': [512, 512]},
            {'sys': {}},
            hmqc,
            [['cos'], ['cos']],
        )
        assert parallel._refuse_unpicklable(isotopomer_fid, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ([{'a': 1}], {}, {}, {}, lambda spin_system, parameters: None, [])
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
        import inspect

        names = list(inspect.signature(isotopomer_fid).parameters)
        assert names == ['n', 'subsystems', 'bas', 'parameters', 'spin_system', 'sequence', 'window']


class TestTheBodyRoutesTheFourStatementsAsTheDotMDoes:
    """The arithmetic, against stubs. Deliberately non-square zerofill.

    `parameters.zerofill` is [512 512] at all eight sites, which makes every
    axis-order error invisible there. These cases use [8 4] so that a
    transposed shape order, a single-axis fftshift, or the subsystem reaching
    apodisation all change the answer.
    """

    fid = np.arange(9, dtype=complex).reshape(3, 3) + 1j * np.arange(9, 0, -1).reshape(3, 3)
    parameters = {'zerofill': [8, 4]}

    def _run(self, monkeypatch):
        seen = _stub_the_simulation(monkeypatch, self.fid)
        out = isotopomer_fid(1, ['sub0', 'sub1'], {'level': 3}, self.parameters, 'PARENT', hmqc, [['cos'], ['cos']])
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

    def test_basis_gets_the_indexed_subsystem_and_liquid_gets_its_output(self, monkeypatch):
        seen, _ = self._run(monkeypatch)
        assert seen['basis'] == ('sub1', {'level': 3})
        assert seen['liquid'][0] == ('built', 'sub1')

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

        # The broadcast tuple, positionally: subsystems, bas, parameters,
        # spin_system, <sequence>, window.
        broadcast = call.args[2]
        assert isinstance(broadcast, ast.Tuple)
        assert [element.id for element in broadcast.elts[:4]] == ['subsystems', 'bas', 'parameters', 'spin_system']
        assert broadcast.elts[4].id == sequence
        assert ast.literal_eval(broadcast.elts[5]) == [['cos'], ['cos']]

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
