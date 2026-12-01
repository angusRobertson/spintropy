"""Contract tests for examples/nmr_solids/cp_match_intensity_2d.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property asserted is not what the body computes --
`singlerot()` and `cp_contact_hard()` are tested elsewhere, and running one
item here would run a real MAS simulation -- but that the body and everything
cp_matching_3 broadcasts to it **survive the transport parfor needs**.

The second property is the whole reason this file is separate from
cp_match_intensity. In cp_matching_1/2/4 the .m writes

    localpar.irr_powers=[powers(n)*ones(1,10); CONST*ones(1,10)];

with the parfor variable `n` in the FIRST row. cp_matching_3.m instead
writes

    localpar.irr_powers=[powers(n)*ones(1,10);
                         powers(k)*ones(1,10)]; %#ok<PFBNS>

where the parfor variable is `k`, in the SECOND row, and `n` belongs to the
enclosing serial loop -- MATLAB says so out loud with that PFBNS suppression.
Since parameters.spins is {'1H','15N'} and parameters.irr_opers is {Hx Nx} in
all four sources, the first row is the 1H spin-lock and the second the 15N one:
cp_matching_1/2/4 scan 1H at fixed 15N, cp_matching_3 scans 15N at fixed 1H. A
merged body would have to put its one loop item in a different row for one of
its call sites, swapping the RF channels and giving a TRANSPOSED cp map. The
mapping is therefore asserted directly, and both bodies are driven on the same
inputs to show that their rows come out swapped.

The third property is the shape of the loops. The .m parfor is the INNER `k`
loop; the outer `n` loop stays a serial `for` because cp_matching_3.m redraws
the map after every row. That structure is asserted from the call site's own
source text.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast cp_matching_3 builds pickles too, including the pulse-sequence
  handle, which is the one element that looks like it should not;
- the loop item `k` lands in the SECOND row of irr_powers and the broadcast
  `n` in the first -- the exact opposite of cp_match_intensity;
- the two bodies produce swapped rows from the same inputs, which is why they
  are two bodies;
- the value stored is `real(fid(end))` -- last point, real part, sign intact;
- `localpar` is a shallow copy and the caller's `parameters` is not mutated;
- the broadcast `powers` grid is not written into either, which the enclosing
  serial loop depends on: it re-enters `parfor` with the same array once per row;
- cp_matching_3 imports THIS body by full path and the other three do not;
- the outer loop is still serial, holds no nested loop, and still refreshes the
  image once per row;
- the row is slice-assigned into the .m's own preallocation;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

Coverage: the transport contract, the row mapping and the serial outer loop.
"""

from __future__ import annotations

import ast
import inspect
import pickle
from pathlib import Path

import numpy as np
import pytest

from conftest import needs_a_pool
from spintropy import cp_contact_hard, parfor
from spintropy.examples.nmr_solids import cp_match_intensity as sibling
from spintropy.examples.nmr_solids import cp_match_intensity_2d as module
from spintropy.examples.nmr_solids.cp_match_intensity import cp_match_intensity
from spintropy.examples.nmr_solids.cp_match_intensity_2d import cp_match_intensity_2d
from spintropy.kernel.utilities import parallel

# The example lives beside the body, which is the placement rule. Its source
# TEXT is what the call-site claims are read from -- importing it would drag
# in matplotlib for nothing.
EXAMPLES = Path(module.__file__).parent

# Deliberately none of these values coincide, so a swapped row cannot pass. Read-only, because
# nearly every test hands this array to the body and reads `irr_powers` back through it: a body
# that wrote into it would be checked against its own damage. Frozen, such a write raises.
POWERS = np.array([11e3, 22e3, 33e3])
POWERS.flags.writeable = False
PARAMETERS = {'rate': 10000, 'spins': ['1H', '15N'], 'irr_opers': ['Hx', 'Nx']}
SPIN_SYSTEM: dict = {'sys': {}}

# The three examples that must NOT reach for this body.
OTHER_SITES = ['cp_matching_1', 'cp_matching_2', 'cp_matching_4']


def _tree(example: str) -> ast.Module:
    """One example's source text, parsed. Never imported, never run."""
    return ast.parse((EXAMPLES / f'{example}.py').read_text(), example)


def _parfor_call(example: str) -> ast.Call:
    """The single `parfor(...)` call in one example."""
    calls = [
        node
        for node in ast.walk(_tree(example))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
    ]
    assert len(calls) == 1, f'{example} should hold exactly one parfor call, found {len(calls)}'
    return calls[0]


def _outer_loop() -> ast.For:
    """cp_matching_3's outer power-level loop, which must stay serial."""
    loops = [
        node
        for node in ast.walk(_tree('cp_matching_3'))
        if isinstance(node, ast.For) and ast.unparse(node.target) == 'n'
    ]
    assert len(loops) == 1, f'cp_matching_3 should hold exactly one `for n` loop, found {len(loops)}'
    return loops[0]


def _body_imports(example: str) -> set[tuple[str, str]]:
    """The (module, name) pairs one example imports from the examples tree."""
    pairs = set()
    for node in ast.walk(_tree(example)):
        if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('spintropy.examples.'):
            for alias in node.names:
                pairs.add((node.module, alias.name))
    return pairs


def _plain_assignment(example: str, target: str) -> str | None:
    """What one example assigns to a bare name, unparsed."""
    for node in ast.walk(_tree(example)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and ast.unparse(node.targets[0]) == target:
            return ast.unparse(node.value)
    return None


def _cell_algorithm(k, powers, n):
    """Stand-in for the real body: one scalar per item, without a simulation."""
    return float(powers[n] * 1e-3 + powers[k])


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `singlerot` replaced, recording what it was handed."""

    seen = {}
    fid = np.array([1.0 + 1.0j, 2.0 - 2.0j, 3.5 - 4.0j])

    def fake_singlerot(spin_system, sequence, parameters, assumptions):
        seen['singlerot'] = (spin_system, sequence, parameters, assumptions)
        return fid

    monkeypatch.setattr(module, 'singlerot', fake_singlerot)

    seen['fid'] = fid
    return seen


@pytest.fixture
def recorded_1d(monkeypatch):
    """The same stand-in, installed in the ONE-dimensional body's module.

    Needed by the one test that drives both bodies on the same inputs.
    """

    seen = {}

    def fake_singlerot(spin_system, sequence, parameters, assumptions):
        seen['singlerot'] = (spin_system, sequence, parameters, assumptions)
        return np.array([1.0 + 1.0j, 3.5 - 4.0j])

    monkeypatch.setattr(sibling, 'singlerot', fake_singlerot)

    return seen


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(cp_match_intensity_2d)) is cp_match_intensity_2d

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert cp_match_intensity_2d.__qualname__ == 'cp_match_intensity_2d'
        assert cp_match_intensity_2d.__closure__ is None

    def test_the_pulse_sequence_handle_pickles(self):
        """cp_matching_3.m already passes @cp_contact_hard as an argument of
        singlerot, so lifting it into the broadcast is faithful -- but only
        because a spintropy function is importable and pickles by name."""
        assert pickle.loads(pickle.dumps(cp_contact_hard)) is cp_contact_hard

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The tuple cp_matching_3 hands parfor, minus the heavy parts. The
        enclosing loop variable travels in it, which is what PFBNS is about."""
        broadcast = (PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        assert parallel._refuse_unpicklable(cp_match_intensity_2d, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = (PARAMETERS, POWERS, 0, SPIN_SYSTEM, lambda spin_system, parameters: None)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(cp_match_intensity_2d, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheItemDrivesTheSecondRow:
    """The split from cp_match_intensity, asserted rather than asserted about.

    The first row of irr_powers is the 1H spin-lock and the second the 15N one,
    because parameters.irr_opers is {Hx Nx} in all four cp_matching sources.
    """

    def test_the_loop_item_k_drives_the_second_row(self, recorded):
        cp_match_intensity_2d(2, PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        irr_powers = recorded['singlerot'][2]['irr_powers']
        assert np.array_equal(irr_powers[1], POWERS[2] * np.ones(10))

    def test_the_enclosing_variable_n_drives_the_first_row(self, recorded):
        cp_match_intensity_2d(2, PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        irr_powers = recorded['singlerot'][2]['irr_powers']
        assert np.array_equal(irr_powers[0], POWERS[0] * np.ones(10))

    def test_the_transposed_matrix_is_provably_not_what_comes_out(self, recorded):
        """The merge that was rejected would have produced exactly this."""
        cp_match_intensity_2d(2, PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        irr_powers = recorded['singlerot'][2]['irr_powers']
        swapped = np.vstack([POWERS[2] * np.ones(10), POWERS[0] * np.ones(10)])
        assert not np.array_equal(irr_powers, swapped)

    def test_the_matrix_is_two_rows_of_ten(self, recorded):
        """`ones(1,10)` in the .m, and parameters.time_steps has 10 entries."""
        cp_match_intensity_2d(0, PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        assert recorded['singlerot'][2]['irr_powers'].shape == (2, 10)

    def test_the_diagonal_cell_puts_the_same_power_on_both_rows(self, recorded):
        """n == k is a real cell of the map, and the only one where a swap is
        invisible -- which is why every other assertion here uses n != k."""
        cp_match_intensity_2d(1, PARAMETERS, POWERS, 1, SPIN_SYSTEM, cp_contact_hard)
        irr_powers = recorded['singlerot'][2]['irr_powers']
        assert np.array_equal(irr_powers[0], irr_powers[1])

    def test_the_two_bodies_are_not_interchangeable(self, recorded, recorded_1d):
        """The arithmetic proof of the split: hand both the same item and the
        same fixed power level, and their irr_powers come out transposed."""
        cp_match_intensity_2d(2, PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        two_d = recorded['singlerot'][2]['irr_powers']

        cp_match_intensity(2, PARAMETERS, POWERS, POWERS[0], SPIN_SYSTEM, cp_contact_hard)
        one_d = recorded_1d['singlerot'][2]['irr_powers']

        assert np.array_equal(two_d, one_d[::-1])
        assert not np.array_equal(two_d, one_d)


class TestTheMatlabTextIsPreserved:
    """What the body hands singlerot, and what it takes back."""

    def test_the_body_returns_the_real_part_of_the_last_point(self, recorded):
        out = cp_match_intensity_2d(0, PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        assert out == 3.5
        assert not np.iscomplexobj(out)

    def test_it_is_the_last_point_and_not_the_first(self, recorded):
        out = cp_match_intensity_2d(0, PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        assert out != np.real(recorded['fid'][0])

    def test_it_is_the_real_part_and_not_the_magnitude(self, monkeypatch):
        """cp_matching_3 captures `cp` for the parity harness, so a change of
        magnitude convention here goes straight into the comparison."""

        def fake_singlerot(spin_system, sequence, parameters, assumptions):
            return np.array([0.0 + 0.0j, -2.5 + 1.0j])

        monkeypatch.setattr(module, 'singlerot', fake_singlerot)
        out = cp_match_intensity_2d(0, PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        assert out == -2.5

    def test_the_sequence_handle_and_the_assumption_reach_singlerot(self, recorded):
        cp_match_intensity_2d(0, PARAMETERS, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        spin_system, sequence, _localpar, assumptions = recorded['singlerot']
        assert spin_system is SPIN_SYSTEM
        assert sequence is cp_contact_hard
        assert assumptions == 'nmr'

    def test_the_copy_is_shallow_and_the_caller_is_not_mutated(self, recorded):
        """`localpar=parameters` in MATLAB is copy-on-write. dict() mirrors it;
        deepcopy would copy the sparse operators once per item."""
        parameters = {'rate': 10000, 'irr_opers': ['Hx', 'Nx']}
        cp_match_intensity_2d(0, parameters, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        localpar = recorded['singlerot'][2]
        assert 'irr_powers' not in parameters
        assert localpar is not parameters
        assert localpar['irr_opers'] is parameters['irr_opers']

    def test_the_broadcast_power_grid_is_not_mutated(self, recorded):
        """`powers` is read-only in the body, and here it drives BOTH rows.

        The serial path hands the body the caller's own array while the parallel
        path hands each worker a pickled copy, so a body that wrote into
        `powers` would make the two paths disagree. It would also corrupt the
        enclosing serial loop's remaining rows, because cp_matching_3 re-enters
        `parfor` with the same array once per outer iteration.

        The grid is built from literals here and compared against literals, not
        against the module-level POWERS: POWERS is frozen precisely so that the
        rest of the file cannot be fooled, and comparing a corrupted array with
        a corrupted reference could never fail.
        """
        powers = np.array([11e3, 22e3, 33e3])
        for n in range(len(powers)):
            for k in range(len(powers)):
                cp_match_intensity_2d(k, PARAMETERS, powers, n, SPIN_SYSTEM, cp_contact_hard)
        assert np.array_equal(powers, np.array([11e3, 22e3, 33e3]))

    def test_exactly_one_key_is_rebound(self, recorded):
        parameters = {'rate': 10000, 'irr_opers': ['Hx', 'Nx']}
        cp_match_intensity_2d(0, parameters, POWERS, 0, SPIN_SYSTEM, cp_contact_hard)
        localpar = recorded['singlerot'][2]
        assert set(localpar) - set(parameters) == {'irr_powers'}
        assert localpar['rate'] == parameters['rate']


class TestTheCallSite:
    """Read out of cp_matching_3's own source text, so drift cannot hide."""

    def test_the_example_imports_this_body_by_full_path(self):
        """Examples are excluded from the flat namespace, so there is no short
        form."""
        assert _body_imports('cp_matching_3') == {
            ('spintropy.examples.nmr_solids.cp_match_intensity_2d', 'cp_match_intensity_2d')
        }

    @pytest.mark.parametrize('example', OTHER_SITES)
    def test_the_other_three_examples_do_not_import_this_body(self, example):
        """The landmine, from the other side. In cp_matching_1/2/4 the loop item
        is the 1H power and belongs in the FIRST row."""
        assert _body_imports(example) == {('spintropy.examples.nmr_solids.cp_match_intensity', 'cp_match_intensity')}

    def test_the_body_passed_is_this_one(self):
        assert ast.unparse(_parfor_call('cp_matching_3').args[0]) == 'cp_match_intensity_2d'

    def test_the_broadcast_is_the_signature_in_order(self):
        """(parameters, powers, n, spin_system, cp_contact_hard) -- the .m
        mention order, with the enclosing loop variable third."""
        elements = [ast.unparse(element) for element in _parfor_call('cp_matching_3').args[2].elts]
        assert elements == ['parameters', 'powers', 'n', 'spin_system', 'cp_contact_hard']

    def test_the_items_are_the_inner_loop_bound(self):
        assert ast.unparse(_parfor_call('cp_matching_3').args[1]) == 'range(len(powers))'

    def test_no_reduction_no_initial_no_serial_no_progress(self):
        """An index-assign site takes none of them: _grumble refuses `initial`
        without `reduction`, and the .m has no serial condition and no
        DataQueue."""
        call = _parfor_call('cp_matching_3')
        assert call.keywords == []
        assert len(call.args) == 3

    def test_the_preallocation_survives(self):
        """cp_matching_3.m preallocates, unlike its three siblings."""
        assert _plain_assignment('cp_matching_3', 'cp') == 'np.zeros((len(powers), len(powers)))'

    def test_one_row_is_slice_assigned_into_it(self):
        """`cp = np.array(parfor(...))` would rebind the whole map from one
        row's results -- a shape error here, and a dtype hazard everywhere."""
        loop = _outer_loop()
        assert isinstance(loop.body[0], ast.Assign)
        assert ast.unparse(loop.body[0].targets[0]) == 'cp[n, :]'


class TestTheOuterLoopStaysSerial:
    """The .m parfor is the INNER k loop, and the outer one draws the picture."""

    def test_the_outer_loop_is_a_plain_for_over_the_power_levels(self):
        assert ast.unparse(_outer_loop().iter) == 'range(len(powers))'

    def test_no_loop_is_left_inside_it(self):
        """The inner serial `for k` is what the parfor replaced."""
        loop = _outer_loop()
        assert [node for node in ast.walk(loop) if isinstance(node, ast.For) and node is not loop] == []

    def test_the_parfor_is_entered_once_per_outer_iteration(self):
        """A parfor at module or function level, outside the loop, would compute
        one row and leave the rest of the map at zero."""
        loop = _outer_loop()
        inside = [
            node
            for node in ast.walk(loop)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
        ]
        assert len(inside) == 1

    def test_the_image_is_still_refreshed_after_every_row(self):
        """cp_matching_3.m redraws the map inside the outer loop, which is
        why that loop cannot be the parallel one."""
        loop = _outer_loop()
        drawn = [ast.unparse(node.func) for node in ast.walk(loop) if isinstance(node, ast.Call)]
        assert 'plt.imshow' in drawn
        assert 'plt.draw' in drawn
        assert 'plt.pause' in drawn

    def test_the_figure_is_opened_before_the_loop_and_not_inside_it(self):
        """A figure inside the loop would open one window per row; a figure in a
        worker would open none that anyone sees.

        The example spells it kfigure(), as Spinach does. Both names are
        checked so that the guard holds whichever one a future edit reaches
        for."""
        opens = ('kfigure', 'plt.figure')
        loop = _outer_loop()
        inside = [ast.unparse(node.func) for node in ast.walk(loop) if isinstance(node, ast.Call)]
        assert not any(name in inside for name in opens)
        outside = [ast.unparse(node.func) for node in ast.walk(_tree('cp_matching_3')) if isinstance(node, ast.Call)]
        assert any(name in outside for name in opens)


class TestTheCallSiteCollection:
    """parfor returns the plain list, and the list is the serial loop's row."""

    def test_the_list_reproduces_the_serial_index_assignment(self):
        expected = np.zeros((len(POWERS), len(POWERS)))
        for n in range(len(POWERS)):
            for k in range(len(POWERS)):
                expected[n, k] = _cell_algorithm(k, POWERS, n)

        cp = np.zeros((len(POWERS), len(POWERS)))
        for n in range(len(POWERS)):
            cp[n, :] = parfor(_cell_algorithm, range(len(POWERS)), (POWERS, n), serial=True)
        assert np.array_equal(cp, expected)

    def test_the_results_arrive_in_item_order(self):
        results = parfor(_cell_algorithm, range(len(POWERS)), (POWERS, 1), serial=True)
        assert results == [_cell_algorithm(k, POWERS, 1) for k in range(len(POWERS))]

    def test_the_row_assignment_leaves_the_other_rows_alone(self):
        """The progressive image depends on it: rows not yet computed stay zero."""
        cp = np.zeros((len(POWERS), len(POWERS)))
        cp[0, :] = parfor(_cell_algorithm, range(len(POWERS)), (POWERS, 0), serial=True)
        assert np.array_equal(cp[1:], np.zeros((len(POWERS) - 1, len(POWERS))))

    @needs_a_pool
    def test_both_paths_give_the_same_row(self):
        """Item-order collection, so the two paths agree exactly."""
        serial = parfor(_cell_algorithm, range(len(POWERS)), (POWERS, 1), serial=True)
        concurrent = parfor(_cell_algorithm, range(len(POWERS)), (POWERS, 1), serial=False)
        assert serial == concurrent


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        """`k` first because parfor calls body(item, *broadcast); `n` fourth
        because the .m broadcasts it. It reads oddly and it is what the .m
        says."""
        names = list(inspect.signature(cp_match_intensity_2d).parameters)
        assert names == ['k', 'parameters', 'powers', 'n', 'spin_system', 'sequence']

    def test_the_item_parameter_is_not_called_n(self):
        """The one-dimensional sibling's first parameter IS `n`, and the two
        mean different things. A rename here would hide the split."""
        names = list(inspect.signature(cp_match_intensity_2d).parameters)
        assert names[0] == 'k'
        assert list(inspect.signature(cp_match_intensity).parameters)[0] == 'n'

    def test_the_module_holds_exactly_one_public_function(self):
        """Membership is not enough for the claim the name makes: `cp_match_intensity_2d`
        is in this module by construction, and the public callables also include the
        imported `singlerot`, so a second body defined here would join the list
        unnoticed. The list is therefore filtered to what this module DEFINES and
        pinned by equality."""
        defined = sorted(
            name
            for name, value in vars(module).items()
            if not name.startswith('_') and callable(value) and getattr(value, '__module__', None) == module.__name__
        )
        assert defined == ['cp_match_intensity_2d']
        assert 'cp_match_intensity' not in vars(module)
