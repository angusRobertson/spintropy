"""Contract tests for examples/nmr_solids/cp_match_intensity.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property asserted is not what the body computes --
`singlerot()` and `cp_contact_hard()` are tested elsewhere, and running one
item here would run a real MAS simulation -- but that the body and everything
the call sites broadcast to it **survive the transport parfor needs**.

The second property is the row mapping. Three of the four cp_matching examples
share this body; cp_matching_3 does not, and the difference is arithmetic.
Here the loop item indexes the FIRST row of irr_powers (the scanned 1H
spin-lock) and the second row is a fixed literal (as in cp_matching_1.m); in
cp_matching_3.m the loop item is `k`, it indexes the SECOND row (the 15N
spin-lock), and the first row is driven by the enclosing serial loop variable
`n` -- which MATLAB flags %#ok<PFBNS>. Merging the two would swap the RF
channels and give a transposed cp map, so the row mapping is asserted
directly, with `singlerot` replaced by a stand-in so that no simulation runs.

The third property is the promoted constant. `nx_power` is 50e3 at
cp_matching_1 and cp_matching_4 and 1e3 at cp_matching_2, and a call site that
passed the 1H value there would silently swap the two spin-lock channels. The
value is therefore read out of each call site's own source text and pinned,
along with the loop bound -- cp_matching_4.m has a hard `parfor n=1:60`, not
`numel(powers)`.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the examples build pickles too, including the pulse-sequence
  handle, which is the one element that looks like it should not;
- the loop item lands in the FIRST row of irr_powers and `nx_power` in the
  second, and the transposed matrix is provably not what comes out;
- the value stored is `real(fid(end))` -- last point, real part, sign intact;
- `localpar` is a shallow copy and the caller's `parameters` is not mutated;
- the broadcast `powers` grid is not written into either, which matters twice
  over: it is what makes the serial and the parallel path agree, and it is the
  ONLY quantity the corpus parity tables compare for these three examples --
  `cp` is in the `dropped` column of the parity capture list for all three, so
  nothing outside this file guards it;
- each of the three call sites imports THIS body by full path, and
  cp_matching_3 imports the other one;
- each call site's `nx_power`, power grid and loop bound are what its `.m` says;
- each call site slice-assigns into its preallocation, so the float64 dtype
  cannot follow the results;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

Coverage: the transport contract, the row mapping and the call-site constants.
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
from spintropy.examples.nmr_solids import cp_match_intensity as module
from spintropy.examples.nmr_solids.cp_match_intensity import cp_match_intensity
from spintropy.kernel.utilities import parallel

# The examples live beside the body, which is the placement rule. Their
# source TEXT is what the call-site claims are read from -- importing them
# would drag in matplotlib for nothing.
EXAMPLES = Path(module.__file__).parent

# Deliberately none of these values coincide, so a swapped row cannot pass. Read-only, because
# nearly every test hands this array to the body and reads `irr_powers` back through it: a body
# that wrote into it would be checked against its own damage. Frozen, such a write raises.
POWERS = np.array([11e3, 22e3, 33e3])
POWERS.flags.writeable = False
NX_POWER = 7e3
PARAMETERS = {'rate': 10000, 'spins': ['1H', '15N'], 'irr_opers': ['Hx', 'Nx']}
SPIN_SYSTEM: dict = {'sys': {}}

# The nx_power each .m writes, per call site
NX_POWER_AT = {'cp_matching_1': 50e3, 'cp_matching_2': 1e3, 'cp_matching_4': 50e3}

# The power grid each .m builds, as (first, last, count). It is the only quantity a parity
# comparison of these examples records, since their .m files bind `cp` only as the indexed
# `cp(n)=real(fid(end))`, so it is pinned here too.
POWERS_AT = {
    'cp_matching_1': (20e3, 80e3, 120),
    'cp_matching_2': (0e3, 30e3, 50),
    'cp_matching_4': (20e3, 80e3, 60),
}

# cp_matching_4.m has a hard `parfor n=1:60`; the other two loop over numel(powers).
ITEMS_AT = {
    'cp_matching_1': 'range(len(powers))',
    'cp_matching_2': 'range(len(powers))',
    'cp_matching_4': 'range(60)',
}

# The preallocation each Python call site makes, which must survive.
PREALLOCATION_AT = {
    'cp_matching_1': 'np.zeros(len(powers))',
    'cp_matching_2': 'np.zeros(len(powers))',
    'cp_matching_4': 'np.zeros(60)',
}

SITES = sorted(NX_POWER_AT)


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


def _parfor_assignment(example: str) -> ast.Assign:
    """The assignment statement whose value is that parfor call."""
    statements = [
        node
        for node in ast.walk(_tree(example))
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == 'parfor'
    ]
    assert len(statements) == 1, f'{example} should assign exactly one parfor result'
    return statements[0]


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


def _row_algorithm(n, powers, nx_power):
    """Stand-in for the real body: one scalar per item, without a simulation."""
    return float(powers[n] + nx_power)


def _complex_algorithm(n):
    """A body that returns a complex value, to show the dtype guard bites."""
    return 1.0 + 1.0j


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `singlerot` replaced, recording what it was handed.

    The returned `fid` has a complex last point whose real part is unique
    among its elements, so the extraction claim is checkable by eye.
    """

    seen = {}
    fid = np.array([1.0 + 1.0j, 2.0 - 2.0j, 3.5 - 4.0j])

    def fake_singlerot(spin_system, sequence, parameters, assumptions):
        seen['singlerot'] = (spin_system, sequence, parameters, assumptions)
        return fid

    monkeypatch.setattr(module, 'singlerot', fake_singlerot)

    seen['fid'] = fid
    return seen


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(cp_match_intensity)) is cp_match_intensity

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert cp_match_intensity.__qualname__ == 'cp_match_intensity'
        assert cp_match_intensity.__closure__ is None

    def test_the_pulse_sequence_handle_pickles(self):
        """The one broadcast element that looks like it should not.

        cp_matching_1.m already passes @cp_contact_hard as an argument of
        singlerot, so lifting it into the broadcast is faithful -- but only
        because a spintropy function is importable and pickles by name.
        """
        assert pickle.loads(pickle.dumps(cp_contact_hard)) is cp_contact_hard

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The tuple the three call sites hand parfor, minus the heavy parts."""
        broadcast = (PARAMETERS, POWERS, 50e3, SPIN_SYSTEM, cp_contact_hard)
        assert parallel._refuse_unpicklable(cp_match_intensity, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = (PARAMETERS, POWERS, 50e3, SPIN_SYSTEM, lambda spin_system, parameters: None)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(cp_match_intensity, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheRowsAreNotSwapped:
    """The split from cp_match_intensity_2d lives here.

    parameters.spins is {'1H','15N'} and parameters.irr_opers is {Hx Nx} in all
    four cp_matching sources, so the first row of irr_powers is the 1H
    spin-lock and the second is the 15N one. Exchanging them exchanges the
    channels.
    """

    def test_the_loop_item_drives_the_first_row(self, recorded):
        cp_match_intensity(1, PARAMETERS, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        irr_powers = recorded['singlerot'][2]['irr_powers']
        assert np.array_equal(irr_powers[0], POWERS[1] * np.ones(10))

    def test_the_fixed_amplitude_drives_the_second_row(self, recorded):
        cp_match_intensity(1, PARAMETERS, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        irr_powers = recorded['singlerot'][2]['irr_powers']
        assert np.array_equal(irr_powers[1], NX_POWER * np.ones(10))

    def test_the_transposed_matrix_is_provably_not_what_comes_out(self, recorded):
        """The merge that was rejected would have produced exactly this."""
        cp_match_intensity(1, PARAMETERS, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        irr_powers = recorded['singlerot'][2]['irr_powers']
        swapped = np.vstack([NX_POWER * np.ones(10), POWERS[1] * np.ones(10)])
        assert not np.array_equal(irr_powers, swapped)

    def test_the_matrix_is_two_rows_of_ten(self, recorded):
        """`ones(1,10)` in the .m, and parameters.time_steps has 10 entries."""
        cp_match_intensity(0, PARAMETERS, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        assert recorded['singlerot'][2]['irr_powers'].shape == (2, 10)

    def test_every_item_reaches_its_own_power_level(self, recorded):
        """`powers(n)`, item n, not the whole array."""
        for n in range(len(POWERS)):
            cp_match_intensity(n, PARAMETERS, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
            irr_powers = recorded['singlerot'][2]['irr_powers']
            assert np.array_equal(irr_powers[0], POWERS[n] * np.ones(10))


class TestTheMatlabTextIsPreserved:
    """What the body hands singlerot, and what it takes back."""

    def test_the_body_returns_the_real_part_of_the_last_point(self, recorded):
        out = cp_match_intensity(0, PARAMETERS, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        assert out == 3.5
        assert not np.iscomplexobj(out)

    def test_it_is_the_last_point_and_not_the_first(self, recorded):
        out = cp_match_intensity(0, PARAMETERS, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        assert out != np.real(recorded['fid'][0])

    def test_it_is_the_real_part_and_not_the_magnitude(self, monkeypatch):
        """cp_matching_2 exists to show matching-condition reflections with the
        OPPOSITE phase, so abs() in place of real() would erase its result."""

        def fake_singlerot(spin_system, sequence, parameters, assumptions):
            return np.array([0.0 + 0.0j, -2.5 + 1.0j])

        monkeypatch.setattr(module, 'singlerot', fake_singlerot)
        out = cp_match_intensity(0, PARAMETERS, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        assert out == -2.5

    def test_the_sequence_handle_and_the_assumption_reach_singlerot(self, recorded):
        cp_match_intensity(0, PARAMETERS, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        spin_system, sequence, _localpar, assumptions = recorded['singlerot']
        assert spin_system is SPIN_SYSTEM
        assert sequence is cp_contact_hard
        assert assumptions == 'nmr'

    def test_the_copy_is_shallow_and_the_caller_is_not_mutated(self, recorded):
        """`localpar=parameters` in MATLAB is copy-on-write. dict() mirrors it;
        deepcopy would copy the sparse operators once per item."""
        parameters = {'rate': 10000, 'irr_opers': ['Hx', 'Nx']}
        cp_match_intensity(0, parameters, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        localpar = recorded['singlerot'][2]
        assert 'irr_powers' not in parameters
        assert localpar is not parameters
        assert localpar['irr_opers'] is parameters['irr_opers']

    def test_the_broadcast_power_grid_is_not_mutated(self, recorded):
        """`powers` is read-only in the body, and two separate things need it.

        The serial path hands the body the caller's own array while the
        parallel path hands each worker a pickled copy, so a body that wrote
        into `powers` would make the two paths disagree.

        And `powers` is the ONE quantity the corpus parity tables compare for
        cp_matching_1, _2 and _4: `cp` is in the `dropped` column of the parity
        capture list for all three, because their .m files bind it only as the
        indexed `cp(n)=real(fid(end))`. So a wrong `cp` cannot reach the
        comparison, and a corrupted grid is the one way the body could disturb
        what the comparison does see.

        The grid is built from literals here and compared against literals, not
        against the module-level POWERS: POWERS is frozen precisely so that the
        rest of the file cannot be fooled, and comparing a corrupted array with
        a corrupted reference could never fail.
        """
        powers = np.array([11e3, 22e3, 33e3])
        for n in range(len(powers)):
            cp_match_intensity(n, PARAMETERS, powers, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        assert np.array_equal(powers, np.array([11e3, 22e3, 33e3]))

    def test_exactly_one_key_is_rebound(self, recorded):
        parameters = {'rate': 10000, 'irr_opers': ['Hx', 'Nx']}
        cp_match_intensity(0, parameters, POWERS, NX_POWER, SPIN_SYSTEM, cp_contact_hard)
        localpar = recorded['singlerot'][2]
        assert set(localpar) - set(parameters) == {'irr_powers'}
        assert localpar['rate'] == parameters['rate']


class TestTheCallSites:
    """Read out of each example's own source text, so drift cannot hide."""

    @pytest.mark.parametrize('example', SITES)
    def test_the_example_imports_this_body_by_full_path(self, example):
        """Examples are excluded from the flat namespace, so there is no short
        form; and importing the wrong body is the merge that was rejected."""
        assert _body_imports(example) == {('spintropy.examples.nmr_solids.cp_match_intensity', 'cp_match_intensity')}

    def test_cp_matching_3_imports_the_other_body(self):
        """The landmine. cp_matching_3 scans the 15N power at fixed 1H, so this
        body would put its loop item in the wrong row of irr_powers and ship a
        transposed cp map."""
        assert _body_imports('cp_matching_3') == {
            ('spintropy.examples.nmr_solids.cp_match_intensity_2d', 'cp_match_intensity_2d')
        }

    @pytest.mark.parametrize('example', SITES)
    def test_the_body_passed_is_this_one(self, example):
        assert ast.unparse(_parfor_call(example).args[0]) == 'cp_match_intensity'

    @pytest.mark.parametrize('example', SITES)
    def test_the_fixed_15n_amplitude_is_what_the_m_says(self, example):
        """50e3 for cp_matching_1 and _4, 1e3 for cp_matching_2. Passing the 1H
        value here would drive the wrong channel and say nothing about it."""
        broadcast = _parfor_call(example).args[2]
        assert isinstance(broadcast, ast.Tuple)
        assert ast.literal_eval(broadcast.elts[2]) == NX_POWER_AT[example]

    @pytest.mark.parametrize('example', SITES)
    def test_the_broadcast_is_the_signature_in_order(self, example):
        elements = [ast.unparse(element) for element in _parfor_call(example).args[2].elts]
        assert len(elements) == 5
        assert elements[0] == 'parameters'
        assert elements[1] == 'powers'
        assert elements[3] == 'spin_system'
        assert elements[4] == 'cp_contact_hard'

    @pytest.mark.parametrize('example', SITES)
    def test_the_power_grid_is_what_the_m_says(self, example):
        """The grid the loop scans, pinned against the .m linspace.

        Two reasons it belongs here rather than being left to the corpus. It is
        the only key the parity tables compare for these three examples, so it
        is the only thing a DIFFER could ever be about. And it is what makes
        cp_matching_4's loop bound legal: `parfor n=1:60` is a literal, and it
        agrees with numel(powers) only because this grid has exactly 60 entries.
        """
        grid = ast.parse(_plain_assignment(example, 'powers'), mode='eval').body
        assert isinstance(grid, ast.Call)
        assert ast.unparse(grid.func) == 'np.linspace'
        assert tuple(ast.literal_eval(argument) for argument in grid.args) == POWERS_AT[example]

    @pytest.mark.parametrize('example', SITES)
    def test_the_items_mirror_the_m_loop_bound(self, example):
        """cp_matching_4.m has `parfor n=1:60`, a literal, even though
        powers=linspace(20e3,80e3,60) happens to have 60 entries."""
        assert ast.unparse(_parfor_call(example).args[1]) == ITEMS_AT[example]

    @pytest.mark.parametrize('example', SITES)
    def test_no_reduction_no_initial_no_serial_no_progress(self, example):
        """An index-assign site takes none of them: _grumble refuses `initial`
        without `reduction`, and neither .m has a serial condition or a
        DataQueue."""
        call = _parfor_call(example)
        assert call.keywords == []
        assert len(call.args) == 3

    @pytest.mark.parametrize('example', SITES)
    def test_the_preallocation_survives(self, example):
        assert _plain_assignment(example, 'cp') == PREALLOCATION_AT[example]

    @pytest.mark.parametrize('example', SITES)
    def test_the_result_is_slice_assigned_into_it(self, example):
        """`cp = np.array(parfor(...))` would let the dtype follow the results
        instead of the preallocation."""
        assert ast.unparse(_parfor_assignment(example).targets[0]) == 'cp[:]'


class TestTheCallSiteCollection:
    """parfor returns the plain list, and the list is the serial loop's."""

    def test_the_list_reproduces_the_serial_index_assignment(self):
        expected = np.zeros(len(POWERS))
        for n in range(len(POWERS)):
            expected[n] = _row_algorithm(n, POWERS, NX_POWER)

        cp = np.zeros(len(POWERS))
        cp[:] = parfor(_row_algorithm, range(len(POWERS)), (POWERS, NX_POWER), serial=True)
        assert np.array_equal(cp, expected)

    def test_the_results_arrive_in_item_order(self):
        results = parfor(_row_algorithm, range(len(POWERS)), (POWERS, NX_POWER), serial=True)
        assert results == [_row_algorithm(n, POWERS, NX_POWER) for n in range(len(POWERS))]

    def test_a_complex_result_cannot_slip_into_the_float_preallocation(self):
        """Why slice assignment rather than rebinding: this is the failure the
        preallocation is there to produce."""
        cp = np.zeros(3)
        with pytest.raises(TypeError):
            cp[:] = parfor(_complex_algorithm, range(3), serial=True)
        assert np.iscomplexobj(np.array(parfor(_complex_algorithm, range(3), serial=True)))

    @needs_a_pool
    def test_both_paths_give_the_same_list(self):
        """Item-order collection, so the two paths agree exactly."""
        serial = parfor(_row_algorithm, range(len(POWERS)), (POWERS, NX_POWER), serial=True)
        concurrent = parfor(_row_algorithm, range(len(POWERS)), (POWERS, NX_POWER), serial=False)
        assert serial == concurrent


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError minutes into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(cp_match_intensity).parameters)
        assert names == ['n', 'parameters', 'powers', 'nx_power', 'spin_system', 'sequence']

    def test_the_module_holds_exactly_one_public_function(self):
        """One function per distinct .m loop-body text, and no accidental
        re-export of the two-dimensional sibling.

        Membership is not enough for the claim the name makes: `cp_match_intensity`
        is in this module by construction, and the public callables also include
        the imported `singlerot`, so a second body defined here would join the
        list unnoticed. The list is therefore filtered to what this module
        DEFINES and pinned by equality.
        """
        defined = sorted(
            name
            for name, value in vars(module).items()
            if not name.startswith('_') and callable(value) and getattr(value, '__module__', None) == module.__name__
        )
        assert defined == ['cp_match_intensity']
        assert 'cp_match_intensity_2d' not in vars(module)
