"""Contract tests for examples/kinetics/nonlinear/diels_alder_fid.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first property that matters is not what the
body computes -- `step()` and `hdot()` are tested elsewhere, and one real
item is a 4096-step acquisition -- but that the body and everything the call
site broadcasts to it **survive the transport parfor needs**.

The second property is the rate constant. The .m binds `rrc=25.0` and its
edge generators multiply by `rrc`, so the multiplier is the `rrc` argument,
constant across the acquisition, and it is pinned here so that a loop index
named like the rate constant can never shadow it.

The third property is what separates this body from reacting_fid in
examples/microfluidics/, the body it most resembles: this one has ONE
reaction channel and two generators, where reacting_nmr.m has two channels
and four.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, including the Akima
  interpolants, which are the elements that look like they should not;
- the multiplier is the `rrc` argument and is the SAME at every time step --
  no loop index stands in for the rate constant;
- there is one reaction channel, in the two slots the .m puts it in;
- the right interval edge is evaluated one grid point after the left one --
  pinned by the exact identity F_R(step k) == F_L(step k+1);
- an item is one acquisition: its time and the one N x 1 column of the
  trajectory it starts from, picked at the call site by nearest neighbour (a
  divergence from `chem_time_grid==n` that must not be "corrected"), so the
  broadcast holds neither the trajectory nor its time grid;
- the returned FID is complex and one point longer than nsteps, because the
  call site's np.array() takes its dtype from here;
- the call site broadcasts the parameters IN ORDER -- arity alone accepts any
  permutation, including one that puts `H` where `R` belongs;
- the call site passes NO reduction and NO initial, and parfor returns the
  list in item order -- the append the .m's fids{n+1} amounts to;
- a lambda written in the body's place is still refused -- the guard on the
  premise;
- the body runs with the REAL `step()` and `hdot()` on the types the example
  hands it. `Hp` is what `state(spin_system,'L+','1H')` returns in
  `sphten-liouv`, a sparse N x 1 column, and the initial condition arrives
  in the item as an N x 1 column of the trajectory, as the .m's
  `chem_traj(:,chem_time_grid==n)` is. `hdot`, whose identical-shape contract
  is hdot.m's, refuses a 1-D row against that column on the first readout, and
  the stand-in tests above cannot see it: they pass a dense 1-D `Hp` and
  replace `hdot`. With flat concentrations the two interval edges coincide, so
  the two-point Lie step is the exact exponential and the whole FID has a
  closed form to be checked against.

Coverage: the transport contract, the generator shape, the rate constant and
the operand shapes on the real path.
"""

from __future__ import annotations

import ast
import pickle
import types
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.interpolate import Akima1DInterpolator
from scipy.linalg import expm

from _device_standin import DeviceBackend, DeviceSparse, device_step, install_cupy_backend
from conftest import needs_a_pool
from spintropy import assume, basis, create, hamiltonian, operator, parfor, react_gen, relaxation, state
from spintropy.examples.kinetics.nonlinear import diels_alder_fid as module
from spintropy.examples.kinetics.nonlinear.diels_alder_fid import diels_alder_fid
from spintropy.kernel.backend import is_gpu
from spintropy.kernel.utilities import parallel

# Exact binary fractions throughout, so that every assertion below can be an
# equality rather than a tolerance: the point of the tests is which factor
# lands in which slot, and a tolerance would hide a swap of two near values.
NSTEPS = 3
NMR_DT = 0.25
CONC_A = 5.0
CONC_B = 3.0

# The .m's rate constant, and the value a loop index in its place would take
# on the first time step
RATE_CONSTANT = 25.0
FIRST_LOOP_INDEX = 1.0

CHEM_TIME_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

# Two disjoint single-entry generators, so that the .m's two terms land in
# two distinguishable matrix elements
G = [np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[0.0, 1.0], [0.0, 0.0]])]

H = np.array([[1.0, 0.0], [0.0, 2.0]])
R = np.array([[0.0, 0.5], [0.5, 0.0]])
Hy = np.array([[0.0, 1.0], [1.0, 0.0]])

# The detection state as state() returns it in sphten-liouv: a sparse column
Hp = sps.csc_matrix(np.array([[1.0], [1.0]]))

CHEM_TRAJ = np.arange(10, dtype=complex).reshape(2, 5)

# The column of the trajectory at one second, which is what the item of that acquisition carries
STATE_AT_ONE_SECOND = CHEM_TRAJ[:, [2]]

# The example's own chemistry time grid, and a two-row trajectory over it whose columns all differ
EXAMPLE_TIME_GRID = np.linspace(0, 10, 101)
EXAMPLE_TRAJ = np.arange(2 * 101, dtype=complex).reshape(2, 101)


def _flat_a(t):
    """A concentration that does not vary with time, so a slot swap shows up."""
    return CONC_A


def _flat_b(t):
    """As above, and deliberately a different constant from _flat_a."""
    return CONC_B


def _ramp_a(t):
    """A concentration that does vary, for the interval-edge assertions."""
    return 1.0 + 0.25 * t


def _ramp_b(t):
    """As above, with a different slope so the two are never interchangeable."""
    return 2.0 - 0.125 * t


def _ordered_algorithm(n, values):
    """Stand-in body for the call site's plain-list contract."""
    return values[n]


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `step`, `hdot` and `report` replaced.

    Records every generator handed to `step` in call order, so the two
    interval edges of every time step can be read back and compared.
    """

    seen = {'step': [], 'hdot': [], 'report': 0}

    def fake_step(spin_system, generator, rho, dt):
        seen['step'].append((spin_system, generator, np.array(rho), dt))
        return rho + 1.0

    def fake_hdot(a, b):
        seen['hdot'].append((a, np.array(b)))
        return complex(np.sum(b))

    def fake_report(spin_system, message):
        seen['report'] += 1

    monkeypatch.setattr(module, 'step', fake_step)
    monkeypatch.setattr(module, 'hdot', fake_hdot)
    monkeypatch.setattr(module, 'report', fake_report)
    return seen


def _run(A, B, rrc=RATE_CONSTANT, n=1, eta=STATE_AT_ONE_SECOND):
    """One call of the body, with the item and the whole broadcast spelled out."""
    return diels_alder_fid(
        (n, eta),
        {'sys': {'output': 'hush'}},
        Hy,
        {'nsteps': NSTEPS},
        NMR_DT,
        H,
        R,
        G,
        Hp,
        rrc,
        A,
        B,
    )


def _parfor_call_node():
    """The `parfor(...)` call in diels_alder_spec.py, read from its AST.

    The example is parsed rather than imported: what is asserted is what the
    file says, and importing it would drag in matplotlib for nothing.
    """
    path = Path(module.__file__).with_name('diels_alder_spec.py')
    tree = ast.parse(path.read_text(encoding='utf-8'), str(path))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == 'parfor'
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == 'diels_alder_fid'
    ]
    assert len(calls) == 1, f'expected exactly one parfor(diels_alder_fid, ...) in {path}, found {len(calls)}'
    return calls[0]


def _call_site_values(chem_traj, chem_time_grid):
    """The items and the broadcast of that call, evaluated from the example's own text.

    The names the call reads are bound to this module's small stand-ins and to
    the trajectory and the time grid given. Where the call names its items,
    the one statement of the example that binds that name is run first.
    """
    path = Path(module.__file__).with_name('diels_alder_spec.py')
    tree = ast.parse(path.read_text(encoding='utf-8'), str(path))
    node = _parfor_call_node()
    namespace = {
        'np': np,
        'chem_traj': chem_traj,
        'chem_time_grid': chem_time_grid,
        'spin_system': {'sys': {'output': 'hush'}},
        'Hy': Hy,
        'parameters': {'nsteps': NSTEPS},
        'nmr_dt': NMR_DT,
        'H': H,
        'R': R,
        'G': G,
        'Hp': Hp,
        'rrc': RATE_CONSTANT,
        'A': _flat_a,
        'B': _flat_b,
    }
    if isinstance(node.args[1], ast.Name):
        bindings = [
            statement
            for statement in ast.walk(tree)
            if isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id == node.args[1].id
        ]
        assert len(bindings) == 1, f'expected one statement binding {node.args[1].id}, found {len(bindings)}'
        exec(compile(ast.Module(body=bindings, type_ignores=[]), str(path), 'exec'), namespace)
    items = list(eval(compile(ast.Expression(body=node.args[1]), str(path), 'eval'), namespace))
    broadcast = eval(compile(ast.Expression(body=node.args[2]), str(path), 'eval'), namespace)
    return items, broadcast


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(diels_alder_fid)) is diels_alder_fid

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert diels_alder_fid.__qualname__ == 'diels_alder_fid'
        assert diels_alder_fid.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The tuple diels_alder_spec.py hands parfor, with the heavy parts shrunk.

        The two Akima interpolants are real: they are the broadcast elements
        that look like they should not pickle, and the site is unusable if
        they do not.
        """
        grid = np.linspace(0.0, 2.0, 5)
        broadcast = (
            {'sys': {'output': 'hush'}},
            Hy,
            {'nsteps': NSTEPS},
            NMR_DT,
            H,
            R,
            G,
            Hp,
            RATE_CONSTANT,
            Akima1DInterpolator(grid, np.arange(5.0)),
            Akima1DInterpolator(grid, np.arange(5.0)[::-1]),
        )
        assert parallel._refuse_unpicklable(diels_alder_fid, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = (
            {},
            Hy,
            {},
            NMR_DT,
            H,
            R,
            G,
            Hp,
            RATE_CONSTANT,
            lambda t: 0.0,
            _flat_b,
        )
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(diels_alder_fid, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheParityGapIsPinnedNotResolved:
    """The rate constant `rrc` multiplies the reaction terms, and no loop index stands in for it.

    These tests assert what the Python DOES, so that a loop index named like
    the rate constant can never shadow it.
    """

    def test_the_multiplier_is_the_rrc_argument(self, recorded):
        """`1i*rrc*G1*B(t) + 1i*rrc*A(t)*G2` with rrc the RATE CONSTANT, 25.0."""
        _run(_flat_a, _flat_b)
        _, generators, _, _ = recorded['step'][1]
        L = H + 1j * R
        assert np.array_equal(
            generators[0] - L,
            np.array([[1j * RATE_CONSTANT * CONC_B, 1j * RATE_CONSTANT * CONC_A], [0.0, 0.0]]),
        )

    def test_the_multiplier_is_not_the_loop_index(self, recorded):
        """What a loop index in the rate constant's place would give on the first NMR time step."""
        _run(_flat_a, _flat_b)
        _, generators, _, _ = recorded['step'][1]
        L = H + 1j * R
        assert not np.array_equal(
            generators[0] - L,
            np.array([[1j * FIRST_LOOP_INDEX * CONC_B, 1j * FIRST_LOOP_INDEX * CONC_A], [0.0, 0.0]]),
        )

    def test_the_multiplier_is_the_same_at_every_time_step(self, recorded):
        """The decisive check that the multiplier is a constant.

        With concentrations that do not move, a constant multiplier gives one
        generator at every step, where a loop index in its place would give a
        different one at each: 1, 2, 3, ... times the reaction terms.
        """
        _run(_flat_a, _flat_b)
        edges = [generators[0] for _, generators, _, _ in recorded['step'][1:]]
        assert len(edges) == NSTEPS
        assert all(np.array_equal(edge, edges[0]) for edge in edges)

    def test_scaling_rrc_scales_both_reaction_terms_and_nothing_else(self, recorded):
        """`rrc` multiplies the two reaction terms and does not enter L."""
        _run(_flat_a, _flat_b, rrc=RATE_CONSTANT)
        _, single, _, _ = recorded['step'][1]
        recorded['step'].clear()
        _run(_flat_a, _flat_b, rrc=2.0 * RATE_CONSTANT)
        _, double, _, _ = recorded['step'][1]
        L = H + 1j * R
        assert np.array_equal(double[0] - L, 2.0 * (single[0] - L))

    def test_switching_off_the_rate_constant_leaves_exactly_L(self, recorded):
        """Both terms carry rrc; neither of them is a stray."""
        _run(_flat_a, _flat_b, rrc=0.0)
        _, generators, _, _ = recorded['step'][1]
        assert np.array_equal(generators[0], H + 1j * R)
        assert np.array_equal(generators[1], H + 1j * R)

    def test_rrc_is_still_a_named_parameter(self):
        """The name the .m uses for the rate constant."""
        import inspect

        assert 'rrc' in inspect.signature(diels_alder_fid).parameters


class TestThereIsExactlyOneReactionChannel:
    """The split from reacting_fid lives here. Two channels would be wrong."""

    def test_the_generator_pair_is_two_elements_and_both_are_used(self, recorded):
        """The .m's `G1=G{1}` and `G2=G{2}`."""
        _run(_flat_a, _flat_b)
        _, generators, _, _ = recorded['step'][1]
        excess = generators[0] - H - 1j * R
        assert excess[0, 0] == 1j * RATE_CONSTANT * CONC_B
        assert excess[0, 1] == 1j * RATE_CONSTANT * CONC_A
        assert excess[0, 0] != excess[0, 1]

    def test_the_signature_has_no_second_channel(self):
        """A merge with reacting_fid would have brought k2, G2 and four
        generators; refusing the merge means they are absent."""
        import inspect

        names = set(inspect.signature(diels_alder_fid).parameters)
        assert {'k1', 'k2', 'G1', 'G2'} & names == set()

    def test_the_concentrations_are_not_interchangeable(self, recorded):
        """B multiplies G[0] and A multiplies G[1], in that order."""
        _run(_flat_b, _flat_a)
        _, swapped, _, _ = recorded['step'][1]
        recorded['step'].clear()
        _run(_flat_a, _flat_b)
        _, straight, _, _ = recorded['step'][1]
        assert not np.array_equal(swapped[0], straight[0])


class TestTheTwoIntervalEdges:
    """The two-point Lie quadrature needs the edges one grid point apart."""

    def test_the_right_edge_of_one_step_is_the_left_edge_of_the_next(self, recorded):
        """Both are the same expression at the same t, so this is exact.

        An off-by-one in either edge breaks it, and a body that used the same
        t for both edges breaks it too.
        """
        _run(_ramp_a, _ramp_b)
        quadratures = recorded['step'][1:]
        assert len(quadratures) == NSTEPS
        for (_, this_step, _, _), (_, next_step, _, _) in zip(quadratures, quadratures[1:]):
            assert np.array_equal(this_step[1], next_step[0])

    def test_the_two_edges_differ_when_the_concentrations_move(self, recorded):
        _run(_ramp_a, _ramp_b)
        _, generators, _, _ = recorded['step'][1]
        assert not np.array_equal(generators[0], generators[1])

    def test_the_first_left_edge_sits_at_the_acquisition_time(self, recorded):
        """timing_grid opens at n, so the first left edge is the state at t=n."""
        _run(_ramp_a, _ramp_b, n=1)
        _, generators, _, _ = recorded['step'][1]
        expected = H + 1j * R + 1j * RATE_CONSTANT * (_ramp_b(1.0) * G[0] + _ramp_a(1.0) * G[1])
        assert np.allclose(generators[0], expected, rtol=0.0, atol=1e-13)


class TestTheMatlabIdiomsAreNotCorrected:
    """Things that look wrong in one language or the other and are faithful."""

    def test_the_initial_condition_is_the_column_the_item_carries(self, recorded):
        """The .m's `eta=chem_traj(:,chem_time_grid==n)` is an N x 1 column, and
        the item hands the body that column: the pulse acts on it as it came,
        whatever the acquisition time beside it says.

        It stays an N x 1 COLUMN, as the .m's subscript gives, and not a 1-D
        row: the shape is what `hdot(coil,eta)` is checked against."""
        _run(_flat_a, _flat_b, n=1, eta=CHEM_TRAJ[:, [3]])
        _, pulse_operator, rho, _ = recorded['step'][0]
        assert pulse_operator is Hy
        assert rho.shape == (2, 1)
        assert np.array_equal(rho, CHEM_TRAJ[:, [3]])

    def test_the_excitation_pulse_is_a_half_pi_before_the_loop(self, recorded):
        _run(_flat_a, _flat_b)
        spin_system, pulse_operator, _, angle = recorded['step'][0]
        assert pulse_operator is Hy
        assert angle == np.pi / 2
        assert spin_system == {'sys': {'output': 'hush'}}

    def test_the_quadrature_generators_arrive_as_a_two_element_list(self, recorded):
        """`step(spin_system,{F_L,F_R},eta,nmr_dt)` -- a pair, not a sum."""
        _run(_flat_a, _flat_b)
        _, generators, _, dt = recorded['step'][1]
        assert isinstance(generators, list)
        assert len(generators) == 2
        assert dt == NMR_DT

    def test_the_progress_report_fires_once_per_time_step(self, recorded):
        """The .m reports inside the loop; it stays there."""
        _run(_flat_a, _flat_b)
        assert recorded['report'] == NSTEPS


class TestTheReturnedFid:
    """The call site's np.array() takes its dtype and width from here."""

    def test_it_is_complex_and_one_point_longer_than_nsteps(self, recorded):
        fid = _run(_flat_a, _flat_b)
        assert fid.shape == (NSTEPS + 1,)
        assert fid.dtype == complex

    def test_the_readout_happens_after_every_step_and_in_order(self, recorded):
        """The stand-in step() adds one to every element, so a FID that was
        read before its step, or read twice, shows up as a broken ramp."""
        fid = _run(_flat_a, _flat_b)
        assert len(recorded['hdot']) == NSTEPS + 1
        assert np.array_equal(np.diff(np.real(fid)), np.full(NSTEPS, float(Hp.shape[0])))

    def test_the_detection_state_is_the_one_broadcast(self, recorded):
        _run(_flat_a, _flat_b)
        assert all(call[0] is Hp for call in recorded['hdot'])


class TestTheCallSite:
    """A drift here would be a TypeError hours into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(diels_alder_fid).parameters)
        assert names == [
            'acquisition',
            'spin_system',
            'Hy',
            'parameters',
            'nmr_dt',
            'H',
            'R',
            'G',
            'Hp',
            'rrc',
            'A',
            'B',
        ]

    def test_the_call_site_broadcast_has_exactly_one_element_per_parameter(self):
        """Read out of diels_alder_spec.py, so the two cannot drift apart."""
        import inspect

        node = _parfor_call_node()
        assert len(node.args) == 3
        assert isinstance(node.args[2], ast.Tuple)
        assert len(node.args[2].elts) == len(inspect.signature(diels_alder_fid).parameters) - 1

    def test_the_call_site_passes_no_reduction_and_no_initial(self):
        """An index-assign site takes NEITHER: parfor returns the plain list,
        and _grumble refuses initial= without reduction=."""
        node = _parfor_call_node()
        assert [keyword.arg for keyword in node.keywords] == []

    def test_initial_without_reduction_is_refused(self):
        """Guard on the premise for the line above."""
        with pytest.raises(ValueError, match='initial argument is meaningless without a reduction'):
            parfor(_ordered_algorithm, range(2), ([1, 2],), serial=True, initial=0)

    def test_the_call_site_still_hands_over_the_rate_constant(self):
        """The ninth broadcast element is the name `rrc`, matching the .m's
        rate constant."""
        node = _parfor_call_node()
        element = node.args[2].elts[8]
        assert isinstance(element, ast.Name)
        assert element.id == 'rrc'

    def test_the_call_site_broadcasts_the_parameters_in_order(self):
        """Arity is not identity, and this tuple has two same-typed pairs in it.

        `H`/`R` are adjacent operators and `A`/`B` adjacent interpolants, and
        neither swap is self-cancelling: `diels_alder_spec.m` builds
        `L=H+1i*R`, so the two enter with different coefficients, and its edge
        generators pair `B(t)` with `G{1}` and `A(t)` with `G{2}`. A
        transposition of either pair runs to completion and changes every point
        of every FID, so the identity of every slot has to be asserted, not the
        count. The `rrc` slot above is one element of the same list, kept
        separately because it carries the rate constant.
        """
        import inspect

        node = _parfor_call_node()
        assert [ast.unparse(element) for element in node.args[2].elts] == (
            list(inspect.signature(diels_alder_fid).parameters)[1:]
        )

    def test_each_acquisition_is_its_time_and_its_one_column_of_the_trajectory(self):
        """`parfor n=0:8` with `eta=chem_traj(:,chem_time_grid==n)`: on the example's own grid, where
        every acquisition second is a grid point, item n is n and the N x 1 column at that point."""
        items, _ = _call_site_values(EXAMPLE_TRAJ, EXAMPLE_TIME_GRID)
        assert len(items) == 9
        assert all(isinstance(item, tuple) and len(item) == 2 for item in items)
        for number, (n, eta) in enumerate(items):
            column = int(np.flatnonzero(EXAMPLE_TIME_GRID == number)[0])
            assert n == number
            assert eta.shape == (2, 1)
            assert np.array_equal(eta, EXAMPLE_TRAJ[:, [column]])

    def test_an_off_grid_acquisition_time_still_selects_a_column(self):
        """The .m's `chem_time_grid==n` is an EXACT match; the Python takes the nearest column, which is what
        makes a grid that misses an acquisition second not raise. Correcting it is a parity decision, not a
        parallelisation one."""
        off_grid = CHEM_TIME_GRID + 0.125
        assert not np.any(off_grid == 1)
        items, _ = _call_site_values(CHEM_TRAJ, off_grid)
        assert [n for n, _ in items[:3]] == [0, 1, 2]
        assert [np.array_equal(eta, CHEM_TRAJ[:, [column]]) for (_, eta), column in zip(items[:3], [0, 2, 4])] == (
            [True] * 3
        )

    def test_the_broadcast_holds_neither_the_trajectory_nor_its_time_grid(self):
        """The broadcast goes to every worker, and no acquisition reads more of the trajectory than its own
        column, which its item carries."""
        node = _parfor_call_node()
        names = {name.id for element in node.args[2].elts for name in ast.walk(element) if isinstance(name, ast.Name)}
        assert 'chem_traj' not in names
        assert 'chem_time_grid' not in names
        _, broadcast = _call_site_values(EXAMPLE_TRAJ, EXAMPLE_TIME_GRID)
        assert not any(element is EXAMPLE_TRAJ or element is EXAMPLE_TIME_GRID for element in broadcast)

    def test_what_is_sent_does_not_grow_with_the_trajectory(self):
        """Pickled, the broadcast and every item are the same size over a 5-point trajectory and over the
        example's 101-point one: a worker is sent one column for each acquisition it runs."""
        short_items, short_broadcast = _call_site_values(CHEM_TRAJ, CHEM_TIME_GRID)
        long_items, long_broadcast = _call_site_values(EXAMPLE_TRAJ, EXAMPLE_TIME_GRID)
        assert len(pickle.dumps(long_broadcast)) == len(pickle.dumps(short_broadcast))
        assert [len(pickle.dumps(item)) for item in long_items] == [len(pickle.dumps(item)) for item in short_items]
        assert max(len(pickle.dumps(item)) for item in long_items) < len(pickle.dumps(EXAMPLE_TRAJ)) // 10

    def test_the_body_takes_what_the_call_site_hands_it(self, recorded):
        """The real body on every item and the broadcast of the call as written: each acquisition pulses the
        column of its own item."""
        items, broadcast = _call_site_values(EXAMPLE_TRAJ, EXAMPLE_TIME_GRID)
        for number, item in enumerate(items):
            recorded['step'].clear()
            fid = diels_alder_fid(item, *broadcast)
            _, pulse_operator, rho, _ = recorded['step'][0]
            assert pulse_operator is Hy
            assert np.array_equal(rho, EXAMPLE_TRAJ[:, [10 * number]])
            assert fid.shape == (NSTEPS + 1,)

    def test_the_plain_list_comes_back_in_item_order(self):
        """`fids{n+1}` over `parfor n=0:8`, with no compaction, then cell2mat:
        row n of the spectrum is labelled with acquisition second n, so a
        permutation would mislabel the waterfall rather than raise."""
        values = [np.full(3, n + 1, dtype=complex) for n in range(5)]
        collected = parfor(_ordered_algorithm, range(len(values)), (values,), serial=True)
        assert [value[0] for value in collected] == [1, 2, 3, 4, 5]

    @needs_a_pool
    def test_both_paths_return_the_same_order(self):
        values = [np.full(3, n + 1, dtype=complex) for n in range(6)]
        serial = parfor(_ordered_algorithm, range(len(values)), (values,), serial=True)
        concurrent = parfor(_ordered_algorithm, range(len(values)), (values,), serial=False)
        assert all(np.array_equal(one, other) for one, other in zip(serial, concurrent))

    def test_the_module_holds_exactly_one_public_function(self):
        """One function per distinct .m loop-body text.

        Defined HERE, not merely present: `hdot`, `report` and `step` are
        imported into this module's namespace and are public callables in it,
        so a membership test would read as 'exactly one' while accepting a
        second loop body added beside this one. `__module__` is what separates
        the definitions from the imports.
        """
        defined_here = sorted(
            name
            for name, value in vars(module).items()
            if not name.startswith('_')
            and isinstance(value, types.FunctionType)
            and value.__module__ == module.__name__
        )
        assert defined_here == ['diels_alder_fid']
        assert 'reacting_fid' not in vars(module)


def _dense(operand):
    """Whatever the kernel handed back, as a dense array; a list elementwise."""
    if isinstance(operand, list):
        return [_dense(element) for element in operand]
    return np.asarray(operand.toarray() if sps.issparse(operand) else operand)


class _SummingDeviceSparse(DeviceSparse):
    """The stand-in device sparse matrix, with the sum of two device sparse matrices that CuPy's sparse matrices
    have. A host operand is refused, as CuPy refuses it. A NumPy 0-d array as a factor is refused too, which is
    stricter than CuPy, whose own product declines it and leaves it to NumPy's reflected product: the body passes
    a Python float, so a 0-d array reaching a device product here is a change in the body."""

    def __add__(self, other):
        if not isinstance(other, DeviceSparse):
            raise TypeError(f'Unsupported type {type(other)}')
        return _SummingDeviceSparse(self.matrix + other.matrix)

    __radd__ = __add__

    def __mul__(self, other):
        return _SummingDeviceSparse(DeviceSparse.__mul__(self, other).matrix)

    __rmul__ = __mul__


class _SummingDeviceBackend(DeviceBackend):
    """The stand-in GPU backend, uploading a sparse matrix as a _SummingDeviceSparse."""

    def to_gpu(self, x):
        if sps.issparse(x):
            return _SummingDeviceSparse(x)
        return super().to_gpu(x)


def _install_summing_device_backend(monkeypatch):
    """Make the summing stand-in the active backend for one test, and return it."""
    backend = _SummingDeviceBackend()
    monkeypatch.setattr('spintropy.kernel.backend._active_backend', backend)
    return backend


@pytest.fixture(scope='module')
def small_system():
    """A 4-spin sphten-liouv system laid out as the example's chemistry is.

    Two one-spin reactants and a two-spin adduct that takes both of their
    spins, so `react_gen` gives the two-element generator pair the body reads
    as `G[0]` and `G[1]`. Every operator and state is built by the kernel
    functions the example calls, so each one has the type it has in the real
    run -- in particular `Hp`, which `state()` returns as a sparse column.
    """
    sys = {'isotopes': ['1H'] * 4, 'magnet': 14.1, 'output': 'hush'}
    couplings = np.zeros((4, 4))
    couplings[2, 3] = 7.0
    inter = {
        'zeeman': {'scalar': [1.0, 2.0, 3.0, 4.0]},
        'coupling': {'scalar': couplings.tolist()},
        'chem': {'parts': [[0], [1], [2, 3]], 'concs': [1, 1, 1]},
        'relaxation': ['t1_t2'],
        'r1_rates': [1.0, 2.0, 3.0, 4.0],
        'r2_rates': [5.0, 6.0, 7.0, 8.0],
        'equilibrium': 'zero',
        'rlx_keep': 'secular',
    }
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    G = react_gen(spin_system, {'reactants': [0, 1], 'products': 2, 'matching': np.array([[0, 2], [1, 3]])})
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    R = relaxation(spin_system)
    Hy = operator(spin_system, 'Ly', '1H')
    Hp = state(spin_system, 'L+', '1H')

    # The trajectory as diels_alder_spec builds it: a dense complex column per
    # point of the chemistry grid, each one different so that the selection shows
    parts = spin_system['chem']['parts']
    eta = state(spin_system, 'Lz', parts[0]) + 0.5 * state(spin_system, 'Lz', parts[1])
    chem_time_grid = np.linspace(0, 10, 101)
    chem_traj = np.zeros((eta.shape[0], chem_time_grid.size), dtype=complex)
    for column in range(chem_time_grid.size):
        chem_traj[:, [column]] = (1.0 - column / 200.0) * eta.toarray()

    return {
        'spin_system': spin_system,
        'G': G,
        'H': H,
        'R': R,
        'Hy': Hy,
        'Hp': Hp,
        'chem_traj': chem_traj,
        'chem_time_grid': chem_time_grid,
    }


class TestTheBodyRunsOnTheTypesTheExampleHandsIt:
    """The real `step()` and `hdot()`, no stand-ins."""

    NSTEPS = 8
    NMR_DT = 1.0 / 4000.0
    CONC_A = 0.5
    CONC_B = 0.25

    def _flat(self, small_system, value):
        """A flat Akima interpolant over the chemistry grid, as the example builds A and B."""
        grid = small_system['chem_time_grid']
        return Akima1DInterpolator(grid, np.full(grid.size, value))

    def _acquisition(self, small_system, n):
        """The item of the acquisition at n seconds: n and the N x 1 column of the trajectory at that grid point."""
        column = int(np.flatnonzero(small_system['chem_time_grid'] == n)[0])
        return n, small_system['chem_traj'][:, [column]]

    def _acquire(self, small_system, n, sparse=False):
        """One real call of the body, with the item and the broadcast the example builds. With `sparse`, H and R
        arrive as CSC matrices, as `hamiltonian()` and `relaxation()` return them at the example's size; at this
        fixture's size they return dense arrays."""
        H, R = small_system['H'], small_system['R']
        if sparse:
            H, R = sps.csc_matrix(H), sps.csc_matrix(R)
        return diels_alder_fid(
            self._acquisition(small_system, n),
            small_system['spin_system'],
            small_system['Hy'],
            {'nsteps': self.NSTEPS},
            self.NMR_DT,
            H,
            R,
            small_system['G'],
            small_system['Hp'],
            RATE_CONSTANT,
            self._flat(small_system, self.CONC_A),
            self._flat(small_system, self.CONC_B),
        )

    @needs_a_pool
    def test_the_pool_gives_the_serial_fids_from_the_items(self, small_system):
        """Three acquisitions through the real parfor, each item its second and its one column: the workers
        return the FIDs of the serial path, bit for bit and in item order, and each is the direct call's. The
        serial path hands the body the client's own items, and they come back as they went."""
        acquisitions = [self._acquisition(small_system, n) for n in (0, 1, 3)]
        broadcast = (
            small_system['spin_system'],
            small_system['Hy'],
            {'nsteps': self.NSTEPS},
            self.NMR_DT,
            small_system['H'],
            small_system['R'],
            small_system['G'],
            small_system['Hp'],
            RATE_CONSTANT,
            self._flat(small_system, self.CONC_A),
            self._flat(small_system, self.CONC_B),
        )
        in_process = parfor(diels_alder_fid, acquisitions, broadcast, serial=True)
        in_workers = parfor(diels_alder_fid, acquisitions, broadcast, serial=False)
        assert len(in_process) == len(in_workers) == 3
        assert all(one.tobytes() == other.tobytes() for one, other in zip(in_process, in_workers))
        assert all(fid.tobytes() == self._acquire(small_system, n).tobytes() for fid, n in zip(in_process, (0, 1, 3)))
        assert in_process[0].tobytes() != in_process[1].tobytes()
        for (_, column), n in zip(acquisitions, (0, 1, 3)):
            assert column.tobytes() == self._acquisition(small_system, n)[1].tobytes()

    def test_the_operands_of_hdot_are_what_the_example_gives_it(self, small_system):
        """The premise: `state()` hands the body a sparse N x 1 column."""
        Hp = small_system['Hp']
        assert sps.issparse(Hp)
        assert Hp.shape == (small_system['chem_traj'].shape[0], 1)

    def test_the_fid_is_the_exact_exponential_readout(self, small_system):
        """The .m's acquisition loop in closed form, with flat concentrations.

        With A and B constant, the .m's F_L and F_R are the same matrix
        F = H + 1i*R + 1i*rrc*(G1*B + A*G2), and the two-point Lie step over
        nmr_dt is then exactly expm(-1i*F*nmr_dt). The excitation pulse is
        expm(-1i*Hy*pi/2), and every readout is hdot(coil,eta), the Frobenius
        product of two N x 1 columns.
        """
        n = 1
        fid = self._acquire(small_system, n)

        H, R, G = (_dense(small_system[name]) for name in ('H', 'R', 'G'))
        F = H + 1j * R + 1j * RATE_CONSTANT * (G[0] * self.CONC_B + self.CONC_A * G[1])
        column = int(np.argmin(np.abs(small_system['chem_time_grid'] - n)))
        rho = expm(-1j * _dense(small_system['Hy']) * np.pi / 2) @ small_system['chem_traj'][:, [column]]
        propagator = expm(-1j * F * self.NMR_DT)
        coil = _dense(small_system['Hp'])
        expected = []
        for _ in range(self.NSTEPS + 1):
            expected.append(np.vdot(coil, rho))
            rho = propagator @ rho

        assert fid.shape == (self.NSTEPS + 1,)
        np.testing.assert_allclose(fid, np.array(expected), rtol=1e-10, atol=1e-12)
        assert np.max(np.abs(fid)) > 0.1

    def test_a_device_state_gives_the_host_fid_with_the_coil_and_buffer_on_the_device(self, small_system, monkeypatch):
        """Under 'gpu', `step()` returns the state on the device. `diels_alder_spec.m` moves the coil and the FID
        buffer there and gathers the FID once, at return; diels_alder_fid does the same, with the coil as a dense
        column, and the FID it returns is a host array equal to the host run's to rounding. Not exactly: the dense
        device coil takes hdot's dense sum where the host run's sparse coil takes its stored-entry sum, in another
        order."""
        n = 1
        host = self._acquire(small_system, n, sparse=True)
        _install_summing_device_backend(monkeypatch)
        monkeypatch.setattr(module, 'step', device_step(module.step))
        readouts = []
        host_hdot = module.hdot

        def recording_hdot(coil, eta):
            readouts.append((type(coil).__name__, type(eta).__name__))
            return host_hdot(coil, eta)

        monkeypatch.setattr(module, 'hdot', recording_hdot)
        device = self._acquire(small_system, n, sparse=True)
        assert type(device) is np.ndarray
        np.testing.assert_allclose(device, host, rtol=1e-14, atol=1e-15)
        assert readouts == [('DeviceArray', 'DeviceArray')] * (self.NSTEPS + 1)

    def test_the_generators_go_to_the_device_once_and_step_receives_them_there(self, small_system, monkeypatch):
        """`diels_alder_spec.m` uploads `H+1i*R`, `G{1}` and `G{2}` once, before the step loop, and builds both edge
        generators from them on the device, so `step()` receives device generators and uploads nothing. The body's
        sparse uploads are counted, and are three for the eight steps; every two-point Lie step receives two device
        matrices; and the FID is the host run's, to rounding."""
        n = 1
        host = self._acquire(small_system, n, sparse=True)
        _install_summing_device_backend(monkeypatch)
        stepped = device_step(module.step)
        host_to_gpu = module.to_gpu
        sparse_uploads = []
        lie_generators = []

        def counting_to_gpu(value):
            if sps.issparse(value):
                sparse_uploads.append(value.shape)
            return host_to_gpu(value)

        def recording_step(spin_system, generator, rho, time_step):
            if isinstance(generator, list):
                lie_generators.append([isinstance(element, DeviceSparse) for element in generator])
            return stepped(spin_system, generator, rho, time_step)

        monkeypatch.setattr(module, 'to_gpu', counting_to_gpu)
        monkeypatch.setattr(module, 'step', recording_step)
        device = self._acquire(small_system, n, sparse=True)
        dimension = small_system['chem_traj'].shape[0]
        assert lie_generators == [[True, True]] * self.NSTEPS
        assert sparse_uploads == [(dimension, dimension)] * 3
        np.testing.assert_allclose(device, host, rtol=1e-14, atol=1e-15)

    def test_a_concentration_reaches_the_device_generators_as_a_host_scalar(self, small_system, monkeypatch):
        """The Akima interpolants return 0-d NumPy arrays, where the `.m`'s `B(timing_grid(k))` is a host scalar,
        and the body hands the device generators `float()` of it. The stand-in refuses a 0-d factor and takes its
        `float()`, so the placement test above, whose interpolants are Akima ones, fails if a 0-d array ever
        reaches a device product. Both premises are asserted here."""
        interpolant = self._flat(small_system, self.CONC_B)
        value = interpolant(0.5)
        assert isinstance(value, np.ndarray) and value.ndim == 0
        _install_summing_device_backend(monkeypatch)
        with pytest.raises(TypeError):
            _SummingDeviceSparse(small_system['G'][0]) * value
        assert isinstance(_SummingDeviceSparse(small_system['G'][0]) * float(value), DeviceSparse)

    @pytest.mark.parametrize('sparse', [False, True], ids=['dense-H-and-R', 'sparse-H-and-R'])
    def test_on_a_cuda_device_the_generators_are_built_there_and_the_fid_is_the_host_one(
        self, small_system, monkeypatch, sparse
    ):
        """The same placement with CuPy's own arrays, on a GPU node; skipped elsewhere. `diels_alder_spec.m` uploads
        the generators once and builds the edge generators on the device. With dense H and R (this fixture's size)
        `L` is a dense device array, and CuPy adds a sparse device matrix to it; with sparse ones it is a sparse
        device matrix. Either way `step()` receives device generators, and the FID is the host run's to rounding:
        the device sums in another order."""
        n = 1
        host = self._acquire(small_system, n, sparse=sparse)
        install_cupy_backend(monkeypatch)
        spin_system = dict(small_system['spin_system'])
        spin_system['sys'] = dict(spin_system['sys'])
        spin_system['sys']['enable'] = list(spin_system['sys'].get('enable', [])) + ['gpu']
        monkeypatch.setitem(small_system, 'spin_system', spin_system)
        real_step = module.step
        lie_generators = []

        def recording_step(spin_system_arg, generator, rho, time_step):
            if isinstance(generator, list):
                lie_generators.append([bool(is_gpu(element)) for element in generator])
            return real_step(spin_system_arg, generator, rho, time_step)

        monkeypatch.setattr(module, 'step', recording_step)
        device = self._acquire(small_system, n, sparse=sparse)
        assert type(device) is np.ndarray
        assert lie_generators == [[True, True]] * self.NSTEPS
        np.testing.assert_allclose(device, host, rtol=1e-10, atol=1e-13)
