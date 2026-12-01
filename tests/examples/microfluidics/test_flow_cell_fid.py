"""Contract tests for examples/microfluidics/flow_cell_fid.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `step()`, `hdot()` and `flow_gen()` are tested elsewhere, and one
real item is a 1024-step acquisition against a mesh-sized state space -- but
that the body and everything the call site broadcasts to it
**survive the transport parfor needs**.

The second property is the dereference. reacting_flow_nmr.m opens
`parfor j=1:numel(n_vals)` and then does `n=n_vals(j)` INSIDE the body, so
the item is a position in n_vals and not a chemistry step. A body that read
`chem_time_grid[j]` would start every acquisition from the wrong time and
would still run to completion, so the dereference is asserted directly, with
`step`, `hdot` and `report` replaced by stand-ins so that no simulation runs.

The third property is the spatial structure, which is what keeps this body
separate from reacting_fid beside it: the state is assembled cell by cell over
the Voronoi mesh, the kinetics generator is block diagonal over the same
cells, and the evolution generator carries a flow term the other body does
not have.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, including the four lists of
  per-cell interpolants, which are the elements that look like they should not;
- the item is dereferenced through n_vals, so the acquisition starts at
  chem_time_grid[n_vals[j]] and not at chem_time_grid[j];
- cell m's block is built from cell m's interpolants, in all four substances;
- the kinetics generator is block diagonal with one block per cell, and each
  block carries both reaction channels with its own concentrations;
- C and D enter the initial condition and NOT the kinetics generator, as
  reacting_flow_nmr.m's kinetics generator has it;
- the flow term is present in F_L and F_R -- a body that dropped it would run;
- the right interval edge is evaluated one grid point after the left one --
  pinned by the exact identity F_R(step k) == F_L(step k+1);
- `ncells` comes from the argument, not from spin_system -- pinned with a
  spin_system whose mesh claims a DIFFERENT cell count, so the two readings
  disagree instead of coinciding;
- the returned FID is complex and one point longer than nsteps, because the
  call site's np.array() takes its dtype from here;
- the call site broadcasts the parameters IN ORDER -- arity alone accepts any
  permutation of a tuple with four adjacent same-typed pairs in it;
- the call site passes NO reduction and NO initial, and parfor returns the
  list in item order -- the append the .m's fids{j} amounts to;
- a lambda written in the body's place is still refused -- the guard on the
  premise;
- the per-cell states are stacked the way `cell2mat` stacks them.
  `LzA`..`LzD` are what `state()` returns in `sphten-liouv`, sparse N x 1
  columns, so every per-cell block is one too, and reacting_flow_nmr.m's
  `eta=cell2mat(eta)` stacks them into one (ncells*N) x 1 column.
  `np.concatenate` raises on sparse matrices, and dense 1-D stand-ins would
  hide that, so the stand-ins here are the example's own types;
- the body runs with the REAL `step()` and `hdot()` on those types, and with
  flat concentrations the two interval edges coincide, so the whole FID has a
  closed form to be checked against.

Coverage: the transport contract, the dereference, the per-cell assembly and
the state types on the real path.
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

from conftest import needs_a_pool
from spintropy import (
    Opium,
    Polyadic,
    assume,
    basis,
    create,
    hamiltonian,
    operator,
    parfor,
    react_gen,
    relaxation,
    state,
)
from spintropy.examples.microfluidics import flow_cell_fid as module
from spintropy.examples.microfluidics.flow_cell_fid import flow_cell_fid
from spintropy.kernel.utilities import parallel

# Exact binary fractions throughout, so that every assertion below can be an
# equality rather than a tolerance: the point of the tests is which factor
# lands in which cell, and a tolerance would hide a swap of two near values.
NCELLS = 3
DIM = 4
NSTEPS = 3
NMR_DT = 0.25
K1 = 0.5
K2 = 0.25

CHEM_TIME_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

# The starting points, deliberately not equal to their own positions, so that
# a body that forgot the dereference reads a different time
N_VALS = [1, 3]

# Four disjoint unit states, so that a cell's block of eta reads off as the
# four concentrations in that cell -- sparse columns, as state() returns them
LZA = sps.csc_matrix(np.eye(DIM)[:, [0]])
LZB = sps.csc_matrix(np.eye(DIM)[:, [1]])
LZC = sps.csc_matrix(np.eye(DIM)[:, [2]])
LZD = sps.csc_matrix(np.eye(DIM)[:, [3]])

# Four disjoint single-entry generators, so that the four terms of the .m's
# K_L land in four distinguishable elements of each block
G1 = [np.zeros((DIM, DIM)), np.zeros((DIM, DIM))]
G2 = [np.zeros((DIM, DIM)), np.zeros((DIM, DIM))]
G1[0][0, 0] = 1.0
G1[1][0, 1] = 1.0
G2[0][1, 0] = 1.0
G2[1][1, 1] = 1.0

# The background generators, over the whole mesh-sized space. F is put on an
# off-diagonal so that a body which dropped the flow term, or confused it with
# the relaxation term, cannot pass.
FULL = NCELLS * DIM
H = sps.diags(np.arange(1.0, FULL + 1.0)).tocsr()
F = (3.0 * sps.eye(FULL, k=1)).tocsr()
R = (0.5 * sps.eye(FULL)).tocsr()

Ly = np.eye(FULL)

# The detection state as the .m builds it, a sparse (ncells*N) x 1 column
COIL = sps.csc_matrix(np.ones((FULL, 1)))


class _Concentration:
    """A picklable per-cell concentration, `offset + slope*t`.

    A class rather than a closure because every element of a parfor broadcast
    must pickle by name, and the real site's Akima1DInterpolator objects do.
    """

    def __init__(self, offset: float, slope: float) -> None:
        self.offset = offset
        self.slope = slope

    def __call__(self, t):
        return self.offset + self.slope * t


def _flat(first: float):
    """One constant concentration per cell, each cell a different value."""
    return [_Concentration(first + 0.5 * m, 0.0) for m in range(NCELLS)]


def _ramp(first: float):
    """One moving concentration per cell, each cell a different slope."""
    return [_Concentration(first + 0.5 * m, 0.25 * (m + 1)) for m in range(NCELLS)]


def _zero():
    """A substance that is absent from every cell."""
    return [_Concentration(0.0, 0.0) for _ in range(NCELLS)]


FLAT = (_flat(1.0), _flat(3.0), _flat(5.0), _flat(7.0))
RAMP = (_ramp(1.0), _ramp(3.0), _ramp(5.0), _ramp(7.0))
ZERO_CD = (FLAT[0], FLAT[1], _zero(), _zero())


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
        rho = rho.toarray() if sps.issparse(rho) else np.array(rho)
        seen['step'].append((spin_system, generator, rho, dt))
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


def _run(interps, j=1, k1=K1, k2=K2, spin_system=None):
    """One call of the body, with the whole broadcast spelled out."""
    a_interp, b_interp, c_interp, d_interp = interps
    return flow_cell_fid(
        j,
        N_VALS,
        {'sys': {'output': 'hush'}} if spin_system is None else spin_system,
        NCELLS,
        CHEM_TIME_GRID,
        a_interp,
        LZA,
        b_interp,
        LZB,
        c_interp,
        LZC,
        d_interp,
        LZD,
        Ly,
        {'nsteps': NSTEPS},
        NMR_DT,
        COIL,
        k1,
        G1,
        k2,
        G2,
        H,
        F,
        R,
    )


def _expected_eta(interps, start_time):
    """The .m's initial condition, read off.

    With the four states disjoint unit vectors, cell m's block is simply the
    four concentrations in cell m -- so this is a different arrangement of the
    same arithmetic rather than a copy of the body's text.
    """
    a_interp, b_interp, c_interp, d_interp = interps
    blocks = [
        np.array([[family[m](start_time)] for family in (a_interp, b_interp, c_interp, d_interp)])
        for m in range(NCELLS)
    ]
    return np.vstack(blocks)


def _expected_kinetics(interps, t, k1=K1, k2=K2):
    """The .m's block diagonal K, read off.

    Cell m's block carries k1*B_m and k1*A_m in the first row and k2*B_m and
    k2*A_m in the second, because of the four disjoint generators. C and D do
    not appear: the .m's kinetics generator does not mention them.
    """
    a_interp, b_interp = interps[0], interps[1]
    kinetics = np.zeros((FULL, FULL), dtype=complex)
    for m in range(NCELLS):
        offset = m * DIM
        kinetics[offset + 0, offset + 0] = k1 * b_interp[m](t)
        kinetics[offset + 0, offset + 1] = k1 * a_interp[m](t)
        kinetics[offset + 1, offset + 0] = k2 * b_interp[m](t)
        kinetics[offset + 1, offset + 1] = k2 * a_interp[m](t)
    return kinetics


def _parfor_call_node():
    """The `parfor(...)` call in reacting_flow_nmr.py, read from its AST.

    The example is parsed rather than imported: what is asserted is what the
    file says, and importing it would drag in matplotlib for nothing.
    """
    path = Path(module.__file__).with_name('reacting_flow_nmr.py')
    tree = ast.parse(path.read_text(encoding='utf-8'), str(path))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == 'parfor'
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == 'flow_cell_fid'
    ]
    assert len(calls) == 1, f'expected exactly one parfor(flow_cell_fid, ...) in {path}, found {len(calls)}'
    return calls[0]


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(flow_cell_fid)) is flow_cell_fid

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert flow_cell_fid.__qualname__ == 'flow_cell_fid'
        assert flow_cell_fid.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The tuple reacting_flow_nmr.py hands parfor, at the example's own TYPES.

        Only the dimensions are shrunk. Two families of element here look like
        they should not pickle and both are built as the example builds them:

        - the four lists of Akima interpolants, which stand in for the .m's
          `griddedInterpolant` objects;
        - `Ly`, `H`, `F` and `R`, which the example wraps as `Polyadic` over
          `Opium`, as the .m wraps them in `polyadic` over `opium`. Those two
          classes are this project's own, so a substitute ndarray or csr_matrix
          here would leave their picklability asserted nowhere and this whole
          days-tier example would fail at the parfor call with a green suite.
        """
        import inspect

        grid = np.linspace(0.0, 2.0, 5)
        families = [[Akima1DInterpolator(grid, np.arange(5.0) + n) for _ in range(NCELLS)] for n in range(4)]
        coil_phantom = sps.diags(np.array([1.0, 0.0, 1.0]), 0, shape=(NCELLS, NCELLS))
        Ly_polyadic = Polyadic([[coil_phantom, np.eye(DIM)]])
        F_polyadic = Polyadic([[(3.0 * sps.eye(NCELLS, k=1)).tocsr(), Opium(DIM, 1)]])
        H_polyadic = Polyadic([[Opium(NCELLS, 1), sps.diags(np.arange(1.0, DIM + 1.0)).tocsr()]])
        R_polyadic = Polyadic([[Opium(NCELLS, 1), (0.5 * sps.eye(DIM)).tocsr()]])
        broadcast = (
            N_VALS,
            {'sys': {'output': 'hush'}},
            NCELLS,
            CHEM_TIME_GRID,
            families[0],
            LZA,
            families[1],
            LZB,
            families[2],
            LZC,
            families[3],
            LZD,
            Ly_polyadic,
            {'nsteps': NSTEPS},
            NMR_DT,
            COIL,
            K1,
            G1,
            K2,
            G2,
            H_polyadic,
            F_polyadic,
            R_polyadic,
        )

        # Guard on the substitution above: the four slots the example fills with a
        # Polyadic must still hold one here, located by name rather than by count.
        names = list(inspect.signature(flow_cell_fid).parameters)[1:]
        for polyadic_slot in ('Ly', 'H', 'F', 'R'):
            assert isinstance(broadcast[names.index(polyadic_slot)], Polyadic), polyadic_slot
        assert any(isinstance(element, Opium) for element in H_polyadic.cores[0])

        assert parallel._refuse_unpicklable(flow_cell_fid, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = (
            N_VALS,
            {},
            NCELLS,
            CHEM_TIME_GRID,
            [lambda t: 0.0],
            LZA,
            FLAT[1],
            LZB,
            FLAT[2],
            LZC,
            FLAT[3],
            LZD,
            Ly,
            {},
            NMR_DT,
            COIL,
            K1,
            G1,
            K2,
            G2,
            H,
            F,
            R,
        )
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(flow_cell_fid, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheDereferenceThroughNVals:
    """The .m does `n=n_vals(j)` inside the body."""

    def test_the_acquisition_starts_at_the_dereferenced_time(self, recorded):
        _run(RAMP, j=1)
        _, _, eta, _ = recorded['step'][0]
        assert np.array_equal(eta, _expected_eta(RAMP, CHEM_TIME_GRID[N_VALS[1]]))

    def test_it_does_not_start_at_the_item_itself(self, recorded):
        """The failure a body that forgot the dereference would make: it would
        run to completion and start every acquisition from the wrong time."""
        _run(RAMP, j=1)
        _, _, eta, _ = recorded['step'][0]
        assert not np.array_equal(eta, _expected_eta(RAMP, CHEM_TIME_GRID[1]))

    def test_every_item_of_n_vals_is_reachable(self, recorded):
        """Both starting points, so an off-by-one in the dereference shows."""
        for j, n_start in enumerate(N_VALS):
            recorded['step'].clear()
            _run(RAMP, j=j)
            _, _, eta, _ = recorded['step'][0]
            assert np.array_equal(eta, _expected_eta(RAMP, CHEM_TIME_GRID[n_start]))

    def test_the_timing_grid_opens_at_the_dereferenced_time(self, recorded):
        """`linspace(start_time, start_time+nsteps*nmr_dt, nsteps+1)`, so the
        first left interval edge is the generator at start_time."""
        _run(FLAT, j=1)
        _, generators, _, _ = recorded['step'][1]
        start_time = CHEM_TIME_GRID[N_VALS[1]]
        assert np.array_equal(
            (generators[0] - H - 1j * F - 1j * R).toarray(),
            1j * _expected_kinetics(FLAT, start_time),
        )


class TestThePerCellAssembly:
    """The spatial structure that keeps this body apart from reacting_fid."""

    def test_the_initial_condition_has_one_block_per_cell(self, recorded):
        """`eta=cell2mat(eta)` of a column cell of N x 1 blocks is one
        (ncells*N) x 1 column, with cell 0's block on top."""
        _run(FLAT)
        _, _, eta, _ = recorded['step'][0]
        assert eta.shape == (NCELLS * DIM, 1)

    def test_each_block_uses_its_own_cell_interpolants(self, recorded):
        """A body that read cell 0 everywhere would give three equal blocks."""
        _run(FLAT)
        _, _, eta, _ = recorded['step'][0]
        blocks = eta.reshape(NCELLS, DIM)
        assert np.array_equal(eta, _expected_eta(FLAT, CHEM_TIME_GRID[N_VALS[1]]))
        assert not np.array_equal(blocks[0], blocks[1])
        assert not np.array_equal(blocks[1], blocks[2])

    def test_all_four_substances_enter_the_initial_condition(self, recorded):
        """`A{k}*LzA + B{k}*LzB + C{k}*LzC + D{k}*LzD` -- four terms, not two."""
        _run(FLAT)
        _, _, with_cd, _ = recorded['step'][0]
        recorded['step'].clear()
        _run(ZERO_CD)
        _, _, without_cd, _ = recorded['step'][0]
        assert not np.array_equal(with_cd, without_cd)
        difference = (with_cd - without_cd).reshape(NCELLS, DIM)
        assert np.array_equal(difference[:, :2], np.zeros((NCELLS, 2)))
        assert np.all(difference[:, 2:] > 0.0)

    def test_the_kinetics_generator_is_block_diagonal_over_the_cells(self, recorded):
        _run(FLAT)
        _, generators, _, _ = recorded['step'][1]
        kinetics = (generators[0] - H - 1j * F - 1j * R).toarray()
        expected = 1j * _expected_kinetics(FLAT, CHEM_TIME_GRID[N_VALS[1]])
        assert np.array_equal(kinetics, expected)

    def test_only_A_and_B_enter_the_kinetics_generator(self, recorded):
        """The .m's kinetics generator mentions A and B and never C or D, even
        though all four are broadcast for the initial condition."""
        _run(FLAT)
        _, with_cd, _, _ = recorded['step'][1]
        recorded['step'].clear()
        _run(ZERO_CD)
        _, without_cd, _, _ = recorded['step'][1]
        assert np.array_equal(with_cd[0].toarray(), without_cd[0].toarray())
        assert np.array_equal(with_cd[1].toarray(), without_cd[1].toarray())

    def test_both_reaction_channels_reach_every_block(self, recorded):
        """k1 and k2 differ by a factor two, so a channel read into the wrong
        slot cannot pass."""
        _run(FLAT)
        _, generators, _, _ = recorded['step'][1]
        kinetics = (generators[0] - H - 1j * F - 1j * R).toarray()
        start_time = CHEM_TIME_GRID[N_VALS[1]]
        for m in range(NCELLS):
            offset = m * DIM
            assert kinetics[offset, offset] == 1j * K1 * FLAT[1][m](start_time)
            assert kinetics[offset + 1, offset] == 1j * K2 * FLAT[1][m](start_time)
            assert kinetics[offset, offset] != kinetics[offset + 1, offset]

    def test_switching_off_both_rate_constants_leaves_the_background(self, recorded):
        """Every kinetics term carries a rate constant; none is a stray."""
        _run(FLAT, k1=0.0, k2=0.0)
        _, generators, _, _ = recorded['step'][1]
        background = (H + 1j * F + 1j * R).toarray()
        assert np.array_equal(generators[0].toarray(), background)
        assert np.array_equal(generators[1].toarray(), background)


class TestTheEvolutionGenerator:
    """`F_L=H+1i*F+1i*R+1i*K_L` -- four terms, and the flow one is easy to lose."""

    def test_the_flow_term_is_present(self, recorded):
        _run(FLAT)
        _, generators, _, _ = recorded['step'][1]
        without_flow = (H + 1j * R + 1j * sps.csr_matrix(_expected_kinetics(FLAT, CHEM_TIME_GRID[N_VALS[1]]))).toarray()
        assert not np.array_equal(generators[0].toarray(), without_flow)
        assert np.array_equal((generators[0].toarray() - without_flow), (1j * F).toarray())

    def test_the_right_edge_of_one_step_is_the_left_edge_of_the_next(self, recorded):
        """Both are the same expression at the same t, so this is exact.

        An off-by-one in either edge breaks it, and a body that used the same
        t for both edges breaks it too.
        """
        _run(RAMP)
        quadratures = recorded['step'][1:]
        assert len(quadratures) == NSTEPS
        for (_, this_step, _, _), (_, next_step, _, _) in zip(quadratures, quadratures[1:]):
            assert np.array_equal(this_step[1].toarray(), next_step[0].toarray())

    def test_the_two_edges_differ_when_the_concentrations_move(self, recorded):
        _run(RAMP)
        _, generators, _, _ = recorded['step'][1]
        assert not np.array_equal(generators[0].toarray(), generators[1].toarray())

    def test_the_quadrature_generators_arrive_as_a_two_element_list(self, recorded):
        """`step(spin_system,{F_L,F_R},eta,nmr_dt)` -- a pair, not a sum."""
        _run(FLAT)
        _, generators, _, dt = recorded['step'][1]
        assert isinstance(generators, list)
        assert len(generators) == 2
        assert dt == NMR_DT


class TestTheHoistedCellCount:
    """`ncells` is a separate argument, and that is deliberate."""

    def test_the_cell_count_comes_from_the_argument_and_not_from_the_mesh(self, recorded):
        """The .m reads spin_system.mesh.vor.ncells in three places (the initial
        condition's cell array, its loop, and the kinetics generator); the
        Python call site hoists it into an argument.

        A spin_system with no mesh only shows that the body does not crash --
        every other test in this file passes one. What tells the two readings
        apart is a spin_system whose mesh claims a DIFFERENT count, so that the
        argument and the mesh disagree and only one of them can be the source.
        A body that reached into the mesh would assemble two blocks instead of
        three and the state would come out the wrong length."""
        misleading = {'sys': {'output': 'hush'}, 'mesh': {'vor': {'ncells': NCELLS - 1}}}
        _run(FLAT, spin_system=misleading)
        _, _, eta, _ = recorded['step'][0]
        assert eta.shape == (NCELLS * DIM, 1)
        assert np.array_equal(eta, _expected_eta(FLAT, CHEM_TIME_GRID[N_VALS[1]]))

    def test_a_spin_system_with_no_mesh_at_all_still_runs(self, recorded):
        """The other half of the hoist: nothing in the body reaches for a mesh."""
        _run(FLAT, spin_system={'sys': {'output': 'hush'}})
        _, _, eta, _ = recorded['step'][0]
        assert eta.shape == (NCELLS * DIM, 1)

    def test_the_excitation_pulse_is_a_half_pi_with_the_coil_operator(self, recorded):
        _run(FLAT)
        spin_system, pulse_operator, _, angle = recorded['step'][0]
        assert pulse_operator is Ly
        assert angle == np.pi / 2
        assert spin_system == {'sys': {'output': 'hush'}}

    def test_the_progress_report_fires_once_per_time_step(self, recorded):
        """The .m reports inside the loop; it stays there."""
        _run(FLAT)
        assert recorded['report'] == NSTEPS


class TestTheReturnedFid:
    """The call site's np.array() takes its dtype and width from here."""

    def test_it_is_complex_and_one_point_longer_than_nsteps(self, recorded):
        fid = _run(FLAT)
        assert fid.shape == (NSTEPS + 1,)
        assert fid.dtype == complex

    def test_the_readout_happens_after_every_step_and_in_order(self, recorded):
        """The stand-in step() adds one to every element, so a FID that was
        read before its step, or read twice, shows up as a broken ramp."""
        fid = _run(FLAT)
        assert len(recorded['hdot']) == NSTEPS + 1
        assert np.array_equal(np.diff(np.real(fid)), np.full(NSTEPS, float(FULL)))

    def test_the_detection_state_is_the_one_broadcast(self, recorded):
        _run(FLAT)
        assert all(call[0] is COIL for call in recorded['hdot'])


class TestTheCallSite:
    """A drift here would be a TypeError days into a simulation."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(flow_cell_fid).parameters)
        assert names == [
            'j',
            'n_vals',
            'spin_system',
            'ncells',
            'chem_time_grid',
            'A_interp',
            'LzA',
            'B_interp',
            'LzB',
            'C_interp',
            'LzC',
            'D_interp',
            'LzD',
            'Ly',
            'parameters',
            'nmr_dt',
            'coil',
            'k1',
            'G1',
            'k2',
            'G2',
            'H',
            'F',
            'R',
        ]

    def test_the_call_site_broadcast_has_exactly_one_element_per_parameter(self):
        """Read out of reacting_flow_nmr.py, so the two cannot drift apart."""
        import inspect

        node = _parfor_call_node()
        assert len(node.args) == 3
        assert isinstance(node.args[2], ast.Tuple)
        assert len(node.args[2].elts) == len(inspect.signature(flow_cell_fid).parameters) - 1

    def test_the_call_site_broadcasts_the_parameters_in_order(self):
        """Arity is not identity, and this tuple is 23 positional elements long.

        Four adjacent groups of it are same-typed and therefore silently
        interchangeable: `k1`/`k2`, `G1`/`G2`, the four interpolant lists, and
        `H`/`F`/`R`, which are all three Polyadic. A transposition of any one
        pair runs to completion and changes every point of every FID. The .m
        fixes each pairing separately -- its rate constants say which is exo
        and which is endo, its kinetics generator says which generator each
        constant multiplies, its initial condition says which interpolant
        weights which Lz state, and its evolution generator orders the three
        background terms -- so what has to be asserted is the identity of every
        slot, not the count.
        """
        import inspect

        node = _parfor_call_node()
        assert [ast.unparse(element) for element in node.args[2].elts] == (
            list(inspect.signature(flow_cell_fid).parameters)[1:]
        )

    def test_the_call_site_passes_no_reduction_and_no_initial(self):
        """An index-assign site takes NEITHER: parfor returns the plain list,
        and _grumble refuses initial= without reduction=."""
        node = _parfor_call_node()
        assert [keyword.arg for keyword in node.keywords] == []

    def test_initial_without_reduction_is_refused(self):
        """Guard on the premise for the line above."""
        with pytest.raises(ValueError, match='initial argument is meaningless without a reduction'):
            parfor(_ordered_algorithm, range(2), ([1, 2],), serial=True, initial=0)

    def test_the_plain_list_comes_back_in_item_order(self):
        """`fids{j}` over `parfor j=1:numel(n_vals)`, compacted then cell2mat:
        row j of the spectrum is labelled with the chemistry time of starting
        point j, so a permutation would mislabel the waterfall rather than
        raise."""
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
        assert defined_here == ['flow_cell_fid']
        assert 'reacting_fid' not in vars(module)


def _dense(operand):
    """Whatever the kernel handed back, as a dense array; a list elementwise."""
    if isinstance(operand, list):
        return [_dense(element) for element in operand]
    return np.asarray(operand.toarray() if sps.issparse(operand) else operand)


class _Flat:
    """A picklable constant concentration, one per cell."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self, t):
        return self.value


@pytest.fixture(scope='module')
def small_flow_cell():
    """Three cells of a 6-spin sphten-liouv reacting system, built as the example builds them.

    Two one-spin reactants and two two-spin adducts, exo and endo, so the two
    `react_gen` calls give the generator pairs `G1` and `G2`, and the four
    `state()` calls give sparse N x 1 columns, as they do in the real run.
    The mesh-sized operators are the explicit Kronecker products the .m's
    `polyadic` objects stand for (the coil `Ly`, the detection state, `F` and
    `R`), held as sparse matrices: the Polyadic path of `step()` is not what
    this file tests. The coil phantom leaves the middle cell out of the coil.
    """
    sys = {'isotopes': ['1H'] * 6, 'magnet': 14.1, 'output': 'hush'}
    couplings = np.zeros((6, 6))
    couplings[2, 3] = 7.0
    couplings[4, 5] = 5.0
    inter = {
        'zeeman': {'scalar': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
        'coupling': {'scalar': couplings.tolist()},
        'chem': {'parts': [[0], [1], [2, 3], [4, 5]], 'concs': [1, 1, 1, 1]},
        'relaxation': ['t1_t2'],
        'r1_rates': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        'r2_rates': [5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        'equilibrium': 'zero',
        'rlx_keep': 'secular',
    }
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    parts = spin_system['chem']['parts']
    dimension = spin_system['bas']['basis'].shape[0]

    coil_ph = np.array([1.0, 0.0, 1.0])
    ncells = coil_ph.size
    GF = 0.5 * np.array([[-1.0, 1.0, 0.0], [1.0, -2.0, 1.0], [0.0, 1.0, -1.0]])
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    return {
        'spin_system': spin_system,
        'ncells': ncells,
        'Lz': [state(spin_system, 'Lz', part) for part in parts],
        'G1': react_gen(spin_system, {'reactants': [0, 1], 'products': 2, 'matching': np.array([[0, 2], [1, 3]])}),
        'G2': react_gen(spin_system, {'reactants': [0, 1], 'products': 3, 'matching': np.array([[0, 4], [1, 5]])}),
        'Ly': sps.kron(sps.diags(coil_ph), operator(spin_system, 'Ly', '1H'), format='csr'),
        'coil': sps.kron(coil_ph.reshape(-1, 1), state(spin_system, 'L+', '1H'), format='csc'),
        'H': sps.kron(sps.eye(ncells), H, format='csr'),
        'F': sps.kron(GF, sps.eye(dimension), format='csr'),
        'R': sps.kron(sps.eye(ncells), relaxation(spin_system), format='csr'),
    }


class TestTheBodyRunsOnTheTypesTheExampleHandsIt:
    """The real `step()` and `hdot()`, no stand-ins."""

    NSTEPS = 8
    NMR_DT = 1.0 / 3500.0
    RATE_1 = 0.5
    RATE_2 = 0.1
    N_VALS = [0, 25, 50]
    GRID = np.linspace(0.0, 10.0, 101)

    # Per-cell concentrations of A, B, C and D, different in every cell
    CONCENTRATIONS = (
        [0.5, 0.4, 0.3],
        [0.25, 0.35, 0.45],
        [0.1, 0.2, 0.3],
        [0.05, 0.15, 0.25],
    )

    def _acquire(self, small_flow_cell, j):
        """One real call of the body, with the broadcast the example builds."""
        families = [[_Flat(value) for value in family] for family in self.CONCENTRATIONS]
        LzA, LzB, LzC, LzD = small_flow_cell['Lz']
        return flow_cell_fid(
            j,
            self.N_VALS,
            small_flow_cell['spin_system'],
            small_flow_cell['ncells'],
            self.GRID,
            families[0],
            LzA,
            families[1],
            LzB,
            families[2],
            LzC,
            families[3],
            LzD,
            small_flow_cell['Ly'],
            {'nsteps': self.NSTEPS},
            self.NMR_DT,
            small_flow_cell['coil'],
            self.RATE_1,
            small_flow_cell['G1'],
            self.RATE_2,
            small_flow_cell['G2'],
            small_flow_cell['H'],
            small_flow_cell['F'],
            small_flow_cell['R'],
        )

    def test_the_parts_are_what_the_example_gives_the_body(self, small_flow_cell):
        """The premise: `state()` hands the body sparse N x 1 columns."""
        for Lz in small_flow_cell['Lz']:
            assert sps.issparse(Lz)
            assert Lz.shape[1] == 1
        coil = small_flow_cell['coil']
        assert coil.shape == (small_flow_cell['ncells'] * small_flow_cell['Lz'][0].shape[0], 1)

    def test_the_fid_is_the_exact_exponential_readout(self, small_flow_cell):
        """The .m's acquisition loop in closed form, with flat concentrations.

        The initial condition is `cell2mat` of the per-cell blocks.
        With every concentration constant, the .m's K_L and K_R are the same
        block diagonal K, so its F_L and F_R are the same matrix
        F = H + 1i*F + 1i*R + 1i*K and the two-point Lie step over nmr_dt is
        exactly expm(-1i*F*nmr_dt). The excitation pulse is expm(-1i*Ly*pi/2),
        and every readout is hdot(coil,eta), the Frobenius product of two
        (ncells*N) x 1 columns.
        """
        j = 1
        fid = self._acquire(small_flow_cell, j)

        A, B, C, D = self.CONCENTRATIONS
        LzA, LzB, LzC, LzD = _dense(small_flow_cell['Lz'])
        G1, G2 = _dense(small_flow_cell['G1']), _dense(small_flow_cell['G2'])
        ncells = small_flow_cell['ncells']
        eta = np.vstack([A[m] * LzA + B[m] * LzB + C[m] * LzC + D[m] * LzD for m in range(ncells)])
        blocks = [
            self.RATE_1 * (G1[0] * B[m] + A[m] * G1[1]) + self.RATE_2 * (G2[0] * B[m] + A[m] * G2[1])
            for m in range(ncells)
        ]
        K = _dense(sps.block_diag(blocks))
        generator = (
            _dense(small_flow_cell['H'])
            + 1j * _dense(small_flow_cell['F'])
            + 1j * _dense(small_flow_cell['R'])
            + 1j * K
        )
        rho = expm(-1j * _dense(small_flow_cell['Ly']) * np.pi / 2) @ eta
        propagator = expm(-1j * generator * self.NMR_DT)
        coil = _dense(small_flow_cell['coil'])
        expected = []
        for _ in range(self.NSTEPS + 1):
            expected.append(np.vdot(coil, rho))
            rho = propagator @ rho

        assert fid.shape == (self.NSTEPS + 1,)
        np.testing.assert_allclose(fid, np.array(expected), rtol=1e-10, atol=1e-12)
        assert np.max(np.abs(fid)) > 0.1
