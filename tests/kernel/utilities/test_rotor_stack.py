"""Serial-vs-parallel equivalence for the rotor_stack block loop.

Target: src/spintropy/kernel/utilities/rotor_stack.py

`rotor_stack.m`'s block loop is a bare `parfor n=1:(2*parameters.max_rank+1)` that builds
one Liouvillian (or Hamiltonian) block per discretised rotor position.
`rotor_stack()` runs it through the house `parfor()` motif with one module-level body,
`_rotor_stack_algorithm`, and that body is what most of these tests exercise
directly.

The claims pinned here:

- **The two paths give bit-identical blocks**, per rotor phase and in item
  order. The same body object runs serially and on the pool, so anything else
  would mean the motif has leaked state. Asserted with `np.array_equal`, not
  `allclose`: nothing about the body is order-dependent, so exact equality is
  the honest bar.
- **Every branch of the body is carried across and agrees on both paths** --
  `masframe` 'magnet' and 'rotor', the unknown-frame raise, and the
  `parameters['rframes']` interaction-representation loop, which the corpus
  never exercises (all seven reaching examples pass `rframes=[]`).
- **The body writes through to nothing.** `H` is the operand at risk:
  `rotor_stack.m` seeds the block with `L{n}=H` and then accumulates into it
  with `L{n}=L{n}+D(k,m)*Q{r}{k,m}` 34 times. In MATLAB that is copy-on-write; in Python
  `L_n = L_n + ...` must rebind rather than write in place, because an
  in-place `+=` into a broadcast sparse matrix would corrupt the serial path
  and leave the parallel path clean -- the path-dependent bug this motif exists
  to abolish. Asserted on both paths, dense and sparse.
- **The parallel path really forks, and really runs this module's code.** A
  stand-in for `clean_up` -- the body's last call, whose value the body returns
  -- reports the process id, so a silent serial fallback cannot pass as a green
  tick.
- **`rotor_stack()` end to end agrees with itself under `SPINTROPY_SERIAL=1`**,
  on a real two-spin `sphten-liouv` system, and its second output
  `rotor_phases` is the same on both paths.

- **The requested assumption set reaches the numerical frames.**
  `rotor_stack.m` applies `spin_system=assume(spin_system,assumptions)` once,
  before the Hamiltonian, so `rotframe` validates the frames against the set
  the caller asked for rather than against whatever the input object carried,
  and the caller's object is not assumed in place. The call comes after
  `grumble`, as in the `.m`.

The synthetic operands keep `wigner`, `fourdif` and `clean_up` real -- they are
microseconds at this size -- and replace only `rotframe`, which needs a full
`spin_system` the corpus never builds for this call.

Coverage: the `parfor` motif and the `assume()` call. Of `rotor_stack`'s `_grumble`, only its
first refusal (the missing `axis`) is made to fire here, by the test that pins it ahead of `assume()`.
Its other refusals and the physics of the Wigner composition are unverified here; the corpus examples
`dnp_solids/{solid_effect,cross_effect}_mas_{enlev,dynam}.py` and
`dnp_solids/steady_state/mas_dnp/*_mas_steady.py` are what exercise those.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool, worker_cannot_see_a_patch
from spintropy import assume, basis, create, fourdif, parfor, poolsize
from spintropy.kernel.utilities import rotor_stack as rotor_stack_module
from spintropy.kernel.utilities.rotor_stack import _cart2sph, _rotor_stack_algorithm, rotor_stack

# Parametrized tests guard only their serial=False case, so the serial half runs everywhere; the list is
# spelled out at each call site so that tests/crosscutting/test_parallel_path_coverage.py, which reads the
# decorator source, still sees the literal `True`

# Smallest operand set that still does the corpus's per-item work: two spherical ranks, so 3x3 + 5x5 = 34
# scaled adds per block, as the two-spin DNP examples produce; MAX_RANK=3 gives seven rotor phases, more
# than the two items a two-core mask needs to fork
MAX_RANK = 3
NITEMS = 2 * MAX_RANK + 1
DIM = 6

# The magic-angle spinning axis every reaching example uses
AXIS = np.array([np.sqrt(2 / 3), 0.0, np.sqrt(1 / 3)])

# Tolerances create() sets for a small system, which is all clean_up reads
TOLS = {'liouv_zero': 1e-10, 'small_matrix': 200, 'dense_matrix': 0.15}


def _dense_of(operand):
    """Dense ndarray view of a dense or sparse operand."""
    return operand.toarray() if sps.issparse(operand) else np.asarray(operand)


def _ramp(seed):
    """Deterministic DIM x DIM complex matrix, distinct for every seed."""
    values = np.arange(DIM * DIM, dtype=float).reshape(DIM, DIM)
    return (values + 3.0 * seed) * (1.0 + 0.25j) - 7.0 * seed


def _operands(flavour, masframe='magnet', rframes=()):
    """Build the broadcast tuple of rotor_stack.py's parfor() call site.

    'dense'  every operand a numpy array
    'sparse' H and every Q component scipy sparse, which is the flavour in
             which an in-place accumulation into H would go unnoticed
    """
    if flavour not in ('dense', 'sparse'):
        raise ValueError(f'unknown operand flavour: {flavour!r}')
    sparse = flavour == 'sparse'

    def wrap(matrix):
        return sps.csr_matrix(matrix) if sparse else matrix

    # The offset Hamiltonian the block is seeded with (L{n}=H in rotor_stack.m)
    H = wrap(_ramp(0))

    # Two spherical ranks, 3x3 and 5x5 grids of irreducible components,
    # every one distinct so that no two phases can agree by accident
    Q = []
    seed = 1
    for rank in (1, 2):
        grid = []
        for _k in range(2 * rank + 1):
            row = []
            for _m in range(2 * rank + 1):
                row.append(wrap(_ramp(seed)))
                seed += 1
            grid.append(row)
        Q.append(grid)

    # Carrier operators, one per requested rotating frame (C{n}=carrier(...) in rotor_stack.m)
    C = [wrap(_ramp(100 + n)) for n in range(len(rframes))]

    # Everything clean_up and the body read out of the spin system
    spin_system = {'sys': {'disable': [], 'output': 'hush'}, 'tols': dict(TOLS)}

    # The rotor geometry rotor_stack() computes before the loop
    parameters = {'orientation': [0.3, 0.7, 1.1], 'masframe': masframe, 'rframes': list(rframes)}
    rotor_phi, rotor_theta_sph, _ = _cart2sph(AXIS[0], AXIS[1], AXIS[2])
    rotor_theta = np.pi / 2 - rotor_theta_sph
    rotor_phases, _ = fourdif(NITEMS, 1)

    return H, Q, C, spin_system, parameters, rotor_phi, rotor_theta, rotor_phases


def _fake_rotframe(spin_system, H0, H, isotope, order):
    """Stand-in for rotframe: a deterministic, non-commuting linear map.

    Real `rotframe` needs a formalism, a magnet field and an assumption set,
    none of which the synthetic operands here carry. What the branch has to
    prove here is that it is carried across and runs identically on both
    paths, not that `intrep` is correct; the oracle
    `src/spintropy/tests/kernel/test_rotor_assume.py` drives the real one.
    """
    return H + 0.5 * H0


def _pid_clean_up(spin_system, a, nonzero_tol):
    """Stand-in for clean_up that reports which process ran the body.

    `clean_up` is the body's last call and the body returns its value, so
    patching it turns every block into the worker's process id.
    """
    return os.getpid()


def _pids_of(results):
    """Recover the process ids the patched clean_up encodes."""
    return {int(value) for value in results}


def _real_spin_system():
    """The two-spin electron/proton system every reaching example builds."""
    sys_dict = {'magnet': 9.403, 'isotopes': ['E', '1H'], 'output': 'hush'}
    inter = {
        'zeeman': {
            'eigs': [np.array([2.00614, 2.00194, 2.00988]), np.array([0.00, 0.00, 0.00])],
            'euler': [np.pi * np.array([253.6, 105.1, 123.8]) / 180, np.array([0.00, 0.00, 0.00])],
        },
        'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 3.00])],
    }
    spin_system = create(sys_dict, inter)
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _assumption_spy(seen):
    """Stand-in for rotframe that records the assumption set it was handed.

    It returns the block it was given, so the stack is still built and the
    record is the only thing the call leaves behind.
    """

    def spy(spin_system, H0, H, isotope, order):
        seen.append(spin_system['inter'].get('assumptions'))
        return H

    return spy


def _same(left, right):
    """Recursive equality over the dict/list/array trees a spin system is made of."""
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and list(left) == list(right)
            and all(_same(left[key], right[key]) for key in left)
        )
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if sps.issparse(left) or sps.issparse(right):
        return sps.issparse(left) and sps.issparse(right) and np.array_equal(left.toarray(), right.toarray())
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return np.array_equal(left, right)
    return type(left) is type(right) and left == right


def _real_parameters():
    """The stack-generation parameters of solid_effect_mas_dynam.py, shrunk."""
    return {
        'axis': AXIS.copy(),
        'rframes': [],
        'orientation': np.array([0.0, 0.0, 0.0]),
        'spins': ['E', '1H'],
        'masframe': 'magnet',
        'offset': [0, 0],
        'max_rank': MAX_RANK,
    }


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same blocks."""

    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_serial_and_parallel_blocks_are_identical(self, flavour):
        broadcast = _operands(flavour)
        serial = parfor(_rotor_stack_algorithm, range(NITEMS), broadcast, serial=True)
        concurrent = parfor(_rotor_stack_algorithm, range(NITEMS), broadcast, serial=False)
        assert len(serial) == len(concurrent) == NITEMS
        for n in range(NITEMS):
            assert _dense_of(serial[n]).shape == (DIM, DIM)
            assert np.array_equal(_dense_of(serial[n]), _dense_of(concurrent[n]))

    def test_every_rotor_phase_gives_a_different_block(self):
        """Guard the equivalence tests above: identical items would pass them trivially."""
        blocks = parfor(_rotor_stack_algorithm, range(NITEMS), _operands('dense'), serial=True)
        for n in range(1, NITEMS):
            assert not np.array_equal(_dense_of(blocks[0]), _dense_of(blocks[n]))

    def test_the_dense_and_sparse_flavours_agree(self):
        """Storage flavour is a choice about representation, not about arithmetic."""
        dense = parfor(_rotor_stack_algorithm, range(NITEMS), _operands('dense'), serial=True)
        sparse = parfor(_rotor_stack_algorithm, range(NITEMS), _operands('sparse'), serial=True)
        for n in range(NITEMS):
            assert np.allclose(_dense_of(dense[n]), _dense_of(sparse[n]), rtol=1e-12, atol=0.0)


class TestEveryBranchIsCarriedAcross:
    """rotor_stack.m's masframe switch and its rframes loop, each carried across on both paths."""

    @needs_a_pool
    @pytest.mark.parametrize('masframe', ['magnet', 'rotor'])
    def test_both_mas_frames_agree_on_both_paths(self, masframe):
        broadcast = _operands('dense', masframe=masframe)
        serial = parfor(_rotor_stack_algorithm, range(NITEMS), broadcast, serial=True)
        concurrent = parfor(_rotor_stack_algorithm, range(NITEMS), broadcast, serial=False)
        for n in range(NITEMS):
            assert np.array_equal(_dense_of(serial[n]), _dense_of(concurrent[n]))

    def test_the_two_mas_frames_give_different_answers(self):
        """rotor_stack.m's 'magnet' composition carries a D_lab2rot factor that 'rotor' does not."""
        magnet = parfor(_rotor_stack_algorithm, range(NITEMS), _operands('dense', masframe='magnet'), serial=True)
        rotor = parfor(_rotor_stack_algorithm, range(NITEMS), _operands('dense', masframe='rotor'), serial=True)
        assert not np.array_equal(_dense_of(magnet[0]), _dense_of(rotor[0]))

    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=needs_a_pool)])
    def test_an_unknown_mas_frame_bombs_out(self, serial):
        """rotor_stack.m's unknown-frame branch errors, and the traceback must cross the pool too.

        The serial=False case is guarded: an exception raised in a worker has to
        pickle and re-raise in the client, which is a different mechanism from
        raising here, and a serial fallback would not exercise it.
        """
        broadcast = _operands('dense', masframe='banana')
        with pytest.raises(ValueError, match='unknown MAS frame'):
            parfor(_rotor_stack_algorithm, range(NITEMS), broadcast, serial=serial)

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_rframes_loop_agrees_on_both_paths(self, monkeypatch):
        """No corpus example sets rframes; here the branch is proved on both paths.

        The oracle `src/spintropy/tests/kernel/test_rotor_assume.py` drives the
        same branch through the real rotframe and intrep, on either path.
        """
        monkeypatch.setattr(rotor_stack_module, 'rotframe', _fake_rotframe)
        rframes = [['13C', 2], ['14N', 3]]
        plain = _operands('dense')
        framed = _operands('dense', rframes=rframes)
        serial = parfor(_rotor_stack_algorithm, range(NITEMS), framed, serial=True)
        concurrent = parfor(_rotor_stack_algorithm, range(NITEMS), framed, serial=False)
        for n in range(NITEMS):
            assert np.array_equal(_dense_of(serial[n]), _dense_of(concurrent[n]))

        # The branch must actually have run: two rotframe calls change the block
        unframed = parfor(_rotor_stack_algorithm, range(NITEMS), plain, serial=True)
        assert not np.array_equal(_dense_of(serial[0]), _dense_of(unframed[0]))


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        monkeypatch.setattr(rotor_stack_module, 'clean_up', _pid_clean_up)
        pids = _pids_of(parfor(_rotor_stack_algorithm, range(NITEMS), _operands('dense'), serial=False))
        assert os.getpid() not in pids
        assert 1 <= len(pids) <= min(poolsize(), NITEMS)

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        monkeypatch.setattr(rotor_stack_module, 'clean_up', _pid_clean_up)
        pids = _pids_of(parfor(_rotor_stack_algorithm, range(NITEMS), _operands('dense'), serial=True))
        assert pids == {os.getpid()}

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_rotor_stack_itself_dispatches_to_workers(self, monkeypatch):
        """The end-to-end call, not just a hand-made parfor() of the same body."""
        monkeypatch.setattr(rotor_stack_module, 'clean_up', _pid_clean_up)
        spin_system = _real_spin_system()
        blocks, _ = rotor_stack(spin_system, _real_parameters(), 'esr')
        pids = _pids_of(blocks)
        assert len(blocks) == NITEMS
        assert os.getpid() not in pids


class TestTheBodyDoesNotWriteThrough:
    """Broadcast operands and the item survive the call unchanged, on both paths."""

    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=needs_a_pool)])
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_broadcast_operands_are_unchanged(self, flavour, serial):
        broadcast = _operands(flavour)
        H, Q, C, spin_system, parameters, rotor_phi, rotor_theta, rotor_phases = broadcast

        # Snapshot everything the body can reach before the call
        H_before = _dense_of(H).copy()
        Q_before = [[[_dense_of(comp).copy() for comp in row] for row in grid] for grid in Q]
        phases_before = rotor_phases.copy()
        parameter_keys_before = set(parameters)
        orientation_before = list(parameters['orientation'])
        tols_before = dict(spin_system['tols'])

        parfor(_rotor_stack_algorithm, range(NITEMS), broadcast, serial=serial)

        # rotor_stack.m seeds the block with H and accumulates into it 34 times;
        # an in-place accumulation would be visible here and only here
        assert np.array_equal(_dense_of(H), H_before)
        for grid, grid_before in zip(Q, Q_before):
            for row, row_before in zip(grid, grid_before):
                for comp, comp_before in zip(row, row_before):
                    assert np.array_equal(_dense_of(comp), comp_before)

        # Nothing else the caller owns may have moved either
        assert np.array_equal(rotor_phases, phases_before)
        assert set(parameters) == parameter_keys_before
        assert list(parameters['orientation']) == orientation_before
        assert spin_system['tols'] == tols_before
        assert C == []

    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=[needs_a_pool, worker_cannot_see_a_patch])])
    def test_the_carrier_operators_are_unchanged(self, monkeypatch, serial):
        """The rframes branch is the only reader of C, so it needs its own check."""
        monkeypatch.setattr(rotor_stack_module, 'rotframe', _fake_rotframe)
        broadcast = _operands('dense', rframes=[['13C', 2], ['14N', 3]])
        C = broadcast[2]
        C_before = [_dense_of(operand).copy() for operand in C]
        parfor(_rotor_stack_algorithm, range(NITEMS), broadcast, serial=serial)
        for operand, before in zip(C, C_before):
            assert np.array_equal(_dense_of(operand), before)


class TestRotorStackEndToEnd:
    """The whole function, on the spin system the reaching examples build."""

    @needs_a_pool
    def test_the_two_paths_give_identical_stacks(self, monkeypatch):
        spin_system = _real_spin_system()

        # The pool path is the default: poolsize() > 1 and NITEMS > 1
        parallel_blocks, parallel_phases = rotor_stack(spin_system, _real_parameters(), 'esr')

        # SPINTROPY_SERIAL=1 is the machine condition parfor() owns
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        serial_blocks, serial_phases = rotor_stack(spin_system, _real_parameters(), 'esr')

        assert len(serial_blocks) == len(parallel_blocks) == NITEMS
        for n in range(NITEMS):
            assert np.array_equal(_dense_of(serial_blocks[n]), _dense_of(parallel_blocks[n]))

        # rotor_stack.m computes rotor_phases with fourdif outside the loop; the
        # second output must be the same on both paths
        assert np.array_equal(serial_phases, parallel_phases)
        assert serial_phases.shape == (NITEMS,)

    def test_the_blocks_are_hermitian_and_distinct(self):
        """A sanity floor on the physics, so the equality tests cannot be vacuous."""
        blocks, phases = rotor_stack(_real_spin_system(), _real_parameters(), 'esr')
        assert len(blocks) == len(phases) == NITEMS
        for block in blocks:
            dense = _dense_of(block)
            assert np.allclose(dense, dense.conj().T, rtol=0.0, atol=1e-6 * np.abs(dense).max())
        for n in range(1, NITEMS):
            assert not np.array_equal(_dense_of(blocks[0]), _dense_of(blocks[n]))

    def test_the_caller_parameters_are_not_written_through(self):
        """rotor_stack.m takes parameters by value; `rotor_stack` must not write back."""
        parameters = _real_parameters()
        keys_before = set(parameters)
        max_rank_before = parameters['max_rank']
        rotor_stack(_real_spin_system(), parameters, 'esr')
        assert set(parameters) == keys_before
        assert parameters['max_rank'] == max_rank_before


class TestTheRequestedAssumptionsReachTheFrames:
    """rotor_stack.m applies spin_system=assume(spin_system,assumptions) before
    everything that follows, rotframe included.

    The spy tests run serially: a pool worker cannot see a parent-side patch.
    """

    def test_a_fresh_object_reaches_rotframe_assumed(self, monkeypatch):
        """create()/basis() set no assumptions; rotframe must still see the requested set."""
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        seen: list[str | None] = []
        monkeypatch.setattr(rotor_stack_module, 'rotframe', _assumption_spy(seen))
        parameters = _real_parameters()
        parameters['rframes'] = [['1H', 1]]
        rotor_stack(_real_spin_system(), parameters, 'esr')
        assert seen == ['esr'] * NITEMS

    def test_a_stale_object_reaches_rotframe_with_the_requested_set(self, monkeypatch):
        """An object assumed earlier must not carry its old set into the frames."""
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        seen: list[str | None] = []
        monkeypatch.setattr(rotor_stack_module, 'rotframe', _assumption_spy(seen))
        parameters = _real_parameters()
        parameters['rframes'] = [['1H', 1]]
        stale = assume(_real_spin_system(), 'nmr')
        rotor_stack(stale, parameters, 'labframe')
        assert seen == ['labframe'] * NITEMS

    def test_the_callers_object_is_not_assumed_in_place(self, monkeypatch):
        """MATLAB passes spin_system by value; `rotor_stack` rebinds a copy and writes nothing back."""
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        monkeypatch.setattr(rotor_stack_module, 'rotframe', _assumption_spy([]))
        parameters = _real_parameters()
        parameters['rframes'] = [['1H', 1]]
        spin_system = _real_spin_system()
        inter_before = copy.deepcopy(spin_system['inter'])
        keys_before = list(spin_system)
        rotor_stack(spin_system, parameters, 'esr')
        assert 'assumptions' not in spin_system['inter']
        assert list(spin_system) == keys_before
        assert _same(spin_system['inter'], inter_before)

    def test_an_already_rotating_frame_is_refused_through_rotor_stack(self):
        """A labframe object asked for nmr frames must be refused by the real rotframe."""
        parameters = _real_parameters()
        parameters['rframes'] = [['1H', 1]]
        matched = assume(_real_spin_system(), 'labframe')
        with pytest.raises(ValueError, match=r'^all spins are already in the rotating frame\.$'):
            rotor_stack(matched, parameters, 'nmr')

    def test_the_parameters_are_checked_before_the_assumptions_are_applied(self):
        """rotor_stack.m calls grumble first and the hoisted assume() second.

        Both inputs are bad here, so whichever check runs first names the error.
        """
        spin_system = _real_spin_system()

        # The premise: assume() itself refuses this set
        with pytest.raises(ValueError, match=r'^unrecognized assumption set\.$'):
            assume(spin_system, 'bogus')

        with pytest.raises(ValueError, match=r"^parameters\['axis'\] subfield must be present\.$"):
            rotor_stack(spin_system, {}, 'bogus')
