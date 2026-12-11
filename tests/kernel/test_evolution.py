"""Multichannel stack tests for src/spintropy/kernel/evolution.py.

`evolution.m`'s `'multichannel'` output accepts a stack of initial states. The
accumulator and the per-subspace answer are preallocated as

    answer=zeros([size(coil,2) (nsteps+1) size(rho,2)],'like',1i);
    answer_loc=zeros([size(coil_loc,2) (nsteps+1) size(rho_loc,2)],'like',1i);

and filled with `answer_loc(:,n,:)=coil_loc'*rho_loc`. MATLAB drops a trailing
singleton dimension, so one initial state gives the channels-by-time matrix,
and a stack of k gives channels x time x k. The Krylov branch delegates to
`krylov(...,'multichannel')`, which follows the same rule.

`evolution()` spells MATLAB's implicit singleton drop as an explicit
`[:, :, 0]` at the outer and the per-subspace preallocation, applied by the
same rule at both, and never as `np.squeeze`. Each test names the wrong
implementation it kills:

- the stack layout, element by element, against `coil^H P^n rho` computed from
  `scipy.linalg.expm` rather than from the package's own `propagator`;
- a single state with `nchan == nsteps + 1`, where a missing or one-sided drop
  broadcasts `(2, 2, 1) + (2, 2)` silently into `(2, 2, 2)`;
- a single channel on a stack, and a single channel or a single time point
  on one state, which `np.squeeze` would also drop;
- the Krylov branch, reached (a spy proves it) for a stack and for one state,
  the second of which kills a drop placed after the propagator/Krylov if-else;
- the `zeeman-wavef` case the F152 report was about, with a complex coil so
  that a missing conjugation is visible;
- a 1-D dense `rho`, and a sparse `coil'*rho` product under a disabled
  `clean-up`, for a stack and for one state, which is why the fill goes through
  `_to_dense_2d`;
- a stack on the projected path, with trajectory-level reduction enabled;
- a stack and one state split over two symmetry subspaces, where the `parfor`
  reduction adds one answer per subspace.

The six single-state tests pin the single-state output, which upstream states
is unchanged byte for byte by the stack. None of these multichannel cases has
been compared against MATLAB.

These cases are pinned against the `.m` too:

- The polyadic forward to `krylov()`. `krylov(...,'observable')`
  returns a `(nsteps+1) x 1` column, which MATLAB's `fft(fid,n)` transforms down
  dim 1. `np.fft.fft` works along the last axis, which is why `evolution()`
  ravels a single-column observable, on the sparse path and on the polyadic
  forward alike. The tests use a one-term polyadic of the
  oracle's generator. They assert a 1-D fid for one state, including the
  zero-step case that `np.squeeze` would make 0-d, and assert that a stack keeps
  its columns. A spy shows the forward was taken.
- `'refocus'` with a real-dtype stack. MATLAB's
  `rho_loc(:,n:end)=P*rho_loc(:,n:end)` makes the array complex. Measured in
  R2026a on `[1 1 1;0 0 0]` with `P=[0 1i;1i 0]`, dense and sparse and in the
  GPU arm's per-column form: `isreal=0`, giving `[1 0 -1; 0 1i 0]`. A float64
  buffer would drop the imaginary part of the complex product. The test uses a
  physics identity. Under `Lz` with a step of pi/2, the stack `[Lx, Lx, Lx]`
  refocuses to `[Lx, Ly, -Lx]`. In the spherical tensor basis Ly is purely
  imaginary. With a float64 buffer the CPU arm returns `[Lx, 0, 0]` and the
  GPU arm `[Lx, 0, -Lx]`, which is wrong in column 2 only. The GPU arm is run
  on host arrays under the NumPy backend, where `to_gpu`/`to_cpu` are no-ops.
  That exercises its buffer writes but not a device. The Krylov arm lives in
  `krylov.py`, not in this file. Its real-stack cases need the promotion at
  `krylov.py`'s `DIV: 65c2d34b3acffe769f5bb7`, and its caller's-stack case
  needs the copy at `DIV: d62080afbee649def4908a`. Without them, columns 2 and
  3 come back zero, or the caller's stack changes.
- The class of the refocused stack. R2026a narrows a product with no non-zero
  imaginary part, and narrows the whole array when an assignment leaves it none.
  A loop that assigns nothing, on one column, keeps the class. `evolution()`
  writes into a complex buffer and gives the final stack that class once,
  after both arms. The tests pin the class on all three arms: a single column,
  real or complex, keeps its class. A stack under a purely dissipative
  generator comes back real, whether it came in real or complex. The probe's
  `[1 0 1;0 0 0]` under an exact `P=[0 1i;1i 0]` goes complex at `n=2` and
  real again at `n=3`. A complex buffer alone fails 8 of these 14 cases.

Two calls of the example corpus are pinned too, each reduced to a small input:

- The `'trajectory'` and `'refocus'` recombination with no subspace left. A zero
  state leaves the trajectory-level reduction no subspace, and `evolution.m`
  then builds `sparse(rows,cols,vals,...)` from `cell2mat` of empty cells: a
  real, sparse, all-zero matrix of the `.m`'s shape. `hmqc_strychnine` and
  `hsqc_strychnine` reach this branch, where concatenating an empty list raises
  `ValueError: need at least one array to concatenate`. `path_trace()`
  skips a space smaller than `tols.merge_dim`, as `path_trace.m` does, so the
  tests lower it to make path tracing run on the 16-state pair as it ran on
  strychnine's 6433 states. A spy on `reduce()` shows that no projector is
  kept. A control on the projected path,
  against the full-space `expm` trajectory, shows that the recombination of
  real subspaces is unchanged.
- `'total'`, `real(coil'*((1i*L)\\rho))`, on both arms of `evolution()`'s
  solve. A sparse arm that ravels the coil and the state into single vectors
  raises on a coil stack, such as `solid_effect_timedep_2`'s one `Lz` coil per
  spin, and on a stack of states, and returns a 0-d scalar for one coil where
  MATLAB and the dense arm give 1x1. A spy on `spsolve` shows
  the arm taken, and the dense arm is the control. The reference is the dense
  solve, computed outside `evolution()`.

A third is the `'final'` recombination with nothing left. Its own guard keeps
it from raising, and its empty answer must be real, not a complex all-zero
matrix: `sparse(rows,cols,vals,...)` from `cell2mat` of empty cells is real,
as in the other two branches. hmqc reaches it with the zero
stack that its `'refocus'` returns for an isotopomer its coherence selection
empties. The tests pin the class on a zero state and on a zero stack, and a
control on the projected path checks the recombined state against the
full-space `expm`.

The same empty answer is reached a second way: a subspace is kept, but the
state it propagates falls below `tols.zte_tol`, so `clean_up()` zeroes it and
`find` returns nothing. MATLAB R2025b, running `evolution.m`'s statements
with `projectors={1}`, Spinach's own `clean_up.m` and the fixed complex step
`P=1e-30*exp(1i*pi/3)*eye(4)`, returned a real, sparse,
all-zero answer for one state and for a stack of three. `clean_up` narrowed
the complex state to real, `find` on a complex all-zero sparse matrix gave
real values, and `sparse` with complex empty values gave a real matrix. The
test runs the same step, patched in for `propagator()`, and pins that class.
`evolution()`'s subspace hands back complex empty values, so a recombination that
took them in would come back complex. A control with a step of unit modulus
shows that the patched step reaches the body.

Two identities pin the same two fixes without reading the `.m`'s solve or its
recombination:

- `'total'` is the integral over `[0, inf)` of `real(coil'*exp(-1i*L*t)*rho)`.
  Under `sum_j w_j Lz_j`, with every state damped at rate `k`, `Lx` and `Ly` of
  the precessing spin turn into each other and each `Lz` decays where it
  stands. So the reference is the closed form `k/(k^2+w^2)`, `w/(k^2+w^2)` and
  `1/k`, with no solve and no matrix exponential. Four protons give 256 states,
  which `clean_up()` leaves sparse at the default tolerances, so the sparse arm
  runs as it does on a subspace of 3,528 states in the corpus. One proton is
  the dense control. The coefficients of an `Ly` coil are imaginary, so its row
  also fails a projection that drops the conjugate, which a stack of `Lz` coils
  cannot show.
- Trajectory-level reduction is exact. hsqc's coherence selection,
  `step(Lx_F1,rho,pi/2)-step(Lx_F1,rho,-pi/2)`, cancels on a state that its
  carbon pulse cannot touch, and path tracing then keeps no subspace. hsqc's
  F1 chain, `'trajectory'`, a decoupling pulse and `'refocus'`, must then give
  the answers it gives with reduction off, on the unit projector.

`solid_effect.m` and `rydmr_exp.m` call `'total'` with `[]` for the time step
and the step count, and their Python callers pass `None`. The grumble accepts
it, as `evolution.m`'s accepts `[]`, and so must the annotations of the two
parameters, or a runtime checker refuses the call. One test makes the
call through `evolution()` wrapped in beartype, the checker of the runtime type
tier, and is skipped where beartype is not installed.

In `zeeman-hilb`, an `'observable'` of one density matrix runs the
Kuprov-Edwards parallel split. Within each irreducible representation the `.m`
distributes the columns of `rho_sub`, and of an identity covector, over the
pool; each worker propagates both from one side and accumulates
`hdot(coil_sub*cov_local,rho_local)`, and the workers' fids are summed. The sum
over column blocks k of `trace((coil P^n I_k)' P^n rho_k)` is
`trace(coil' P^n rho P^-n)`, so the tests check the answer against the serial
two-sided form computed here with `scipy.linalg.expm`, with sparse and dense
operands and over two S2 irreps. A spy on `parfor()` pins that the work is
handed out: one call per irrep, whose items are consecutive column blocks of
`rho_sub` and of the identity in the default partition of a one-dimensional
codistributor, with the irrep's propagator, coil and step count broadcast and
the fids folded by addition. Inside a pool worker the `.m` avoids `spmd` and
propagates the full space from both sides; a test pins that branch with no
`parfor()` and one full-space propagator.

Two more tests derive each worker's share by hand rather than from `evolution()`.
In a weakly coupled pair, built here from the spin-1/2 matrices with
`np.kron`, the first spin is excited through `Lx` and detected through `L+`.
The propagator is diagonal in the |aa>, |ab>, |ba>, |bb> basis, so the term
that column j adds to `trace(P^-n coil' P^n rho)` is zero for |aa> and |ab>,
and for |ba> and |bb> it is one line of the first spin's doublet,
`exp(-2i*pi*(offset +- J/2)*t)/2`. A worker therefore detects exactly the lines
of the columns it holds, and the pool's fids fold to
`exp(-2i*pi*offset*t)*cos(pi*J*t)`. One test checks that signal for three pool
widths and both storages: the serial form gives it too, so it holds with and
without the split. The other keeps each worker's own result and checks it
against the lines of its columns, which are listed by hand in the default
partition (the first `rem(4, width)` workers take one column more). It covers
no pool, and pools of one, two, three, four and six workers. Run in MATLAB
R2025b, the `.m`'s own `distrib_dim` and `spmd` text gave pools
of one to four workers these columns, and fids within 6e-16 of these lines;
`codistributor1d.defaultPartition` gave `[2 1 1]` for four columns over three
workers and `[3 3 2]` for eight.

A float step count and a sparse `'observable'` product, both of which
`evolution.m` runs, close this file. `evolution.m` takes its step count as
a double in every branch. MATLAB R2025b gives the same answer for 3, 3.0 and
single(3), refuses 3.5 with 'Size inputs must be integers.' wherever the count
sizes an array, and in `'final'`, which only multiplies by it, keeps 3.5 and
keeps the single class of the product. Its `answer_loc(n,:)=coil_loc'*rho_loc`
takes a sparse product and leaves the answer full.

Coverage: SCOPE31-PARTIAL -- this pins the `'multichannel'` output mode and its
Krylov delegation, the polyadic `'observable'` shape, the three `'refocus'`
arms on a real stack, the `'final'`, `'trajectory'` and `'refocus'`
recombination with no subspace, the `'final'` recombination of a subspace
left with no entries, one `'final'` and one `'trajectory'` on the projected
path, the two arms of `'total'`, the annotations' `None` for the time step
and the step count of `'total'`, the `zeeman-hilb` `'observable'` of one
density matrix, split over the pool or run on a worker, a float step count on
every output that reads one, a sparse `'observable'` product, and what each of
the six Liouville-space loops hands the pool: one item per subspace, holding
that subspace's projections, and a broadcast of the spin system and numbers.
It is not full coverage of src/spintropy/kernel/evolution.py.
"""

from __future__ import annotations

import functools
import importlib
import operator as python_operator
import pickle
from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import Polyadic, assume, basis, create, evolution, hamiltonian, operator, state, step
from spintropy.tests.lib.test_spin_system import test_spin_system

# One- and two-spin propagations are exact to machine precision
RTOL = 1e-12
ATOL = 1e-12

# The step length and step count the upstream oracle uses
TIME_STEP = 2.5e-4
NSTEPS = 3

# The module whose krylov and _to_dense_2d globals the spies replace
EVOLUTION_MODULE = importlib.import_module('spintropy.kernel.evolution')


def _dense(x):
    """Densify a sparse or dense array."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


def _liouville_system(isotopes=('1H',), coupling=None, disable=('trajlevel',), krylov_tol=None, enable=()):
    """The oracle's sphten-liouv system, one proton by default, with the requested switches."""

    # Build it the way test_dynamic_propagation_frontends does
    inter = {'zeeman': {'scalar': [0.0] * len(isotopes)}}
    if coupling is not None:
        inter['coupling'] = {'scalar': coupling}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    sys = {'magnet': 14.1, 'isotopes': list(isotopes), 'enable': list(enable)}
    spin_system = assume(test_spin_system(sys, inter, bas), 'nmr')

    # Add the switches to the built object, as the oracle adds trajlevel
    spin_system['sys']['disable'] = sorted(set(spin_system['sys']['disable']) | set(disable))

    # A Krylov threshold below the subspace size sends evolution() to krylov()
    if krylov_tol is not None:
        spin_system['tols']['krylov_tol'] = krylov_tol
    return spin_system


def _reference(generator, coil, rho, time_step, nsteps):
    """coil^H expm(-1i*L*dt)^n rho, as a channels x time x states array."""

    step_operator = sla.expm(-1j * _dense(generator) * time_step)
    coil = _dense(coil)
    rho = _dense(rho).reshape(coil.shape[0], -1)
    return np.stack([coil.conj().T @ np.linalg.matrix_power(step_operator, n) @ rho for n in range(nsteps + 1)], axis=1)


def _operands(spin_system):
    """Lz generator, a two-channel coil, and a three-state stack led by the oracle's rho."""

    generator = operator(spin_system, 'Lz', '1H')
    lx = state(spin_system, 'Lx', '1H')
    ly = state(spin_system, 'Ly', '1H')
    coil = sps.hstack([lx, ly], format='csc')
    stack = sps.hstack([lx + 0.25 * ly, ly, 2.0 * lx - ly], format='csc')
    return generator, coil, stack


def _krylov_spy(monkeypatch):
    """Record every krylov() call evolution() makes, and forward it."""

    real_krylov = EVOLUTION_MODULE.krylov
    seen = []

    def spy(*args):
        answer = real_krylov(*args)
        seen.append((args[6], answer.shape))
        return answer

    monkeypatch.setattr(EVOLUTION_MODULE, 'krylov', spy)
    return seen


def _reduce_spy(monkeypatch):
    """Record the projector shapes of every reduce() call evolution() makes."""

    real_reduce = EVOLUTION_MODULE.reduce
    projector_shapes = []

    def spy(*args):
        projectors = real_reduce(*args)
        projector_shapes.append([getattr(projector, 'shape', projector) for projector in projectors])
        return projectors

    monkeypatch.setattr(EVOLUTION_MODULE, 'reduce', spy)
    return projector_shapes


# --------------------------------------------------------------------------
# The propagator branch
# --------------------------------------------------------------------------


def test_a_stack_gives_channels_by_time_by_states():
    """answer(c, n, j) is coil_c^H P^n rho_j, and each slab is the one-state answer."""

    # Two channels, three initial states, three steps
    spin_system = _liouville_system()
    generator, coil, stack = _operands(spin_system)
    answer = evolution(spin_system, generator, coil, stack, TIME_STEP, NSTEPS, 'multichannel')

    # The shape upstream's probe reports, then every element
    assert answer.shape == (2, NSTEPS + 1, 3)
    np.testing.assert_allclose(answer, _reference(generator, coil, stack, TIME_STEP, NSTEPS), rtol=RTOL, atol=ATOL)

    # Upstream's own criterion: each stack slab equals the single-state call
    for j in range(3):
        single = evolution(spin_system, generator, coil, stack[:, [j]], TIME_STEP, NSTEPS, 'multichannel')
        np.testing.assert_allclose(answer[:, :, j], single, rtol=RTOL, atol=ATOL)


def test_one_state_keeps_the_channels_by_time_matrix_when_nchan_equals_the_time_count():
    """Two channels and one step: a missing or one-sided drop broadcasts silently."""

    # nchan == nsteps + 1 == 2 is the case where (2, 2, 1) + (2, 2) does not raise
    spin_system = _liouville_system()
    generator, coil, stack = _operands(spin_system)
    rho = stack[:, [0]]
    answer = evolution(spin_system, generator, coil, rho, TIME_STEP, 1, 'multichannel')

    assert answer.ndim == 2
    assert answer.shape == (2, 2)
    np.testing.assert_allclose(answer, _reference(generator, coil, rho, TIME_STEP, 1)[:, :, 0], rtol=RTOL, atol=ATOL)


def test_one_channel_on_a_stack_keeps_its_channel_axis():
    """Only axis 2 is dropped; np.squeeze would drop the single channel as well."""

    # One coil column, two initial states
    spin_system = _liouville_system()
    generator, _, stack = _operands(spin_system)
    coil = state(spin_system, 'Lx', '1H')
    rho = stack[:, [0, 2]]
    answer = evolution(spin_system, generator, coil, rho, TIME_STEP, NSTEPS, 'multichannel')

    assert answer.shape == (1, NSTEPS + 1, 2)
    np.testing.assert_allclose(answer, _reference(generator, coil, rho, TIME_STEP, NSTEPS), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('channels, nsteps', [(1, NSTEPS), (2, 0)])
def test_only_the_trailing_singleton_is_dropped(channels, nsteps):
    """zeros([1 T 1]) is 1 x T and zeros([a 1 1]) is a x 1: squeeze would drop both."""

    # One state with one channel, or one state with no steps
    spin_system = _liouville_system()
    generator, coil, stack = _operands(spin_system)
    coil = coil[:, :channels]
    rho = stack[:, [0]]
    answer = evolution(spin_system, generator, coil, rho, TIME_STEP, nsteps, 'multichannel')

    assert answer.shape == (channels, nsteps + 1)
    reference = _reference(generator, coil, rho, TIME_STEP, nsteps)[:, :, 0]
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


def test_a_one_dimensional_rho_is_one_state():
    """size(rho,2) is 1 for a column; evolution() guards rho.ndim, and lifts the 1-D product."""

    # A 1-D dense state
    spin_system = _liouville_system()
    generator, coil, stack = _operands(spin_system)
    rho = _dense(stack[:, [0]]).ravel()
    answer = evolution(spin_system, generator, coil, rho, TIME_STEP, NSTEPS, 'multichannel')

    assert answer.shape == (2, NSTEPS + 1)
    reference = _reference(generator, coil, rho, TIME_STEP, NSTEPS)[:, :, 0]
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    'columns, shape', [([0, 1], (2, NSTEPS + 1, 2)), ([0], (2, NSTEPS + 1))], ids=['stack', 'one-state']
)
def test_a_sparse_detection_product_fills_the_slab(monkeypatch, columns, shape):
    """With clean-up disabled coil and rho stay sparse, and so does coil'*rho.

    The one-state case too: MATLAB's answer_loc(:,n)=coil_loc'*rho_loc takes a
    sparse product, where a fill through .ravel() would fail, because .ravel()
    does not exist on a scipy sparse matrix.
    """

    # Record what reaches _to_dense_2d, so the sparse product is shown to occur
    real_to_dense_2d = EVOLUTION_MODULE._to_dense_2d
    arguments = []

    def recorder(A, copy=False):
        arguments.append(sps.issparse(A))
        return real_to_dense_2d(A, copy=copy)

    monkeypatch.setattr(EVOLUTION_MODULE, '_to_dense_2d', recorder)

    # Two channels, a two-state stack or one state, clean-up off
    spin_system = _liouville_system(disable=('trajlevel', 'clean-up'))
    generator, coil, stack = _operands(spin_system)
    rho = stack[:, columns]
    answer = evolution(spin_system, generator, coil, rho, TIME_STEP, NSTEPS, 'multichannel')

    # The first product, taken before any propagator step, is the sparse one
    assert arguments[0] is True
    assert answer.shape == shape
    reference = _reference(generator, coil, rho, TIME_STEP, NSTEPS).reshape(shape)
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


def test_a_stack_on_the_projected_path(monkeypatch):
    """Trajectory-level reduction on: the stack is projected into a proper subspace."""

    # Record the projectors, so the reduction is shown to have happened
    projector_shapes = _reduce_spy(monkeypatch)

    # A J-coupled 1H-13C pair, with forward reduction left enabled and zero-track elimination switched on
    spin_system = _liouville_system(
        isotopes=('1H', '13C'), coupling=[[0.0, 140.0], [0.0, 0.0]], disable=(), enable=('zte',)
    )
    generator, _ = hamiltonian(spin_system)
    lx = state(spin_system, 'Lx', '1H')
    lz = state(spin_system, 'Lz', '1H')
    coil = sps.hstack([lx, state(spin_system, 'Ly', '1H')], format='csc')
    stack = sps.hstack([lx, lz + 0.5 * lx], format='csc')
    answer = evolution(spin_system, generator, coil, stack, 1e-3, NSTEPS, 'multichannel')

    # One subspace of five states out of sixteen
    assert projector_shapes == [[(16, 5)]]
    assert answer.shape == (2, NSTEPS + 1, 2)
    np.testing.assert_allclose(answer, _reference(generator, coil, stack, 1e-3, NSTEPS), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    'columns, shape', [([0, 1, 2], (2, NSTEPS + 1, 3)), ([1], (2, NSTEPS + 1))], ids=['stack', 'one-state']
)
def test_a_stack_split_over_two_symmetry_subspaces(monkeypatch, columns, shape):
    """nsubs = 2: the parfor reduction adds one answer per subspace, of the same shape as the outer one."""

    # Record the projectors, so the split into two subspaces is shown to happen
    projector_shapes = _reduce_spy(monkeypatch)

    # A permutation-symmetric 1H-1H pair keeping both S2 irreps, zero-track elimination off
    spin_system = create(
        {'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush'},
        {'zeeman': {'scalar': [1.0, 1.0]}, 'coupling': {'scalar': [[0.0, 7.0], [0.0, 0.0]]}},
    )
    bas: dict[str, Any] = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    bas.update({'sym_spins': [[0, 1]], 'sym_group': ['S2'], 'sym_a1g_only': False})
    spin_system = basis(spin_system, bas)

    # A symmetric generator, coil and stack
    generator = operator(spin_system, 'Lz', '1H') + 30.0 * operator(spin_system, 'Lx', '1H')
    generator = generator + 25.0 * operator(spin_system, ['Lz', 'Lz'], [0, 1])
    coil = sps.hstack([state(spin_system, 'Lx', '1H'), state(spin_system, 'Lz', 0)], format='csc')
    stack = sps.hstack(
        [state(spin_system, 'Lz', 0), state(spin_system, 'Lx', 1), state(spin_system, 'Lz', '1H')], format='csc'
    )
    rho = stack[:, columns]
    answer = evolution(spin_system, generator, coil, rho, 1e-3, NSTEPS, 'multichannel')

    # Two irreps of ten and six states out of sixteen, summed back to the full-space answer
    assert projector_shapes == [[(16, 10), (16, 6)]]
    assert answer.shape == shape
    reference = _reference(generator, coil, rho, 1e-3, NSTEPS).reshape(shape)
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# The Krylov branch delegates to krylov()
# --------------------------------------------------------------------------


def test_the_krylov_branch_returns_the_stack(monkeypatch):
    """krylov() returns channels x time x states; the sum takes it as is."""

    # Force the Krylov branch and record what krylov() returned
    seen = _krylov_spy(monkeypatch)
    spin_system = _liouville_system(krylov_tol=1)
    generator, coil, stack = _operands(spin_system)
    answer = evolution(spin_system, generator, coil, stack, TIME_STEP, NSTEPS, 'multichannel')

    assert seen == [('multichannel', (2, NSTEPS + 1, 3))]
    np.testing.assert_allclose(answer, _reference(generator, coil, stack, TIME_STEP, NSTEPS), rtol=RTOL, atol=ATOL)


def test_the_krylov_branch_returns_one_state_as_a_matrix(monkeypatch):
    """A drop placed after the if-else would index axis 2 of krylov's 2-D return."""

    # One state, nchan == nsteps + 1, Krylov forced
    seen = _krylov_spy(monkeypatch)
    spin_system = _liouville_system(krylov_tol=1)
    generator, coil, stack = _operands(spin_system)
    rho = stack[:, [0]]
    answer = evolution(spin_system, generator, coil, rho, TIME_STEP, 1, 'multichannel')

    assert seen == [('multichannel', (2, 2))]
    assert answer.shape == (2, 2)
    np.testing.assert_allclose(answer, _reference(generator, coil, rho, TIME_STEP, 1)[:, :, 0], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# F152 -- the zeeman-wavef stack the upstream report was about
# --------------------------------------------------------------------------


def test_a_wavefunction_stack_gives_overlap_trajectories():
    """In zeeman-wavef, coil'*psi is an overlap; a complex coil exposes a missing conj."""

    # One proton, a non-diagonal Hamiltonian, two reference kets and three wavefunctions
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [0.0]}})
    spin_system = basis(spin_system, {'formalism': 'zeeman-wavef', 'approximation': 'none'})
    hamiltonian = _dense(operator(spin_system, 'Lx', '1H')) + 0.3 * _dense(operator(spin_system, 'Lz', '1H'))
    coil = np.array([[1.0, 0.0], [0.0, 1.0j]])
    psi = np.array([[1.0, 0.6, 1.0], [0.0, 0.8, 1.0j]]) / np.array([1.0, 1.0, np.sqrt(2.0)])
    time_step = 0.5
    answer = evolution(spin_system, hamiltonian, coil, psi, time_step, NSTEPS, 'multichannel')

    assert answer.shape == (2, NSTEPS + 1, 3)
    np.testing.assert_allclose(answer, _reference(hamiltonian, coil, psi, time_step, NSTEPS), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# The polyadic forward to krylov()
# --------------------------------------------------------------------------


def _polyadic(generator):
    """The generator as a one-term polyadic, which evolution() forwards to krylov()."""

    return Polyadic([[sps.csc_matrix(generator)]])


@pytest.mark.parametrize('nsteps', [NSTEPS, 0])
def test_a_polyadic_observable_of_one_state_is_a_vector(monkeypatch, nsteps):
    """krylov() returns a column; evolution() ravels it as its sparse path does, never to 0-d."""

    # One coil, one state, the generator wrapped in a polyadic
    seen = _krylov_spy(monkeypatch)
    spin_system = _liouville_system()
    generator, coil, stack = _operands(spin_system)
    coil = coil[:, [0]]
    rho = stack[:, [0]]
    answer = evolution(spin_system, _polyadic(generator), coil, rho, TIME_STEP, nsteps, 'observable')

    # The forward was taken, and krylov's column became a 1-D fid
    assert seen == [('observable', (nsteps + 1, 1))]
    assert answer.shape == (nsteps + 1,)
    reference = _reference(generator, coil, rho, TIME_STEP, nsteps)[0, :, 0]
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)

    # The same shape as the sparse generator gives
    sparse_answer = evolution(spin_system, generator, coil, rho, TIME_STEP, nsteps, 'observable')
    assert sparse_answer.shape == answer.shape

    # MATLAB's fft(fid,n) is n x 1; a column here would give (nsteps + 1) x n
    assert np.fft.fft(answer, 8).shape == (8,)


def test_a_polyadic_observable_of_a_stack_keeps_its_columns(monkeypatch):
    """Only a single column is raveled: a stack stays time-by-states."""

    # One coil, a three-state stack, the generator wrapped in a polyadic
    seen = _krylov_spy(monkeypatch)
    spin_system = _liouville_system()
    generator, coil, stack = _operands(spin_system)
    coil = coil[:, [0]]
    answer = evolution(spin_system, _polyadic(generator), coil, stack, TIME_STEP, NSTEPS, 'observable')

    assert seen == [('observable', (NSTEPS + 1, 3))]
    assert answer.shape == (NSTEPS + 1, 3)
    reference = _reference(generator, coil, stack, TIME_STEP, NSTEPS)[0, :, :]
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# 'refocus' on a real stack
# --------------------------------------------------------------------------


REFOCUS_ARMS = ['cpu', 'gpu', 'krylov']
REFOCUS_ARM_IDS = ['cpu-arm', 'gpu-arm-on-host', 'krylov-arm']


def _refocus_system(arm, disable=('trajlevel',)):
    """The one-proton system, switched into the requested arm of the refocus body."""

    # The GPU arm runs on host arrays here, where to_gpu and to_cpu are no-ops
    spin_system = _liouville_system(disable=disable, krylov_tol=1 if arm == 'krylov' else None)
    if arm == 'gpu':
        spin_system['sys']['enable'] = sorted(set(spin_system['sys']['enable']) | {'gpu'})
    return spin_system


@pytest.mark.parametrize('storage', ['dense', 'sparse'])
@pytest.mark.parametrize('arm', REFOCUS_ARMS, ids=REFOCUS_ARM_IDS)
def test_refocus_of_a_real_stack_keeps_the_imaginary_part(monkeypatch, arm, storage):
    """Lz with a pi/2 step turns Lx into Ly: [Lx, Lx, Lx] refocuses to [Lx, Ly, -Lx]."""

    # Record krylov() calls, so the arm taken is shown
    seen = _krylov_spy(monkeypatch)
    spin_system = _refocus_system(arm)

    # Lx has real coefficients in the spherical tensor basis, and Ly imaginary ones
    generator = operator(spin_system, 'Lz', '1H')
    lx = _dense(state(spin_system, 'Lx', '1H'))
    ly = _dense(state(spin_system, 'Ly', '1H'))
    assert np.array_equal(np.real(lx), lx)
    assert np.array_equal(1j * np.imag(ly), ly)

    # A float64 stack, MATLAB's real double
    stack = np.hstack([np.real(lx)] * 3)
    if storage == 'sparse':
        stack = sps.csc_matrix(stack)
    assert stack.dtype == np.float64

    # Column n is propagated n times by expm(-1i*Lz*pi/2)
    answer = _dense(evolution(spin_system, generator, None, stack, np.pi / 2, 2, 'refocus'))
    assert seen == ([('refocus', (4, 3))] if arm == 'krylov' else [])
    np.testing.assert_allclose(answer, np.hstack([lx, ly, -lx]), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('arm', REFOCUS_ARMS, ids=REFOCUS_ARM_IDS)
def test_refocus_leaves_the_callers_stack_alone(arm):
    """With no projection and clean-up off, the caller's own array reaches the body."""

    # A complex dense stack, which no conversion on the way in copies
    spin_system = _refocus_system(arm, disable=('trajlevel', 'clean-up'))
    generator = operator(spin_system, 'Lz', '1H')
    stack = np.hstack([_dense(state(spin_system, 'Lx', '1H'))] * 3)
    assert stack.dtype == np.complex128
    before = stack.copy()

    # MATLAB passes by value, so the caller's stack is unchanged
    evolution(spin_system, generator, None, stack, np.pi / 2, 2, 'refocus')
    np.testing.assert_array_equal(stack, before)


# --------------------------------------------------------------------------
# The class of the refocused stack
# --------------------------------------------------------------------------


STACK_CLASSES = [np.float64, np.complex128]
STACK_CLASS_IDS = ['real', 'complex']


def _lx_columns(spin_system, stack_class, count):
    """count copies of Lx, whose coefficients are real, as a stack of the requested class."""

    # state() returns Lx as complex128, with every imaginary part zero
    lx = _dense(state(spin_system, 'Lx', '1H'))
    assert not lx.imag.any()
    return np.hstack([np.real(lx).astype(stack_class)] * count)


@pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
@pytest.mark.parametrize('stack_class', STACK_CLASSES, ids=STACK_CLASS_IDS)
@pytest.mark.parametrize('arm', REFOCUS_ARMS, ids=REFOCUS_ARM_IDS)
def test_refocus_of_a_single_column_keeps_its_class(monkeypatch, arm, stack_class):
    """for n=2:size(rho_loc,2) never runs on one column, so MATLAB assigns nothing."""

    # One Lx column under Lz, with the pi/2 step of the stack test
    seen = _krylov_spy(monkeypatch)
    spin_system = _refocus_system(arm)
    generator = operator(spin_system, 'Lz', '1H')
    column = _lx_columns(spin_system, stack_class, 1)
    answer = evolution(spin_system, generator, None, column, np.pi / 2, 2, 'refocus')

    # Every arm returns the input column, in the class it came in
    # MATLAB's projection products would also narrow the complex one
    assert seen == ([('refocus', (4, 1))] if arm == 'krylov' else [])
    assert answer.dtype == stack_class
    np.testing.assert_array_equal(_dense(answer), column)


def _dissipative_generator(spin_system):
    """1i*R with R real, which makes -1i*L*dt real, so MATLAB's P is real."""

    # A real, negative definite relaxation superoperator from the Lz commutator
    lz = _dense(operator(spin_system, 'Lz', '1H'))
    relaxation = lz @ lz.conj().T
    assert np.array_equal(np.real(relaxation), relaxation)
    relaxation = -np.real(relaxation) - 0.3 * np.eye(lz.shape[0])
    return 1j * relaxation, relaxation


@pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
@pytest.mark.parametrize('stack_class', STACK_CLASSES, ids=STACK_CLASS_IDS)
@pytest.mark.parametrize('arm', REFOCUS_ARMS, ids=REFOCUS_ARM_IDS)
def test_refocus_under_a_real_propagator_returns_a_real_stack(monkeypatch, arm, stack_class):
    """A real P assigns real columns, and MATLAB narrows an array left with no imaginary part."""

    # [Lx, Lx, Lx] under a purely dissipative generator
    seen = _krylov_spy(monkeypatch)
    spin_system = _refocus_system(arm)
    generator, relaxation = _dissipative_generator(spin_system)
    stack = _lx_columns(spin_system, stack_class, 3)
    answer = evolution(spin_system, sps.csc_matrix(generator), None, stack, 0.1, 2, 'refocus')

    # Column n is expm(R*dt)^n Lx, a real product, whatever class the stack came in
    assert seen == ([('refocus', (4, 3))] if arm == 'krylov' else [])
    assert answer.dtype == np.float64
    step_operator = sla.expm(relaxation * 0.1)
    reference = np.hstack([np.linalg.matrix_power(step_operator, n) @ np.real(stack[:, [0]]) for n in range(3)])
    np.testing.assert_allclose(_dense(answer), reference, rtol=RTOL, atol=ATOL)


@pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
@pytest.mark.parametrize('arm', ['cpu', 'gpu'], ids=['cpu-arm', 'gpu-arm-on-host'])
def test_refocus_narrows_a_stack_whose_imaginary_part_vanishes(monkeypatch, arm):
    """MATLAB narrows the whole array once its last imaginary part is overwritten."""

    # The exact P=[0 1i;1i 0] of the R2026a probe, on the first two basis states
    exact = np.eye(4, dtype=complex)
    exact[:2, :2] = [[0, 1j], [1j, 0]]
    monkeypatch.setattr(EVOLUTION_MODULE, 'propagator', lambda *args: exact)
    spin_system = _refocus_system(arm)
    generator = operator(spin_system, 'Lz', '1H')

    # [1 0 1;0 0 0] goes complex at n=2 and real again at n=3
    stack = np.zeros((4, 3))
    stack[0, [0, 2]] = 1.0
    answer = evolution(spin_system, generator, None, stack, np.pi / 2, 2, 'refocus')

    # R2026a gives isreal=1 and [1 0 -1;0 0 0]
    assert answer.dtype == np.float64
    expected = np.zeros((4, 3))
    expected[0] = [1.0, 0.0, -1.0]
    np.testing.assert_array_equal(_dense(answer), expected)


# --------------------------------------------------------------------------
# The 'trajectory' and 'refocus' recombination, with and without subspaces
# --------------------------------------------------------------------------


def _coupled_pair(path_tracing=False):
    """The J-coupled 1H-13C pair with trajectory-level reduction on, and its coherent generator."""

    spin_system = _liouville_system(
        isotopes=('1H', '13C'), coupling=[[0.0, 140.0], [0.0, 0.0]], disable=(), enable=('zte',)
    )

    # path_trace() skips a space below merge_dim states; a lower one makes it run as on a large system
    if path_tracing:
        spin_system['tols']['merge_dim'] = 1
    generator, _ = hamiltonian(spin_system)
    return spin_system, generator


def test_a_trajectory_of_a_zero_state_is_an_all_zero_matrix(monkeypatch):
    """No subspace survives the reduction: cell2mat({}) is [], and sparse([],[],[],m,n) is all zero."""

    # Record the projectors, so that the reduction is shown to keep none
    projector_shapes = _reduce_spy(monkeypatch)

    # A zero state made as hsqc makes one, by subtracting two equal states
    spin_system, generator = _coupled_pair(path_tracing=True)
    lx = state(spin_system, 'Lx', '1H')
    answer = evolution(spin_system, generator, None, lx - lx, 1e-3, NSTEPS, 'trajectory')

    # MATLAB's answer: a real, sparse, all-zero matrix of size(rho,1) by nsteps+1
    assert projector_shapes == [[]]
    assert sps.issparse(answer)
    assert answer.shape == (16, NSTEPS + 1)
    assert answer.nnz == 0
    assert answer.dtype == np.float64


def test_a_refocus_of_a_zero_stack_is_an_all_zero_matrix(monkeypatch):
    """The same empty recombination in 'refocus', sized at the width of the stack."""

    # Record the projectors, so that the reduction is shown to keep none
    projector_shapes = _reduce_spy(monkeypatch)

    # A three-column zero stack
    spin_system, generator = _coupled_pair(path_tracing=True)
    lx = state(spin_system, 'Lx', '1H')
    stack = sps.hstack([lx - lx] * 3, format='csc')
    answer = evolution(spin_system, generator, None, stack, 1e-3, 2, 'refocus')

    # MATLAB's answer: a real, sparse, all-zero matrix of size(rho,1) by size(rho,2)
    assert projector_shapes == [[]]
    assert sps.issparse(answer)
    assert answer.shape == (16, 3)
    assert answer.nnz == 0
    assert answer.dtype == np.float64


@pytest.mark.parametrize('width', [1, 3], ids=['one-state', 'three-column-stack'])
def test_a_final_state_of_a_zero_stack_is_a_real_all_zero_matrix(monkeypatch, width):
    """The empty recombination in 'final', as hmqc reaches it after a zero 'refocus': real, like the other two."""

    # Record the projectors, so that the reduction is shown to keep none
    projector_shapes = _reduce_spy(monkeypatch)

    # A zero state or a zero stack, made by subtracting two equal states
    spin_system, generator = _coupled_pair(path_tracing=True)
    lx = state(spin_system, 'Lx', '1H')
    stack = sps.hstack([lx - lx] * width, format='csc')
    answer = evolution(spin_system, generator, None, stack, 1e-3, NSTEPS, 'final')

    # MATLAB's answer: a real, sparse, all-zero matrix of size(rho,1) by size(rho,2)
    assert projector_shapes == [[]]
    assert sps.issparse(answer)
    assert answer.shape == (16, width)
    assert answer.nnz == 0
    assert answer.dtype == np.float64


def test_a_final_state_on_the_projected_path_is_the_full_space_final_state(monkeypatch):
    """One subspace: the recombined state is expm(-1i*L*dt*nsteps) rho in the full space."""

    # Record the projectors, so that the reduction is shown to keep a proper subspace
    projector_shapes = _reduce_spy(monkeypatch)

    # Lx on the proton, which zero-track elimination confines to a proper subspace
    spin_system, generator = _coupled_pair()
    rho = state(spin_system, 'Lx', '1H')
    answer = evolution(spin_system, generator, None, rho, 1e-3, NSTEPS, 'final')

    # One proper subspace, and the state after nsteps steps, computed without the reduction
    assert len(projector_shapes) == 1 and len(projector_shapes[0]) == 1
    assert projector_shapes[0][0][0] == 16 and projector_shapes[0][0][1] < 16
    assert answer.shape == (16, 1)
    reference = sla.expm(-1j * _dense(generator) * 1e-3 * NSTEPS) @ _dense(rho)
    np.testing.assert_allclose(_dense(answer), reference, rtol=RTOL, atol=ATOL)


# The modulus of the R2025b probe's complex step, small enough that its substeps take Lx below tols.zte_tol
VANISHING_STEP_MODULUS = 1e-30


@pytest.mark.parametrize('width', [1, 3], ids=['one-state', 'three-column-stack'])
def test_a_final_state_cleared_in_its_kept_subspace_is_a_real_all_zero_matrix(monkeypatch, width):
    """A subspace is kept but clean_up() zeroes its state: R2025b's answer for the same step is real and all zero."""

    # Record the projectors, so that the reduction is shown to keep its one subspace
    projector_shapes = _reduce_spy(monkeypatch)

    # The probe's step, P=1e-30*exp(1i*pi/3)*eye(4), in place of the propagator
    step_propagator = VANISHING_STEP_MODULUS * np.exp(1j * np.pi / 3) * np.eye(4)
    monkeypatch.setattr(EVOLUTION_MODULE, 'propagator', lambda *args: step_propagator)

    # Lx, or three copies of it, on the one-proton system, whose reduction is off and keeps the unit projector
    spin_system = _liouville_system()
    generator = operator(spin_system, 'Lz', '1H')
    stack = sps.hstack([state(spin_system, 'Lx', '1H')] * width, format='csc')
    answer = evolution(spin_system, generator, None, stack, 1e-3, NSTEPS, 'final')

    # R2025b: isreal=1, issparse=1, size(rho,1) by size(rho,2), nnz=0
    assert projector_shapes == [[1]]
    assert sps.issparse(answer)
    assert answer.shape == (4, width)
    assert answer.nnz == 0
    assert answer.dtype == np.float64


def test_a_final_state_kept_in_its_subspace_is_the_stepped_state(monkeypatch):
    """The control: a step of unit modulus keeps the state, which shows that the patched step reaches the body."""

    # A unit-modulus step in place of the propagator
    step_phase = np.exp(1j * np.pi / 3)
    monkeypatch.setattr(EVOLUTION_MODULE, 'propagator', lambda *args: step_phase * np.eye(4))

    # Lx on the one-proton system, with the reduction off
    spin_system = _liouville_system()
    lx = state(spin_system, 'Lx', '1H')
    answer = evolution(spin_system, operator(spin_system, 'Lz', '1H'), None, lx, 1e-3, NSTEPS, 'final')

    # evolution.m's optimal stepping takes ceil(log2(4/log(2)))=3 substeps for one state of four
    assert answer.dtype == np.complex128
    np.testing.assert_allclose(_dense(answer), step_phase**3 * _dense(lx), rtol=RTOL, atol=ATOL)


def test_a_trajectory_on_the_projected_path_is_the_full_space_trajectory(monkeypatch):
    """One subspace: the recombined columns are expm(-1i*L*dt)^n rho in the full space."""

    # Record the projectors, so that the reduction is shown to keep a proper subspace
    projector_shapes = _reduce_spy(monkeypatch)

    # Lx on the proton, which zero-track elimination confines to a proper subspace
    spin_system, generator = _coupled_pair()
    rho = state(spin_system, 'Lx', '1H')
    answer = evolution(spin_system, generator, None, rho, 1e-3, NSTEPS, 'trajectory')

    # One proper subspace, and column n is the state after n steps, computed without the reduction
    assert len(projector_shapes) == 1 and len(projector_shapes[0]) == 1
    assert projector_shapes[0][0][0] == 16 and projector_shapes[0][0][1] < 16
    assert answer.shape == (16, NSTEPS + 1)
    step_operator = sla.expm(-1j * _dense(generator) * 1e-3)
    reference = np.hstack([np.linalg.matrix_power(step_operator, n) @ _dense(rho) for n in range(NSTEPS + 1)])
    np.testing.assert_allclose(_dense(answer), reference, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# 'total' -- real(coil'*((1i*L)\rho)) on the sparse and the dense arm
# --------------------------------------------------------------------------


TOTAL_ARMS = ['sparse', 'dense']


def _total_operands(spin_system):
    """A damped generator, one Lz coil per spin as solid_effect stacks them, and a state."""

    # L = H + 1i*R with R = -0.5, so 1i*L is invertible; clean_up() decides the arm
    generator, _ = hamiltonian(spin_system)
    generator = sps.csc_matrix(generator) + 1j * (-0.5) * sps.eye(generator.shape[0], format='csc')

    # Dense coil columns, as solid_effect's np.column_stack makes them
    coil = np.column_stack([_dense(state(spin_system, 'Lz', n)).ravel() for n in range(2)])
    rho = state(spin_system, 'Lx', '1H') + 0.5 * state(spin_system, 'Lz', '13C')
    return generator, coil, rho


def _total_system(arm):
    """The coupled pair without reduction; with clean-up off the generator stays sparse."""

    disable = ('trajlevel', 'clean-up') if arm == 'sparse' else ('trajlevel',)
    return _liouville_system(isotopes=('1H', '13C'), coupling=[[0.0, 140.0], [0.0, 0.0]], disable=disable)


def _spsolve_spy(monkeypatch):
    """Count the sparse solves the 'total' body makes, and forward each."""

    real_spsolve = sps.linalg.spsolve
    seen = []

    def spy(A, b, *args, **kwargs):
        seen.append('spsolve')
        return real_spsolve(A, b, *args, **kwargs)

    monkeypatch.setattr(sps.linalg, 'spsolve', spy)
    return seen


def _total_reference(generator, coil, rho):
    """real(coil'*((1i*L)\\rho)), computed densely and outside evolution()."""

    return np.real(_dense(coil).conj().T @ np.linalg.solve(1j * _dense(generator), _dense(rho)))


@pytest.mark.parametrize('arm', TOTAL_ARMS)
def test_total_of_a_coil_stack_is_one_row_per_coil(monkeypatch, arm):
    """The sweep's failing call in miniature: a coil stack against one state, on either arm."""

    # Record sparse solves, so that the arm taken is shown
    seen = _spsolve_spy(monkeypatch)
    spin_system = _total_system(arm)
    generator, coil, rho = _total_operands(spin_system)
    answer = evolution(spin_system, generator, coil, rho, None, None, 'total')

    # A coils-by-states matrix, as coil'*x is in MATLAB
    assert seen == (['spsolve'] if arm == 'sparse' else [])
    assert answer.shape == (2, 1)
    np.testing.assert_allclose(answer, _total_reference(generator, coil, rho), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('arm', TOTAL_ARMS)
def test_total_of_one_coil_is_a_one_by_one_matrix_on_either_arm(monkeypatch, arm):
    """real(coil'*x) is 1x1 in MATLAB; the sparse arm returned a 0-d scalar while it ravelled."""

    # One coil column and one state
    seen = _spsolve_spy(monkeypatch)
    spin_system = _total_system(arm)
    generator, coil, rho = _total_operands(spin_system)
    coil = coil[:, [1]]
    answer = evolution(spin_system, generator, coil, rho, None, None, 'total')

    # A 1x1 matrix, whichever arm ran
    assert seen == (['spsolve'] if arm == 'sparse' else [])
    assert answer.shape == (1, 1)
    np.testing.assert_allclose(answer, _total_reference(generator, coil, rho), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('arm', TOTAL_ARMS)
def test_total_of_a_stack_of_states_is_coils_by_states(monkeypatch, arm):
    """(1i*L)\\rho solves for every column of a stack; the two arms agree with each other and the .m."""

    # A coil stack against a two-state stack
    seen = _spsolve_spy(monkeypatch)
    spin_system = _total_system(arm)
    generator, coil, rho = _total_operands(spin_system)
    stack = sps.hstack([rho, state(spin_system, 'Lz', '1H')], format='csc')
    answer = evolution(spin_system, generator, coil, stack, None, None, 'total')

    # Coils by states, whichever arm ran
    assert seen == (['spsolve'] if arm == 'sparse' else [])
    assert answer.shape == (2, 2)
    np.testing.assert_allclose(answer, _total_reference(generator, coil, stack), rtol=RTOL, atol=ATOL)


def test_total_takes_none_for_both_time_arguments_under_its_own_annotations():
    """solid_effect.m and rydmr_exp.m pass [] [] to 'total'; the signature, not only the grumble, admits None."""

    # beartype checks every argument and the answer against the annotations, as the runtime type tier does
    beartype = pytest.importorskip('beartype', reason='beartype, a development dependency, checks annotations').beartype
    checked_evolution = beartype(evolution)

    # The steady-state call in miniature: a coil stack, one dense state, no time step and no step count
    spin_system = _total_system('dense')
    generator, coil, rho = _total_operands(spin_system)
    answer = checked_evolution(spin_system, generator, coil, _dense(rho), None, None, 'total')

    np.testing.assert_allclose(answer, _total_reference(generator, coil, rho), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# 'total' against the closed-form integral of a damped precession
# --------------------------------------------------------------------------


# The precession offset of spin 0 and the damping rate of every state, in rad/s
PRECESSION_OFFSET = 4.0
DAMPING_RATE = 3.0

# The offsets of the other protons, each of which leaves every Lz where it stands
OTHER_OFFSETS = [-2.5, 1.5, 0.7]

# The integrals over [0, inf) of exp(-k*t)*cos(w*t), exp(-k*t)*sin(w*t) and exp(-k*t)
ABSORPTION = DAMPING_RATE / (DAMPING_RATE**2 + PRECESSION_OFFSET**2)
DISPERSION = PRECESSION_OFFSET / (DAMPING_RATE**2 + PRECESSION_OFFSET**2)
LONGITUDINAL = 1.0 / DAMPING_RATE

# Four protons give 256 states, which clean_up() leaves sparse; one proton gives 4, which it densifies
PRECESSION_SPIN_COUNTS = [4, 1]
PRECESSION_ARM_IDS = ['four-protons-sparse-arm', 'one-proton-dense-arm']


def _damped_precession(nspins):
    """nspins protons under H = sum_j w_j Lz_j, and the generator L = H - 1i*k that damps every state."""

    # Default switches apart from reduction, so that clean_up() picks the arm as in a corpus run
    spin_system = _liouville_system(isotopes=('1H',) * nspins)

    # Spin 0 precesses at PRECESSION_OFFSET, the others at offsets of their own
    coherent = PRECESSION_OFFSET * operator(spin_system, 'Lz', 0)
    for n, offset in enumerate(OTHER_OFFSETS[: nspins - 1], start=1):
        coherent = coherent + offset * operator(spin_system, 'Lz', n)

    # L = H + 1i*R with R = -k, so every trajectory decays and 1i*L is invertible
    generator = sps.csc_matrix(coherent) - 1j * DAMPING_RATE * sps.eye(coherent.shape[0], format='csc')
    return spin_system, coherent, generator


def _precession_states(spin_system, nspins, coherent):
    """Lx and Ly of spin 0 and every Lz, after checking the facts the closed form rests on."""

    # The states as dense columns
    lx = _dense(state(spin_system, 'Lx', 0))
    ly = _dense(state(spin_system, 'Ly', 0))
    lz = [_dense(state(spin_system, 'Lz', n)) for n in range(nspins)]

    # [Lz,Lx] = 1i*Ly and [Lz,Ly] = -1i*Lx, so exp(-1i*H*t) turns Lx into cos(w*t)*Lx + sin(w*t)*Ly
    np.testing.assert_allclose(coherent @ lx, 1j * PRECESSION_OFFSET * ly, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(coherent @ ly, -1j * PRECESSION_OFFSET * lx, rtol=RTOL, atol=ATOL)

    # Every Lz commutes with H
    for lz_column in lz:
        np.testing.assert_allclose(coherent @ lz_column, 0.0, atol=ATOL)

    # Lx is orthogonal to Ly, whose coefficients are imaginary
    assert abs(np.vdot(lx, ly)) < ATOL
    assert np.array_equal(1j * np.imag(ly), ly)
    return lx, ly, lz


@pytest.mark.parametrize('nspins', PRECESSION_SPIN_COUNTS, ids=PRECESSION_ARM_IDS)
def test_total_is_the_integral_of_a_damped_precession(monkeypatch, nspins):
    """'total' integrates real(coil'*exp(-1i*L*t)*rho) over [0, inf), which is known here in closed form.

    The reference uses no solve and no matrix exponential. The Ly coil has
    imaginary coefficients, so its row also fails a projection without the
    conjugate, which a stack of Lz coils cannot show.
    """

    # Record sparse solves, so that the arm taken is shown
    seen = _spsolve_spy(monkeypatch)
    spin_system, coherent, generator = _damped_precession(nspins)
    lx, ly, lz = _precession_states(spin_system, nspins, coherent)

    # A dense coil stack, built as solid_effect builds its one Lz per spin, against a stack of two states
    coil = np.column_stack([vector.ravel() for vector in [lx, ly, *lz]])
    states = np.hstack([lx + 0.5 * lz[-1], ly])
    answer = evolution(spin_system, generator, coil, states, None, None, 'total')

    # Lx and Ly turn into each other as they decay, and each Lz decays where it stands
    integrals = np.hstack(
        [ABSORPTION * lx + DISPERSION * ly + 0.5 * LONGITUDINAL * lz[-1], -DISPERSION * lx + ABSORPTION * ly]
    )

    # Coils by states, on the arm the size decides
    assert seen == (['spsolve'] if nspins == 4 else [])
    assert answer.shape == (2 + nspins, 2)
    np.testing.assert_allclose(answer, np.real(coil.conj().T @ integrals), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('nspins', PRECESSION_SPIN_COUNTS, ids=PRECESSION_ARM_IDS)
def test_total_of_lx_detected_on_lx_is_the_one_by_one_absorption(monkeypatch, nspins):
    """One coil and one state: a 1x1 matrix holding |Lx|^2*k/(k^2+w^2), on either arm."""

    # Lx as the coil and as the state
    seen = _spsolve_spy(monkeypatch)
    spin_system, coherent, generator = _damped_precession(nspins)
    lx, _, _ = _precession_states(spin_system, nspins, coherent)
    answer = evolution(spin_system, generator, lx, lx, None, None, 'total')

    # The absorption Lorentzian at zero frequency, since the dispersion part is orthogonal to Lx
    assert seen == (['spsolve'] if nspins == 4 else [])
    assert answer.shape == (1, 1)
    np.testing.assert_allclose(answer, [[ABSORPTION * np.vdot(lx, lx).real]], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# hsqc's F1 chain on a cancelled selection, with and without reduction
# --------------------------------------------------------------------------


def _hsqc_f1_chain(spin_system):
    """hsqc's coherence selection on F1, then its F1 evolution, decoupling pulse and refocusing."""

    # Proton magnetisation after the first pulse on F2, which no pulse on the carbon can touch
    generator, _ = hamiltonian(spin_system)
    rho = step(spin_system, operator(spin_system, 'Lx', '1H'), state(spin_system, 'Lz', '1H'), np.pi / 2)

    # The pulse on F1 with coherence selection, written as hsqc writes it, which cancels
    lx_carbon = operator(spin_system, 'Lx', '13C')
    selected = step(spin_system, lx_carbon, rho, np.pi / 2) - step(spin_system, lx_carbon, rho, -np.pi / 2)

    # F1 evolution, a decoupling pulse on the proton, and the refocusing evolution
    trajectory = evolution(spin_system, generator, None, selected, 1e-3, NSTEPS, 'trajectory')
    l_plus = operator(spin_system, 'L+', '1H')
    decoupled = step(spin_system, (l_plus + l_plus.conj().T) / 2, trajectory, np.pi)
    refocused = evolution(spin_system, generator, None, decoupled, 1e-3, NSTEPS, 'refocus')
    return selected, trajectory, refocused


def test_reduction_leaves_the_hsqc_f1_chain_of_a_cancelled_selection_unchanged(monkeypatch):
    """With no subspace kept, each answer is the unreduced one: all zero, of the .m's shape, and real.

    On a state that the carbon pulse cannot touch, hsqc's selection
    step(Lx_F1,rho,pi/2)-step(Lx_F1,rho,-pi/2) cancels, and path tracing then
    keeps no subspace. A reduction that kept no subspace is where
    hsqc_strychnine failed, and hmqc_strychnine after its coherence selection.
    With reduction off, the same chain runs on the unit projector.
    Trajectory-level reduction is exact, so the two chains must agree.
    """

    # Record every projector list evolution() gets
    projector_shapes = _reduce_spy(monkeypatch)

    # The J-coupled pair with path tracing run as on a large system, and with reduction off
    pair = {'isotopes': ('1H', '13C'), 'coupling': [[0.0, 140.0], [0.0, 0.0]]}
    reduced_system = _liouville_system(**pair, disable=())
    reduced_system['tols']['merge_dim'] = 1
    unreduced_system = _liouville_system(**pair)
    selected, reduced_trajectory, reduced_refocused = _hsqc_f1_chain(reduced_system)
    _, unreduced_trajectory, unreduced_refocused = _hsqc_f1_chain(unreduced_system)

    # The selection is below the population tolerance: no subspace in either reduced call, the unit projector without
    assert np.abs(_dense(selected)).sum() <= reduced_system['tols']['subs_drop']
    assert projector_shapes == [[], [], [1], [1]]

    # Each answer is the unreduced one: an all-zero matrix of size(rho,1) by nsteps+1
    answer_pairs = [(reduced_trajectory, unreduced_trajectory), (reduced_refocused, unreduced_refocused)]
    for reduced, unreduced in answer_pairs:
        assert reduced.shape == unreduced.shape == (16, NSTEPS + 1)
        np.testing.assert_allclose(_dense(reduced), _dense(unreduced), rtol=0, atol=ATOL)
        np.testing.assert_array_equal(_dense(reduced), 0.0)

    # cell2mat of empty cells is [], and sparse([],[],[],m,n) is real and sparse
    for reduced, _ in answer_pairs:
        assert sps.issparse(reduced)
        assert reduced.dtype == np.float64


# --------------------------------------------------------------------------
# zeeman-hilb 'observable' -- the Kuprov-Edwards parallel split
# --------------------------------------------------------------------------

# A Hilbert-space acquisition: a step of 5 ms, six steps
HILBERT_TIME_STEP = 5e-3
HILBERT_NSTEPS = 6

# Pool widths, and the column blocks the default partition gives each irrep's columns over them
SPLIT_LAYOUTS = [
    (False, 3, [[3, 3, 2]]),
    (False, 20, [[1] * 8]),
    (True, 4, [[2, 2, 1, 1], [1, 1]]),
]
SPLIT_LAYOUT_IDS = ['eight-columns-over-three', 'more-workers-than-columns', 'two-irreps-over-four']


def _hilbert_operands(symmetric):
    """Three strongly coupled protons in zeeman-hilb, Lx excited and L+ detected; the outer two an S2 pair if asked."""

    # The outer two protons are equivalent, 12 Hz from the middle one at 600 MHz and coupled to it by 7 Hz
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H', '1H'], 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [1.00, 1.02, 1.00]},
        'coupling': {'scalar': [[0.0, 7.0, 3.0], [0.0, 0.0, 7.0], [0.0, 0.0, 0.0]]},
    }
    bas: dict[str, Any] = {'formalism': 'zeeman-hilb', 'approximation': 'none'}
    if symmetric:
        bas.update({'sym_spins': [[0, 2]], 'sym_group': ['S2']})
    spin_system = assume(basis(create(sys, inter), bas), 'nmr')

    # The rotating-frame Hamiltonian, the coil and the initial density matrix
    generator, _ = hamiltonian(spin_system)
    coil = state(spin_system, 'L+', '1H')
    rho = state(spin_system, 'Lx', '1H')
    return spin_system, generator, coil, rho


def _hilbert_refocus_operands():
    """A lone proton in zeeman-hilb, with its Hamiltonian and a density matrix."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0]}}
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}
    spin_system = assume(basis(create(sys, inter), bas), 'nmr')
    generator, _ = hamiltonian(spin_system)
    return spin_system, generator, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)


@pytest.mark.parametrize('storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
def test_a_bare_matrix_in_hilbert_refocus_is_refused(storage):
    """evolution.m's loop brace-indexes rho, which errors on a double matrix: it never reads the rows."""
    spin_system, generator, rho_matrix = _hilbert_refocus_operands()
    rho = storage(rho_matrix)
    untouched = _dense(rho).copy()
    with pytest.raises(ValueError, match='requires a list of density matrices'):
        evolution(spin_system, generator, None, rho, 1e-3, 1, 'refocus')
    np.testing.assert_array_equal(_dense(rho), untouched)


def test_a_list_in_hilbert_refocus_steps_each_element_by_its_place():
    """Element k takes k steps from both sides, element 0 none; the caller's list and its elements stay as they were."""
    spin_system, generator, rho = _hilbert_refocus_operands()
    stack = [rho, rho.copy(), rho.copy()]
    originals = list(stack)
    answer = evolution(spin_system, generator, None, stack, 1e-3, 2, 'refocus')

    # The two-sided propagation of each element, derived independently of evolution()
    step_operator = sla.expm(-1j * _dense(generator) * 1e-3)
    wanted = [np.linalg.matrix_power(step_operator, k) for k in range(3)]
    for k in range(3):
        np.testing.assert_allclose(answer[k], wanted[k] @ rho @ wanted[k].conj().T, rtol=RTOL, atol=ATOL)

    # A value-semantics call: the caller's list holds what it held
    assert all(element is original for element, original in zip(stack, originals))
    assert answer is not stack


@pytest.mark.parametrize('axis', [0, 2], ids=['stack-first', 'stack-last'])
def test_a_three_dimensional_stack_in_hilbert_refocus_is_refused(axis):
    """evolution.m on cat(3,rho,rho,rho) printed the brace-indexing error, by MATLAB R2025b: only a cell is a stack."""
    spin_system, generator, rho = _hilbert_refocus_operands()
    with pytest.raises(ValueError, match='requires a list of density matrices'):
        evolution(spin_system, generator, None, np.stack([rho, rho, rho], axis=axis), 1e-3, 2, 'refocus')


def test_a_one_element_list_in_hilbert_refocus_comes_back_as_it_went_in():
    """evolution.m on {rho} returned a cell holding rho, by MATLAB R2025b: its loop starts at the second element."""
    spin_system, generator, rho = _hilbert_refocus_operands()
    answer = evolution(spin_system, generator, None, [rho], 1e-3, 2, 'refocus')
    assert isinstance(answer, list) and len(answer) == 1
    np.testing.assert_array_equal(answer[0], rho)


def _two_sided_fid(generator, coil, rho, time_step, nsteps):
    """hdot(coil, P^n rho P^-n) with P = expm(-1i*H*dt): the serial two-sided form, in the full space."""

    # The step propagator and dense operands
    step_operator = sla.expm(-1j * _dense(generator) * time_step)
    coil = _dense(coil)
    rho = _dense(rho)

    # Detect, then step rho from both sides
    fid = np.zeros(nsteps + 1, dtype=complex)
    for n in range(nsteps + 1):
        fid[n] = np.sum(np.conj(coil) * rho)
        rho = step_operator @ rho @ step_operator.conj().T
    return fid


def _parfor_spy(monkeypatch):
    """Record the body, the items, the broadcast and the options of every parfor() call evolution() makes."""

    real_parfor = EVOLUTION_MODULE.parfor
    calls = []

    def spy(body, items, broadcast=(), **options):
        items = list(items)
        calls.append({'body': body, 'items': items, 'broadcast': broadcast, 'options': options})
        return real_parfor(body, items, broadcast, **options)

    monkeypatch.setattr(EVOLUTION_MODULE, 'parfor', spy)
    return calls


def _propagator_spy(monkeypatch):
    """Record the generator shape of every propagator() call evolution() makes."""

    real_propagator = EVOLUTION_MODULE.propagator
    generator_shapes = []

    def spy(spin_system, generator, time_step):
        generator_shapes.append(generator.shape)
        return real_propagator(spin_system, generator, time_step)

    monkeypatch.setattr(EVOLUTION_MODULE, 'propagator', spy)
    return generator_shapes


@pytest.mark.parametrize('storage', ['sparse', 'dense'])
def test_the_split_gives_the_two_sided_serial_answer(storage):
    """trace(coil' P^n rho P^-n) summed over column blocks is the two-sided answer, for either storage."""

    # The operands as state() gives them, or densified
    spin_system, generator, coil, rho = _hilbert_operands(symmetric=False)
    if storage == 'dense':
        coil, rho = _dense(coil), _dense(rho)
    answer = evolution(spin_system, generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS, 'observable')

    # A complex vector, equal to the serial form's
    assert answer.shape == (HILBERT_NSTEPS + 1,)
    assert np.iscomplexobj(answer)
    reference = _two_sided_fid(generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS)
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


def test_the_split_sums_its_irreps_to_the_full_space_answer(monkeypatch):
    """Both S2 irreps are kept, and their fids add up to the two-sided answer of the full space."""

    # Record the projectors, so the split into two irreps is shown to happen
    projector_shapes = _reduce_spy(monkeypatch)
    spin_system, generator, coil, rho = _hilbert_operands(symmetric=True)
    answer = evolution(spin_system, generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS, 'observable')

    # Six symmetric and two antisymmetric states, summed back to the full-space answer
    assert projector_shapes == [[(8, 6), (8, 2)]]
    reference = _two_sided_fid(generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS)
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('symmetric, pool_width, block_widths', SPLIT_LAYOUTS, ids=SPLIT_LAYOUT_IDS)
def test_each_irrep_hands_the_pool_column_blocks_of_rho_and_of_the_identity(
    monkeypatch, symmetric, pool_width, block_widths
):
    """One parfor per irrep, over column blocks of rho_sub and of speye, with P_sub and coil_sub broadcast."""

    # Record what each parfor receives, with a pool of a known width
    calls = _parfor_spy(monkeypatch)
    monkeypatch.setattr(EVOLUTION_MODULE, 'poolsize', lambda: pool_width, raising=False)
    spin_system, generator, coil, rho = _hilbert_operands(symmetric)
    answer = evolution(spin_system, generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS, 'observable')

    # The irreps' projectors, or the unit projector
    projectors = [irrep['projector'] for irrep in spin_system['bas']['irrep']] if symmetric else [sps.eye(8)]
    assert len(calls) == len(projectors)
    assert [call['body'] for call in calls] == [EVOLUTION_MODULE._evolution_split_algorithm] * len(projectors)
    for call, projector, widths in zip(calls, projectors, block_widths):
        # The local fids are summed
        assert call['options'] == {'reduction': python_operator.add}

        # The items are rho_sub and the identity, cut into consecutive column blocks
        rho_blocks = [item[0] for item in call['items']]
        cov_blocks = [item[1] for item in call['items']]
        assert [block.shape[1] for block in rho_blocks] == widths
        assert [block.shape[1] for block in cov_blocks] == widths
        projector = _dense(projector)
        rho_sub = projector.conj().T @ _dense(rho) @ projector
        np.testing.assert_allclose(np.hstack([_dense(block) for block in rho_blocks]), rho_sub, rtol=0, atol=ATOL)
        np.testing.assert_array_equal(np.hstack([_dense(block) for block in cov_blocks]), np.eye(sum(widths)))

        # Every worker gets the irrep's propagator and coil, and the step count
        step_operator, coil_sub, nsteps = call['broadcast']
        generator_sub = projector.conj().T @ _dense(generator) @ projector
        np.testing.assert_allclose(
            _dense(step_operator), sla.expm(-1j * generator_sub * HILBERT_TIME_STEP), rtol=RTOL, atol=ATOL
        )
        np.testing.assert_allclose(_dense(coil_sub), projector.conj().T @ _dense(coil) @ projector, rtol=0, atol=ATOL)
        assert nsteps == HILBERT_NSTEPS

    # The folded fids are the two-sided answer
    reference = _two_sided_fid(generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS)
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


def test_a_worker_propagates_two_sided_in_the_full_space(monkeypatch):
    """Inside a parallel loop the .m avoids spmd: one full-space propagator, no parfor, and the same answer."""

    # Pretend to be a pool worker, and record parfor calls and propagator generators
    calls = _parfor_spy(monkeypatch)
    generator_shapes = _propagator_spy(monkeypatch)
    monkeypatch.setattr(EVOLUTION_MODULE, 'isworkernode', lambda: True, raising=False)

    # With symmetry, so that the projectors would split the space
    spin_system, generator, coil, rho = _hilbert_operands(symmetric=True)
    answer = evolution(spin_system, generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS, 'observable')

    # The full-space generator, propagated from both sides in this process
    assert calls == []
    assert generator_shapes == [(8, 8)]
    reference = _two_sided_fid(generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS)
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# zeeman-hilb 'observable' -- each worker's share of the split, derived by hand
# --------------------------------------------------------------------------

# The first spin 37 Hz off resonance, coupled by 9 Hz to a second spin 11 Hz below resonance
DOUBLET_OFFSET = 37.0
PARTNER_OFFSET = -11.0
DOUBLET_COUPLING = 9.0

# Pool widths, and the columns of |aa>, |ab>, |ba>, |bb> each worker holds: the first rem(4, width) take one more
WORKER_COLUMNS = [
    (0, [[0, 1, 2, 3]]),
    (1, [[0, 1, 2, 3]]),
    (2, [[0, 1], [2, 3]]),
    (3, [[0, 1], [2], [3]]),
    (4, [[0], [1], [2], [3]]),
    (6, [[0], [1], [2], [3]]),
]
WORKER_COLUMN_IDS = ['no-pool', 'one-worker', 'two-workers', 'three-workers', 'four-workers', 'six-workers']


def _weak_doublet(storage):
    """A zeeman-hilb two-spin system, with H, coil and rho built by hand in the |aa>, |ab>, |ba>, |bb> basis."""

    # The package supplies only the four-state basis and its settings
    spin_system = test_spin_system(
        {'magnet': 14.1, 'isotopes': ['1H', '13C']},
        {'zeeman': {'scalar': [0.0, 0.0]}},
        {'formalism': 'zeeman-hilb', 'approximation': 'none'},
    )

    # Single-spin operators, alpha first
    spin_z = np.diag([0.5, -0.5])
    spin_plus = np.array([[0.0, 1.0], [0.0, 0.0]])
    spin_x = (spin_plus + spin_plus.T) / 2
    unit = np.eye(2)

    # Both offsets and the secular coupling, in angular frequency
    zeeman_terms = DOUBLET_OFFSET * np.kron(spin_z, unit) + PARTNER_OFFSET * np.kron(unit, spin_z)
    coupling_term = DOUBLET_COUPLING * np.kron(spin_z, spin_z)
    generator = 2 * np.pi * (zeeman_terms + coupling_term)

    # Lx on the first spin, detected through L+ on the first spin
    rho = np.kron(spin_x, unit)
    coil = np.kron(spin_plus, unit)

    # Sparse storage, as the package's own operators come, when asked
    if storage == 'sparse':
        generator, coil, rho = sps.csc_matrix(generator), sps.csc_matrix(coil), sps.csc_matrix(rho)
    return spin_system, generator, coil, rho


def _doublet_lines():
    """Each column's term of trace(P^-n coil' P^n rho): none from |aa> and |ab>, one doublet line from |ba> and |bb>."""

    # The acquisition's time points
    times = HILBERT_TIME_STEP * np.arange(HILBERT_NSTEPS + 1)

    # P is diagonal, so column j keeps only conj(P_jj^n) coil'_jk P_kk^n rho_kj, half a line where it is not zero
    upper_line = 0.5 * np.exp(-2j * np.pi * (DOUBLET_OFFSET + DOUBLET_COUPLING / 2) * times)
    lower_line = 0.5 * np.exp(-2j * np.pi * (DOUBLET_OFFSET - DOUBLET_COUPLING / 2) * times)
    no_line = np.zeros(HILBERT_NSTEPS + 1, dtype=complex)
    return [no_line, no_line, upper_line, lower_line]


def _doublet():
    """The first spin's doublet, exp(-2i*pi*offset*t)*cos(pi*J*t): the two lines summed."""

    # The acquisition's time points
    times = HILBERT_TIME_STEP * np.arange(HILBERT_NSTEPS + 1)

    # Precession at the offset, modulated by the coupling
    return np.exp(-2j * np.pi * DOUBLET_OFFSET * times) * np.cos(np.pi * DOUBLET_COUPLING * times)


def _parfor_result_spy(monkeypatch):
    """Run every parfor() call evolution() makes with no fold, keep each item's result, then fold them as asked."""

    # The real parfor(), and the record of every call
    real_parfor = EVOLUTION_MODULE.parfor
    calls = []

    def spy(body, items, broadcast=(), **options):
        # Each item's own result, from the real parfor()
        items = list(items)
        reduction = options.pop('reduction', None)
        results = real_parfor(body, items, broadcast, **options)
        calls.append({'items': items, 'results': results, 'reduction': reduction, 'options': options})

        # Folded in item order, as parfor() folds
        return results if reduction is None else functools.reduce(reduction, results)

    monkeypatch.setattr(EVOLUTION_MODULE, 'parfor', spy)
    return calls


@pytest.mark.parametrize('storage', ['sparse', 'dense'])
@pytest.mark.parametrize('pool_width', [1, 3, 4])
def test_a_weak_doublet_is_detected_whatever_the_pool_width(monkeypatch, storage, pool_width):
    """The split detects exp(-2i*pi*offset*t)*cos(pi*J*t), derived by hand, as the serial form does, at any width."""

    # A pool of a known width
    monkeypatch.setattr(EVOLUTION_MODULE, 'poolsize', lambda: pool_width, raising=False)
    spin_system, generator, coil, rho = _weak_doublet(storage)
    answer = evolution(spin_system, generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS, 'observable')

    # A complex vector, the doublet
    assert answer.shape == (HILBERT_NSTEPS + 1,)
    np.testing.assert_allclose(answer, _doublet(), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('pool_width, worker_columns', WORKER_COLUMNS, ids=WORKER_COLUMN_IDS)
def test_each_worker_detects_the_doublet_lines_of_its_own_columns(monkeypatch, pool_width, worker_columns):
    """Worker k's fid is hdot(coil*P^n*E_k, P^n*rho*E_k): the lines of its own columns, derived by hand."""

    # A pool of a known width, and every parfor() item's own result kept
    calls = _parfor_result_spy(monkeypatch)
    monkeypatch.setattr(EVOLUTION_MODULE, 'poolsize', lambda: pool_width, raising=False)
    spin_system, generator, coil, rho = _weak_doublet('sparse')
    answer = evolution(spin_system, generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS, 'observable')

    # One irrep, so one parfor(), left free to run in parallel, with one item per worker
    assert len(calls) == 1
    [call] = calls
    assert not call['options'].get('serial', False)
    assert len(call['items']) == len(worker_columns)

    # Each item is the worker's columns of rho and of the identity
    for (rho_block, cov_block), columns in zip(call['items'], worker_columns):
        np.testing.assert_array_equal(_dense(rho_block), _dense(rho)[:, columns])
        np.testing.assert_array_equal(_dense(cov_block), np.eye(4)[:, columns])

    # Each worker detects the lines of its own columns, and nothing else
    lines = _doublet_lines()
    for fid_local, columns in zip(call['results'], worker_columns):
        np.testing.assert_allclose(fid_local, sum(lines[column] for column in columns), rtol=RTOL, atol=ATOL)

    # The fold is the doublet
    np.testing.assert_allclose(answer, _doublet(), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# A float step count, which evolution.m takes as the double it always is
# --------------------------------------------------------------------------


FLOAT_STEP_COUNTS = [float, np.float64, np.float32]
FLOAT_STEP_COUNT_IDS = ['python-float', 'float64', 'float32']
COUNTING_OUTPUTS = ['trajectory', 'observable', 'multichannel']
LIOUVILLE_ARMS = ['propagator', 'krylov']

# MATLAB R2025b, one proton, L=operator(ss,'Lz','1H'), rho=state(ss,'Lx','1H'), coil=state(ss,'L+','1H') at step 1e-4,
# printed to eight significant digits: evolution(ss,L,coil,rho,1e-4,N,'observable') for N=3, 3.0 and single(3) alike,
# and evolution(ss,L,[],rho,1e-4,3.5,'final')
MATLAB_TIME_STEP = 1e-4
MATLAB_OBSERVABLE = np.array([0.25, 0.25 - 2.5e-05j, 0.25 - 5e-05j, 0.24999999 - 7.4999999e-05j])
MATLAB_FINAL_AT_THREE_AND_A_HALF = np.array([0.0, -0.35355337 + 0.00012374368j, 0.0, 0.35355337 + 0.00012374368j])
MATLAB_DIGITS = 5e-8

# The same call with clean-up disabled, sparse coil and rho and a sparse product, printed to twelve significant digits
MATLAB_SPARSE_OBSERVABLE = np.array(
    [
        0.25,
        0.24999999875 - 2.49999999583e-05j,
        0.249999995 - 4.99999996667e-05j,
        0.24999998875 - 7.4999998875e-05j,
    ]
)
MATLAB_SPARSE_DIGITS = 1e-11


def _counting_operands(spin_system, output):
    """Lz generator, the coil an output detects with (None for a state), and Lx as the initial state."""

    generator = operator(spin_system, 'Lz', '1H')
    rho = state(spin_system, 'Lx', '1H')
    if output in ('trajectory', 'final'):
        return generator, None, rho
    coil = state(spin_system, 'L+', '1H')
    if output == 'multichannel':
        coil = sps.hstack([coil, state(spin_system, 'Lz', '1H')], format='csc')
    return generator, coil, rho


def _arm_system(arm):
    """The one-proton system, sent to the propagator or to the Krylov arm of each body."""

    return _liouville_system(krylov_tol=1 if arm == 'krylov' else None)


@pytest.mark.parametrize('count_class', FLOAT_STEP_COUNTS, ids=FLOAT_STEP_COUNT_IDS)
@pytest.mark.parametrize('output', COUNTING_OUTPUTS)
@pytest.mark.parametrize('arm', LIOUVILLE_ARMS)
def test_a_whole_float_step_count_is_the_integer_it_equals(monkeypatch, arm, output, count_class):
    """F(3.0) is F(3), bit for bit: a float once raised TypeError where np.zeros and range() size the answer."""

    # The arm is the one asked for
    seen = _krylov_spy(monkeypatch)
    spin_system = _arm_system(arm)
    generator, coil, rho = _counting_operands(spin_system, output)
    answer_int = evolution(spin_system, generator, coil, rho, TIME_STEP, NSTEPS, output)
    answer_float = evolution(spin_system, generator, coil, rho, TIME_STEP, count_class(NSTEPS), output)
    assert bool(seen) == (arm == 'krylov')

    # Same storage, same shape, same class, same bits
    assert type(answer_float) is type(answer_int)
    assert answer_float.shape == answer_int.shape
    assert answer_float.dtype == answer_int.dtype
    np.testing.assert_array_equal(_dense(answer_float), _dense(answer_int))


@pytest.mark.parametrize('count_class', FLOAT_STEP_COUNTS, ids=FLOAT_STEP_COUNT_IDS)
def test_a_whole_float_step_count_passes_the_polyadic_forward(monkeypatch, count_class):
    """The forward to krylov() is reached with a step count that counts."""

    seen = _krylov_spy(monkeypatch)
    spin_system = _liouville_system()
    generator, coil, rho = _counting_operands(spin_system, 'observable')
    polyadic = _polyadic(generator)
    answer_int = evolution(spin_system, polyadic, coil, rho, TIME_STEP, NSTEPS, 'observable')
    answer_float = evolution(spin_system, polyadic, coil, rho, TIME_STEP, count_class(NSTEPS), 'observable')
    assert len(seen) == 2
    assert answer_float.shape == (NSTEPS + 1,)
    np.testing.assert_array_equal(answer_float, answer_int)


@pytest.mark.parametrize('count_class', FLOAT_STEP_COUNTS, ids=FLOAT_STEP_COUNT_IDS)
@pytest.mark.parametrize('form', ['split', 'list-stack', 'trajectory'])
def test_a_whole_float_step_count_counts_in_hilbert_space(form, count_class):
    """The zeeman-hilb sizing sites take it too: the split's fid, a stack's matrix and a trajectory's list."""

    # Each form as its branch of the zeeman-hilb arm receives it
    spin_system, generator, coil, rho = _hilbert_operands(symmetric=False)
    output = 'trajectory' if form == 'trajectory' else 'observable'
    state_argument = [rho, rho] if form == 'list-stack' else rho
    answer_int = evolution(spin_system, generator, coil, state_argument, HILBERT_TIME_STEP, HILBERT_NSTEPS, output)
    answer_float = evolution(
        spin_system, generator, coil, state_argument, HILBERT_TIME_STEP, count_class(HILBERT_NSTEPS), output
    )

    # A trajectory is a list of density matrices, and the others an array
    if form == 'trajectory':
        assert len(answer_float) == len(answer_int) == HILBERT_NSTEPS + 1
        for element_float, element_int in zip(answer_float, answer_int):
            np.testing.assert_array_equal(_dense(element_float), _dense(element_int))
    else:
        assert answer_float.shape == answer_int.shape
        np.testing.assert_array_equal(answer_float, answer_int)


@pytest.mark.parametrize('count', [3, 3.0, np.float32(3.0)], ids=['int', 'python-float', 'float32'])
def test_the_observable_of_a_step_count_is_matlabs(count):
    """MATLAB's 'observable' for one proton, the same for an integer and for a float step count."""

    spin_system = _liouville_system()
    generator, coil, rho = _counting_operands(spin_system, 'observable')
    answer = evolution(spin_system, generator, coil, rho, MATLAB_TIME_STEP, count, 'observable')
    assert answer.shape == (4,)
    np.testing.assert_allclose(answer, MATLAB_OBSERVABLE, rtol=MATLAB_DIGITS, atol=0.0)


@pytest.mark.parametrize('output', COUNTING_OUTPUTS)
@pytest.mark.parametrize('arm', LIOUVILLE_ARMS)
def test_a_step_count_with_a_fraction_is_still_refused(arm, output):
    """MATLAB raises 'Size inputs must be integers.' at 3.5, so a fraction must never be truncated to count steps."""

    spin_system = _arm_system(arm)
    generator, coil, rho = _counting_operands(spin_system, output)
    with pytest.raises(TypeError, match='cannot be interpreted as an integer'):
        evolution(spin_system, generator, coil, rho, TIME_STEP, 3.5, output)


@pytest.mark.parametrize('count', [3.0, 3.5, np.float32(3.0)], ids=['whole', 'fraction', 'float32'])
@pytest.mark.parametrize('arm', LIOUVILLE_ARMS)
def test_final_multiplies_by_the_step_count_it_was_given(arm, count):
    """'final' never counted: its time is timestep*nsteps, which keeps a fraction and a float32 product."""

    # One step of the product is the same step as nsteps of the factor
    spin_system = _arm_system(arm)
    generator, _, rho = _counting_operands(spin_system, 'final')
    answer = evolution(spin_system, generator, None, rho, TIME_STEP, count, 'final')
    reference = evolution(spin_system, generator, None, rho, TIME_STEP * count, 1, 'final')
    np.testing.assert_array_equal(_dense(answer), _dense(reference))


@pytest.mark.parametrize('count', [3.0, 3.5, np.float32(3.0)], ids=['whole', 'fraction', 'float32'])
def test_final_multiplies_by_the_step_count_in_hilbert_space(count):
    """The zeeman-hilb 'final' takes one propagator of timestep*nsteps, as the Liouville arms take one time."""

    spin_system, generator, _, rho = _hilbert_operands(symmetric=False)
    answer = evolution(spin_system, generator, None, rho, HILBERT_TIME_STEP, count, 'final')
    reference = evolution(spin_system, generator, None, rho, HILBERT_TIME_STEP * count, 1, 'final')
    np.testing.assert_array_equal(_dense(answer), _dense(reference))


def test_final_at_a_fractional_step_count_is_matlabs():
    """MATLAB's 'final' at 3.5 steps, on the one output a fraction has always reached."""

    spin_system = _liouville_system()
    generator, _, rho = _counting_operands(spin_system, 'final')
    answer = evolution(spin_system, generator, None, rho, MATLAB_TIME_STEP, 3.5, 'final')
    np.testing.assert_allclose(_dense(answer).ravel(), MATLAB_FINAL_AT_THREE_AND_A_HALF, rtol=MATLAB_DIGITS, atol=1e-15)


def test_the_signature_admits_a_float_step_count():
    """The grumble's float passes the annotations too, as the runtime type tier checks them."""

    # beartype checks every argument and the answer against the annotations
    beartype = pytest.importorskip('beartype', reason='beartype, a development dependency, checks annotations').beartype
    spin_system = _liouville_system()
    generator, coil, rho = _counting_operands(spin_system, 'observable')
    answer = beartype(evolution)(spin_system, generator, coil, rho, TIME_STEP, 3.0, 'observable')
    assert answer.shape == (NSTEPS + 1,)


# --------------------------------------------------------------------------
# A sparse 'observable' product
# --------------------------------------------------------------------------


OBSERVABLE_FILL_ARMS = ['cpu', 'gpu']
OBSERVABLE_FILL_ARM_IDS = ['cpu-arm', 'gpu-arm-on-host']
OBSERVABLE_WIDTHS = [(1, (NSTEPS + 1,)), (2, (NSTEPS + 1, 2))]
OBSERVABLE_WIDTH_IDS = ['one-state', 'two-column-stack']


def _observable_state(rho, width):
    """Lx, or a stack of Lx and twice Lx, as a sparse matrix."""

    return rho if width == 1 else sps.hstack([rho, 2.0 * rho], format='csc')


def _matlab_sparse_observable(width):
    """MATLAB's answer for one state or for that stack, in evolution()'s shape for it."""

    return MATLAB_SPARSE_OBSERVABLE if width == 1 else MATLAB_SPARSE_OBSERVABLE[:, None] * np.array([1.0, 2.0])


@pytest.mark.parametrize('width, shape', OBSERVABLE_WIDTHS, ids=OBSERVABLE_WIDTH_IDS)
@pytest.mark.parametrize('arm', OBSERVABLE_FILL_ARMS, ids=OBSERVABLE_FILL_ARM_IDS)
def test_a_sparse_observable_product_fills_the_answer(monkeypatch, arm, width, shape):
    """With clean-up disabled coil'*rho stays sparse, which has no .ravel(); MATLAB's assignment takes it."""

    # Record what reaches _to_dense, so that the sparse product is shown to occur
    real_to_dense = EVOLUTION_MODULE._to_dense
    arguments = []

    def recorder(A):
        arguments.append(sps.issparse(A))
        return real_to_dense(A)

    monkeypatch.setattr(EVOLUTION_MODULE, '_to_dense', recorder)

    # MATLAB's call, on the arm asked for
    spin_system = _refocus_system(arm, disable=('trajlevel', 'clean-up'))
    generator, coil, rho = _counting_operands(spin_system, 'observable')
    rho = _observable_state(rho, width)
    answer = evolution(spin_system, generator, coil, rho, MATLAB_TIME_STEP, NSTEPS, 'observable')

    # The first product, taken before any propagator step, is the sparse one; the answer is full and MATLAB's
    assert arguments[0] is True
    assert isinstance(answer, np.ndarray)
    assert answer.shape == shape
    np.testing.assert_allclose(answer, _matlab_sparse_observable(width), rtol=MATLAB_SPARSE_DIGITS, atol=0.0)


@pytest.mark.parametrize('width, shape', OBSERVABLE_WIDTHS, ids=OBSERVABLE_WIDTH_IDS)
@pytest.mark.parametrize('disable', [('trajlevel',), ('trajlevel', 'clean-up')], ids=['clean-up-on', 'clean-up-off'])
def test_a_dense_observable_product_gives_what_it_always_gave(disable, width, shape):
    """The controls that always worked: dense operands, with clean-up on and off, are MATLAB's answer."""

    # Densified here, the operands leave the product dense whatever clean_up() does
    spin_system = _liouville_system(disable=disable)
    generator, coil, rho = _counting_operands(spin_system, 'observable')
    coil, rho = _dense(coil), _dense(_observable_state(rho, width))
    answer = evolution(spin_system, generator, coil, rho, MATLAB_TIME_STEP, NSTEPS, 'observable')
    assert answer.shape == shape
    np.testing.assert_allclose(answer, _matlab_sparse_observable(width), rtol=MATLAB_SPARSE_DIGITS, atol=0.0)


@pytest.mark.parametrize('output, products', [('trajectory', NSTEPS + 1), ('observable', 2 * (NSTEPS + 1))])
def test_the_gpu_arm_takes_its_products_through_the_cusparse_fallback(monkeypatch, output, products):
    """The GPU bodies of the trajectory and observable outputs leave the state as it came, so a sparse state makes
    their propagator and detection products sparse-sparse on the device, which cuSPARSE can refuse. Every such product
    goes through mtimes_fallback, and the answer is the one the products give."""

    calls = []

    def recorder(spin_system, a, b):
        calls.append(output)
        return a @ b

    monkeypatch.setattr(EVOLUTION_MODULE, 'mtimes_fallback', recorder)
    spin_system = _refocus_system('gpu')
    generator, coil, rho = _counting_operands(spin_system, output)
    answer = evolution(spin_system, generator, coil, rho, MATLAB_TIME_STEP, NSTEPS, output)
    assert len(calls) == products
    if output == 'observable':
        np.testing.assert_allclose(answer, MATLAB_OBSERVABLE, rtol=MATLAB_DIGITS, atol=0.0)


# --------------------------------------------------------------------------
# evolution.m: nworkers=poolsize -- the split follows sys['parallel']
# --------------------------------------------------------------------------


def test_the_split_cuts_one_column_block_per_worker_asked_for(monkeypatch):
    """Three workers asked for on eight CPUs: evolution.m cuts rho_sub into poolsize() blocks, so three, not eight."""
    import os

    from spintropy.kernel.utilities import parallel

    # Eight CPUs, no pool, and the three protons of the split tests in a session that asked for three workers
    monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
    monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(8)))
    parallel._shutdown_pool()
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H', '1H'], 'output': 'hush', 'parallel': ['processes', 3]}
    inter = {
        'zeeman': {'scalar': [1.00, 1.02, 1.00]},
        'coupling': {'scalar': [[0.0, 7.0, 3.0], [0.0, 0.0, 7.0], [0.0, 0.0, 0.0]]},
    }
    spin_system = assume(basis(create(sys, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'}), 'nmr')
    generator, _ = hamiltonian(spin_system)
    coil = state(spin_system, 'L+', '1H')
    rho = state(spin_system, 'Lx', '1H')

    # Record the blocks parfor() is handed, and run them in this process
    real_parfor = EVOLUTION_MODULE.parfor
    block_widths = []

    def recorder(body, items, broadcast=(), **options):
        items = list(items)
        block_widths.append([rho_block.shape[1] for rho_block, _ in items])
        return real_parfor(body, items, broadcast, **{**options, 'serial': True})

    monkeypatch.setattr(EVOLUTION_MODULE, 'parfor', recorder)
    answer = evolution(spin_system, generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS, 'observable')

    # The default partition of eight columns over three workers, and the two-sided answer
    assert block_widths == [[3, 3, 2]]
    reference = _two_sided_fid(generator, coil, rho, HILBERT_TIME_STEP, HILBERT_NSTEPS)
    np.testing.assert_allclose(answer, reference, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# evolution.m indexes L_sub, rho_sub and coil_sub or projectors by the loop variable: a worker is sent its own subspace
# --------------------------------------------------------------------------

# The six outputs of the Liouville-space branch, and what the third slice of an item is in each
SLICED_OUTPUTS = [
    ('final', 'projector'),
    ('total', 'coil'),
    ('trajectory', 'projector'),
    ('refocus', 'projector'),
    ('observable', 'coil'),
    ('multichannel', 'coil'),
]


def _two_irrep_problem(output):
    """A permutation-symmetric 1H-1H pair that reduce() splits into two irreps, with operands for one output."""

    # The pair of test_a_stack_split_over_two_symmetry_subspaces, both S2 irreps kept, zero-track elimination off
    spin_system = create(
        {'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush'},
        {'zeeman': {'scalar': [1.0, 1.0]}, 'coupling': {'scalar': [[0.0, 7.0], [0.0, 0.0]]}},
    )
    bas: dict[str, Any] = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    bas.update({'sym_spins': [[0, 1]], 'sym_group': ['S2'], 'sym_a1g_only': False})
    spin_system = basis(spin_system, bas)
    spin_system['sys']['disable'] = sorted(set(spin_system['sys']['disable']) | {'zte'})

    # A symmetric generator, damped for 'total' so that 1i*L is invertible
    generator = operator(spin_system, 'Lz', '1H') + 30.0 * operator(spin_system, 'Lx', '1H')
    generator = generator + 25.0 * operator(spin_system, ['Lz', 'Lz'], [0, 1])
    if output == 'total':
        generator = sps.csc_matrix(generator) - 0.5j * sps.eye(generator.shape[0], format='csc')

    # A two-channel coil, and a three-state stack or, for 'trajectory', one state
    coil = sps.hstack([state(spin_system, 'Lx', '1H'), state(spin_system, 'Lz', 0)], format='csc')
    stack = sps.hstack(
        [state(spin_system, 'Lz', 0), state(spin_system, 'Lx', 1), state(spin_system, 'Lz', '1H')], format='csc'
    )
    rho = stack[:, [1]] if output == 'trajectory' else stack
    return spin_system, generator, coil, rho


def _sliced_reference(output, generator, coil, rho, time_step, nsteps):
    """The answer of one output in the full space, from scipy's expm and numpy's solve."""

    # The integral needs no propagator
    generator, coil, rho = _dense(generator), _dense(coil), _dense(rho)
    if output == 'total':
        return np.real(coil.conj().T @ np.linalg.solve(1j * generator, rho))

    # Every other output is powers of one step
    step_operator = sla.expm(-1j * generator * time_step)
    if output == 'final':
        return np.linalg.matrix_power(step_operator, nsteps) @ rho
    if output == 'trajectory':
        return np.hstack([np.linalg.matrix_power(step_operator, n) @ rho for n in range(nsteps + 1)])
    if output == 'refocus':
        return np.hstack([np.linalg.matrix_power(step_operator, n) @ rho[:, [n]] for n in range(rho.shape[1])])
    if output == 'observable':
        return np.vstack([coil.conj().T @ np.linalg.matrix_power(step_operator, n) @ rho for n in range(nsteps + 1)])
    return _reference(generator, coil, rho, time_step, nsteps)


def _projector_spy(monkeypatch):
    """Keep the projectors of every reduce() call evolution() makes."""

    # Forward each call and keep what it returns
    real_reduce = EVOLUTION_MODULE.reduce
    kept = []

    def spy(*args):
        projectors = real_reduce(*args)
        kept.append(projectors)
        return projectors

    monkeypatch.setattr(EVOLUTION_MODULE, 'reduce', spy)
    return kept


@pytest.mark.parametrize('output, third', SLICED_OUTPUTS, ids=[name for name, _ in SLICED_OUTPUTS])
def test_each_subspace_is_an_item_and_the_broadcast_holds_no_subspace(monkeypatch, output, third):
    """Every worker is sent the broadcast, so it holds the spin system and numbers only; an item is one subspace's
    number, generator, states and projector or coil, which goes to the one worker that runs it."""

    # Record the projectors and the loop's items and broadcast
    kept = _projector_spy(monkeypatch)
    calls = _parfor_spy(monkeypatch)
    spin_system, generator, coil, rho = _two_irrep_problem(output)
    # 'observable' takes one coil: Lz of the first spin, which has a part in each irrep
    single_coil = coil[:, [1]] if output == 'observable' else coil
    time_step, nsteps = (None, None) if output == 'total' else (1e-3, NSTEPS)
    answer = evolution(
        spin_system, generator, None if third == 'projector' else single_coil, rho, time_step, nsteps, output
    )

    # One loop over the two irreps
    assert len(kept) == 1 and len(calls) == 1
    projectors = kept[0]
    assert [projector.shape for projector in projectors] == [(16, 10), (16, 6)]
    call = calls[0]

    # The broadcast: the spin system, the subspace count, and whatever timing the output takes
    assert call['broadcast'][0] is spin_system
    assert call['broadcast'][1] == len(projectors)
    assert all(element is None or isinstance(element, (int, float)) for element in call['broadcast'][1:])
    assert len(call['broadcast']) <= 4

    # The items: one per subspace, each holding that subspace's projections and nothing of the other's
    assert len(call['items']) == len(projectors)
    for number, (item, projector) in enumerate(zip(call['items'], projectors)):
        sub, generator_slice, rho_slice, third_slice = item
        assert sub == number
        np.testing.assert_allclose(
            _dense(generator_slice), _dense(projector.conj().T @ generator @ projector), rtol=RTOL, atol=ATOL
        )
        np.testing.assert_allclose(_dense(rho_slice), _dense(projector.conj().T @ rho), rtol=RTOL, atol=ATOL)
        if third == 'projector':
            assert third_slice is projector
        else:
            np.testing.assert_allclose(
                _dense(third_slice), _dense(projector.conj().T @ single_coil), rtol=RTOL, atol=ATOL
            )

    # The subspaces recombine to the full-space answer
    reference = _sliced_reference(output, generator, single_coil, rho, time_step, nsteps)
    np.testing.assert_allclose(_dense(answer).reshape(reference.shape), reference, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('output, third', SLICED_OUTPUTS, ids=[name for name, _ in SLICED_OUTPUTS])
def test_what_every_worker_is_sent_does_not_grow_with_the_subspaces(monkeypatch, output, third):
    """Pickled on its own, what the broadcast holds beyond the spin system is a few numbers: no generator, state,
    coil or projector rides in it."""
    # Record the loop's broadcast
    calls = _parfor_spy(monkeypatch)
    spin_system, generator, coil, rho = _two_irrep_problem(output)
    # 'observable' takes one coil: Lz of the first spin, which has a part in each irrep
    single_coil = coil[:, [1]] if output == 'observable' else coil
    time_step, nsteps = (None, None) if output == 'total' else (1e-3, NSTEPS)
    evolution(spin_system, generator, None if third == 'projector' else single_coil, rho, time_step, nsteps, output)

    # Apart from the spin system, pickled apart from it, the broadcast is under one hundred bytes
    broadcast = calls[0]['broadcast']
    assert broadcast[0] is spin_system
    assert len(pickle.dumps(broadcast[1:])) < 100


@pytest.mark.parametrize('output, third', SLICED_OUTPUTS, ids=[name for name, _ in SLICED_OUTPUTS])
def test_each_subspace_reports_its_number_out_of_the_subspace_count(monkeypatch, output, third):
    """evolution.m: 'evolving subspace ' num2str(sub) ' of ' num2str(nsubs) '...', one-based, in all six loops."""

    # Record what is reported, and run the loop in this process so that the bodies report here
    reported = []
    monkeypatch.setattr(EVOLUTION_MODULE, 'report', lambda spin_system, message: reported.append(message))
    real_parfor = EVOLUTION_MODULE.parfor

    def in_process(body, items, broadcast=(), **options):
        return real_parfor(body, items, broadcast, **{**options, 'serial': True})

    monkeypatch.setattr(EVOLUTION_MODULE, 'parfor', in_process)
    spin_system, generator, coil, rho = _two_irrep_problem(output)

    # 'observable' takes one coil: Lz of the first spin, which has a part in each irrep
    single_coil = coil[:, [1]] if output == 'observable' else coil
    time_step, nsteps = (None, None) if output == 'total' else (1e-3, NSTEPS)
    evolution(spin_system, generator, None if third == 'projector' else single_coil, rho, time_step, nsteps, output)

    # One line per subspace, in loop order
    lines = [message for message in reported if message.startswith('evolving subspace')]
    assert lines == ['evolving subspace 1 of 2...', 'evolving subspace 2 of 2...']
