"""Tests for experiments/slowpass.py: GMRES parity and the
serial-vs-parallel equivalence of the three ``parfor`` bodies.

**The GMRES call.** Spinach's GMRES loop calls

    gmres(1i*L+1i*freq(n)*Id, rho0, 10, 1e-6, numel(rho0), M1, M2)

with ONE output, and accumulates the result unconditionally. Two things are
pinned:

1. ``restart`` is passed as 10. SciPy's default ``min(20, n)`` would be a
   different Krylov subspace, hence a different convergence path and
   different numbers.

2. The accumulation is not gated on ``if info == 0:``. MATLAB's single-output
   gmres NEVER errors: on a failure flag it returns an iterate and displays a
   diagnostic. Skipping the accumulation would leave the preallocated ZERO in
   the spectrum -- finite, so no output check would object and the corrupt
   point would be emitted silently.

The GMRES branch only runs for subspaces above 5000, so these tests drive it
by calling ``_slowpass_gmres_algorithm`` directly rather than building a
system that large.

**The ILU preconditioner.** slowpass.m factorises its shifted Liouvillian
with ``ilu(..., struct('type','crout','droptol',1e-3))``. Crout's ILU keeps
the rows and columns in their natural order and pivots no row; SciPy's
``spilu`` reorders the columns (COLAMD) and pivots by threshold unless it is
told not to, and on a large slow-motion problem restarted GMRES then levels
off where the natural-order factors let it converge. The tests below pin the
recipe that reaches ``spilu`` from a sparse system just large enough for the
GMRES branch, check on a small chain that SciPy's defaults would reorder and
pivot that the preconditioner's factors, in the client and after a pickle
round trip to a worker, are unpermuted and multiply back to the matrix, and
check that the ordering moves no converged value.

**The three parfor loops.** Spinach has three ``parfor n=1:numel(freq_grid)``
loops, one per solver path, and each is one ``parfor()`` call over one
module-level body here. The requirement is that the two paths agree
numerically, so every body is run twice over the same items and the same
broadcast tuple -- ``serial=True`` and ``serial=False`` -- and the two result
lists are compared **exactly**, element by element and in item order. The
operands are a six-dimensional Liouvillian at five frequency points, which is
small enough to run in milliseconds and large enough to exercise every line of
every body.

There is no reduction anywhere in this file: ``spectrum(n)=spectrum(n)+...``
indexes the accumulator by the loop variable, so it is a sliced input/output
variable, not a reduction variable. The cross-subspace accumulation it feeds
lives in the ``for k`` loop above the ``parfor`` and is tested separately.

The parallel-path tests spawn at most two short-lived processes each. Every
one of them carries ``needs_a_pool`` from ``tests/conftest.py``, so they skip
rather than pass silently when the machine cannot fork: a green tick from a
serial fallback would be a lie about the thing under test.

Coverage: PARTIAL -- this pins the GMRES call contract, the ILU
preconditioner's ordering, pivoting and drop tolerance, the
serial-vs-parallel equivalence of all three loop bodies, the no-mutation
contract on their broadcast operands, and the cross-subspace accumulation at
the call site. It is not full coverage of src/spintropy/experiments/slowpass.py:
``_grumble`` and the real ``reduce()`` subspace decomposition are untested here.
"""

from __future__ import annotations

import inspect
import pickle

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg as spla

import spintropy.experiments.slowpass as slowpass_mod
from conftest import needs_a_pool, worker_cannot_see_a_patch
from spintropy import parfor

# The parallel path needs a real pool: under `taskset -c 0`, or with SPINTROPY_SERIAL exported, a serial fallback
# would pass the equivalence tests without exercising anything. `needs_a_pool` from tests/conftest.py is the one
# statement of that condition in the tree

# Problem size: small enough for milliseconds, big enough to exercise the
# bodies, and more items than the two workers a taskset -c 0-1 mask allows
SUBSPACE_DIM = 6
NPOINTS = 5


# --- Operands ---------------------------------------------------------------


def _subspace_operands():
    """One well-conditioned stand-in subspace, as the ``for k`` loop builds it.

    The Liouvillian is ``L = H - 1i*Id`` with H real symmetric, which is the
    shape slowpass sees once relaxation is present: the solved matrix is
    ``1i*L + 1i*f*Id = Id + 1i*(H + f*Id)``, whose eigenvalues all have unit
    real part, so it is non-singular at every frequency on the grid.
    """
    rng = np.random.default_rng(20260728)
    H = rng.standard_normal((SUBSPACE_DIM, SUBSPACE_DIM))
    H = (H + H.T) / 2
    L_subs = sps.csc_matrix(H - 1j * np.eye(SUBSPACE_DIM))
    Id_subs = sps.eye(SUBSPACE_DIM, format='csc')
    rho0_subs = rng.standard_normal(SUBSPACE_DIM) + 1j * rng.standard_normal(SUBSPACE_DIM)
    coil_subs = rng.standard_normal(SUBSPACE_DIM) + 1j * rng.standard_normal(SUBSPACE_DIM)
    freq_grid = 2 * np.pi * np.linspace(-100.0, 100.0, NPOINTS)
    return freq_grid, coil_subs, L_subs, Id_subs, rho0_subs


def _backslash_broadcast():
    """Broadcast tuple for ``_slowpass_backslash_algorithm``."""
    freq_grid, coil_subs, L_subs, Id_subs, rho0_subs = _subspace_operands()
    return (freq_grid, coil_subs, L_subs, Id_subs, rho0_subs)


def _gpu_broadcast():
    """Broadcast tuple for ``_slowpass_gpu_algorithm``.

    The body looks the backend up itself. On any machine without CuPy that is
    the NumPy backend and ``to_cpu`` is the identity, so the GPU body runs its
    own text on the host. That is the only way to exercise it at all here, and
    it is the arithmetic the body performs either way.
    """
    freq_grid, coil_subs, L_subs, Id_subs, rho0_subs = _subspace_operands()
    return (
        freq_grid,
        np.asarray(coil_subs, dtype=complex),
        L_subs.toarray(),
        np.eye(SUBSPACE_DIM, dtype=complex),
        np.asarray(rho0_subs, dtype=complex),
    )


def _gmres_broadcast(spin_system=None):
    """Broadcast tuple for ``_slowpass_gmres_algorithm``, with a real ILU."""
    freq_grid, coil_subs, L_subs, Id_subs, rho0_subs = _subspace_operands()
    if spin_system is None:
        spin_system = {'sys': {'output': 'hush'}}
    # _IluPreconditioner rather than a bare LinearOperator: the latter closes
    # over SuperLU.solve, and a SuperLU cannot be pickled to a worker
    shifted = sps.csc_matrix(1j * L_subs + 1j * np.mean(freq_grid) * Id_subs)
    M_prec = slowpass_mod._IluPreconditioner(shifted, drop_tol=1e-3)
    return (freq_grid, spin_system, coil_subs, L_subs, Id_subs, rho0_subs, M_prec, SUBSPACE_DIM)


def _snapshot(broadcast):
    """Dense, comparable copies of every broadcast entry that carries numbers."""
    snapshot = []
    for operand in broadcast:
        if sps.issparse(operand):
            snapshot.append(operand.toarray().copy())
        elif isinstance(operand, np.ndarray):
            snapshot.append(operand.copy())
        else:
            snapshot.append(None)
    return snapshot


def _assert_unchanged(broadcast, snapshot, path):
    """No broadcast operand may have been written through by the body."""
    for position, (operand, before) in enumerate(zip(broadcast, snapshot)):
        if before is None:
            continue
        after = operand.toarray() if sps.issparse(operand) else operand
        assert np.array_equal(after, before), f'broadcast entry {position} was mutated on the {path} path'


# --- Solver stand-ins, module-level so fork inherits the patch ---------------


def _gmres_converged(A, b, **kwargs):
    """Deterministic exact solve reported as converged."""
    dense = A.toarray() if sps.issparse(A) else np.asarray(A)
    return np.linalg.solve(dense, b), 0


def _gmres_stalled(A, b, **kwargs):
    """The same iterate, reported with a non-zero failure flag."""
    dense = A.toarray() if sps.issparse(A) else np.asarray(A)
    return np.linalg.solve(dense, b), 1


# --- The GMRES call contract ------------------------------------------------


def test_restart_is_ten():
    """MATLAB's third positional argument to gmres()."""
    source = inspect.getsource(slowpass_mod)
    assert 'restart=10' in source, 'slowpass must pass restart=10, mirroring slowpass.m:124'


def test_no_info_gate_remains_in_the_gmres_branch():
    """Guard against the ``if info == 0:`` gate being reintroduced."""
    source = inspect.getsource(slowpass_mod)
    assert 'if info == 0:' not in source, (
        'MATLAB accumulates unconditionally (slowpass.m:123); gating on convergence emits a silent zero'
    )


def test_frequency_grid_uses_matlab_linspace():
    """npoints == 1 is admitted by _grumble, so the axis must be MATLAB's.

    With np.linspace a symmetric sweep would sample the START of the interval,
    flipping the sign of the sampled frequency relative to MATLAB.
    """
    source = inspect.getsource(slowpass_mod)
    assert 'mlinspace(' in source


def test_the_body_passes_matlabs_gmres_arguments(monkeypatch):
    """restart=10 and rtol=1e-6 reach SciPy, from the body itself."""
    seen = {}

    def spy_gmres(A, b, **kwargs):
        seen.update(kwargs)
        return _gmres_converged(A, b)

    monkeypatch.setattr(slowpass_mod.spla, 'gmres', spy_gmres)
    slowpass_mod._slowpass_gmres_algorithm(0, *_gmres_broadcast())
    assert seen['restart'] == 10
    assert seen['rtol'] == 1e-6
    assert seen['maxiter'] == SUBSPACE_DIM


def test_non_converged_iterate_is_still_used(monkeypatch):
    """A non-zero info flag must not silently zero out a spectrum point."""
    monkeypatch.setattr(slowpass_mod.spla, 'gmres', _gmres_stalled)
    broadcast = _gmres_broadcast()
    values = [slowpass_mod._slowpass_gmres_algorithm(n, *broadcast) for n in range(NPOINTS)]
    assert all(value != 0 for value in values), 'non-converged points must carry the returned iterate, not zero'


def test_non_convergence_is_announced(monkeypatch):
    """The diagnostic MATLAB's gmres displays must not be swallowed."""

    class Sink:
        def __init__(self):
            self.lines = []

        def write(self, text):
            self.lines.append(text)

    sink = Sink()
    monkeypatch.setattr(slowpass_mod.spla, 'gmres', _gmres_stalled)
    slowpass_mod._slowpass_gmres_algorithm(3, *_gmres_broadcast({'sys': {'output': sink}}))
    assert any('did not converge' in line for line in sink.lines)
    assert any('point 4' in line for line in sink.lines), 'the reported index must be one-based, as in MATLAB'


# --- The ILU preconditioner's recipe ----------------------------------------

# The .m's Crout ilu(): natural order, no pivoting, a drop tolerance of 1e-3
CROUT_RECIPE = {'drop_tol': 1e-3, 'permc_spec': 'NATURAL', 'diag_pivot_thresh': 0.0}

# One state more than the size above which slowpass takes the GMRES branch
GMRES_BRANCH_DIM = 5001


def _relaxing_chain():
    """A twelve-state ``1i*L`` whose SciPy-default incomplete LU reorders and pivots.

    ``L = H + 1i*R`` with ``H`` real symmetric couplings between neighbours
    and three distant pairs, and ``R = -diag(rates)`` with the first state
    relaxing a hundred times slower than the others. COLAMD reorders the
    columns of ``1i*L``, and with the columns left in their natural order the
    slow state's small diagonal still makes threshold pivoting swap rows, so
    each half of the recipe has something to change here.
    """
    dimension = 12
    rates = 1.0 + 0.1 * np.arange(dimension)
    rates[0] = 0.01
    couplings = np.ones(dimension - 1)
    chain = sps.diags([rates.astype(complex), 1j * couplings, 1j * couplings], [0, -1, 1], format='lil')
    for row, col in [(0, 7), (2, 10), (5, 11)]:
        chain[row, col] = 1j
        chain[col, row] = 1j
    return sps.csc_matrix(chain)


def _sparse_relaxing_operands():
    """A 300-state sparse subspace on which incomplete factors drop entries.

    Random sparse couplings fill in under elimination, so at a drop tolerance
    of 1e-3 neither recipe's factors are exact and GMRES has work to do.
    """
    dimension = 300
    rng = np.random.default_rng(20261029)
    couplings = sps.random(dimension, dimension, density=0.02, random_state=rng, format='csc')
    H = (couplings + couplings.T) / 2
    L_subs = sps.csc_matrix(H - 1j * sps.diags(0.5 + rng.random(dimension)))
    Id_subs = sps.eye(dimension, format='csc')
    rho0_subs = rng.standard_normal(dimension) + 1j * rng.standard_normal(dimension)
    coil_subs = rng.standard_normal(dimension) + 1j * rng.standard_normal(dimension)
    freq_grid = 2 * np.pi * np.linspace(-0.5, 0.5, NPOINTS)
    return freq_grid, coil_subs, L_subs, Id_subs, rho0_subs


def _gmres_branch_system():
    """A tridiagonal system one state above the GMRES branch's threshold."""
    rng = np.random.default_rng(20261029)
    couplings = rng.standard_normal(GMRES_BRANCH_DIM - 1)
    H = sps.diags([rng.standard_normal(GMRES_BRANCH_DIM), couplings, couplings], [0, -1, 1], format='csc')
    R = -sps.eye(GMRES_BRANCH_DIM, format='csc')
    K = sps.csc_matrix((GMRES_BRANCH_DIM, GMRES_BRANCH_DIM))
    spin_system = {'bas': {'formalism': 'zeeman-liouv'}, 'sys': {'enable': [], 'output': 'hush'}}
    parameters = {
        'sweep': [-1.0, 1.0],
        'npoints': 2,
        'rho0': rng.standard_normal(GMRES_BRANCH_DIM) + 1j * rng.standard_normal(GMRES_BRANCH_DIM),
        'coil': rng.standard_normal(GMRES_BRANCH_DIM) + 1j * rng.standard_normal(GMRES_BRANCH_DIM),
    }
    return spin_system, parameters, H, R, K


def test_the_chain_is_reordered_and_pivoted_by_scipys_defaults():
    """The fixture has teeth: each half of the recipe changes something on it."""
    chain = _relaxing_chain()
    natural = np.arange(chain.shape[0])
    by_default = spla.spilu(chain, drop_tol=0.0)
    natural_order_only = spla.spilu(chain, drop_tol=0.0, permc_spec='NATURAL')
    no_pivoting_only = spla.spilu(chain, drop_tol=0.0, diag_pivot_thresh=0.0)
    assert not np.array_equal(by_default.perm_c, natural), 'COLAMD must reorder the columns of this fixture'
    assert not np.array_equal(natural_order_only.perm_r, natural), 'threshold pivoting must swap rows of this fixture'
    assert not np.array_equal(no_pivoting_only.perm_c, natural), 'without pivoting, COLAMD must still reorder'


@pytest.mark.parametrize('carried_to_a_worker', [False, True])
def test_the_ilu_keeps_the_natural_order_and_pivots_no_row(carried_to_a_worker):
    """The factors are unpermuted, so ``L @ U`` multiplies back to the matrix itself.

    A worker receives the preconditioner by pickle and factorises again, so the
    recipe is checked on that second factorisation too.
    """
    chain = _relaxing_chain()
    preconditioner = slowpass_mod._IluPreconditioner(chain, drop_tol=0.0)
    preconditioner.matvec(np.zeros(chain.shape[0], dtype=complex))
    if carried_to_a_worker:
        preconditioner = pickle.loads(pickle.dumps(preconditioner))
        preconditioner.matvec(np.zeros(chain.shape[0], dtype=complex))
    factors = preconditioner._lu
    natural = np.arange(chain.shape[0])
    assert np.array_equal(factors.perm_c, natural), 'the columns must keep their natural order'
    assert np.array_equal(factors.perm_r, natural), 'no row may be pivoted'
    assert np.allclose((factors.L @ factors.U).toarray(), chain.toarray(), rtol=0.0, atol=1e-12)


def test_slowpass_hands_spilu_the_crout_recipe(monkeypatch):
    """Every factorisation the GMRES branch performs is the .m's Crout ilu().

    slowpass swallows a failed factorisation and runs GMRES unpreconditioned,
    so the recorder also counts the factorisations that returned.
    """
    real_spilu = spla.spilu
    recipes = []
    factorised = []

    def recording_spilu(matrix, **kwargs):
        recipes.append(kwargs)
        factorised.append(real_spilu(matrix, **kwargs))
        return factorised[-1]

    # Run the whole function serially, on one subspace above the GMRES threshold
    monkeypatch.setattr(slowpass_mod.spla, 'spilu', recording_spilu)
    monkeypatch.setattr(slowpass_mod, 'reduce', _one_projector)
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    spin_system, parameters, H, R, K = _gmres_branch_system()
    spectrum = slowpass_mod.slowpass(spin_system, parameters, H, R, K)

    # Every factorisation received the recipe, and every one of them returned
    assert recipes, 'a system above 5000 states must take the GMRES branch and factorise'
    assert len(factorised) == len(recipes), 'a factorisation failed and GMRES ran unpreconditioned'
    for recipe in recipes:
        assert recipe == CROUT_RECIPE

    # The same spectrum by direct solves, scaled as slowpass scales it
    L = H + 1j * R + 1j * K
    Id = sps.eye(GMRES_BRANCH_DIM, format='csc')
    sample_rate = abs(1.0 - (-1.0)) * 2 / (2 - 1)
    direct = [
        np.vdot(parameters['coil'], spla.spsolve(sps.csc_matrix(1j * L + 1j * freq * Id), parameters['rho0']))
        for freq in 2 * np.pi * np.array([-1.0, 1.0])
    ]
    assert np.allclose(spectrum, sample_rate * np.asarray(direct), rtol=1e-4, atol=0.0)


def test_the_natural_order_moves_no_converged_value():
    """Where SciPy's default ILU also converges, the two recipes give one spectrum.

    The preconditioner changes the path GMRES takes, never its answer: at every
    point both agree with the direct solve the backslash body performs. GMRES
    stops at a relative residual of 1e-6, so agreement is asked to 1e-4, not to
    the last digit.
    """
    freq_grid, coil_subs, L_subs, Id_subs, rho0_subs = _sparse_relaxing_operands()
    spin_system = {'sys': {'output': 'hush'}}
    shifted = sps.csc_matrix(1j * L_subs + 1j * np.mean(freq_grid) * Id_subs)
    crout = slowpass_mod._IluPreconditioner(shifted, drop_tol=1e-3)
    scipy_default = spla.LinearOperator(shifted.shape, spla.spilu(shifted, drop_tol=1e-3).solve, dtype=shifted.dtype)
    dimension = L_subs.shape[0]

    direct, by_crout, by_default = [], [], []
    for n in range(NPOINTS):
        direct.append(slowpass_mod._slowpass_backslash_algorithm(n, freq_grid, coil_subs, L_subs, Id_subs, rho0_subs))
        by_crout.append(
            slowpass_mod._slowpass_gmres_algorithm(
                n, freq_grid, spin_system, coil_subs, L_subs, Id_subs, rho0_subs, crout, dimension
            )
        )
        by_default.append(
            slowpass_mod._slowpass_gmres_algorithm(
                n, freq_grid, spin_system, coil_subs, L_subs, Id_subs, rho0_subs, scipy_default, dimension
            )
        )

    assert np.allclose(by_crout, direct, rtol=1e-4, atol=0.0)
    assert np.allclose(by_default, direct, rtol=1e-4, atol=0.0)
    assert np.allclose(by_crout, by_default, rtol=1e-4, atol=0.0)


def test_the_complete_factors_are_the_unique_unpivoted_lu():
    """With nothing dropped, the factors are the ones the matrix was built from.

    An LU factorisation with a unit lower factor, taken in the natural order
    and with no row exchanged, is unique. Building the matrix as the product
    of known sparse triangular factors, with multipliers up to thirty (above
    the ten that SciPy's default pivoting threshold of 0.1 tolerates) and a
    column pattern that COLAMD reorders, the preconditioner must hand back
    those two factors. Either half of SciPy's default recipe moves an entry
    of the factors by more than ten.
    """
    dimension = 30
    rng = np.random.default_rng(31415)
    unit_lower = sps.csc_matrix(
        30 * sps.tril(sps.random(dimension, dimension, density=0.1, random_state=rng), -1) + sps.eye(dimension)
    )
    upper = sps.csc_matrix(
        3 * sps.triu(sps.random(dimension, dimension, density=0.1, random_state=rng), 1)
        + sps.diags(0.5 * (1 + rng.random(dimension)))
    )
    matrix = sps.csc_matrix(unit_lower @ upper).astype(complex)

    # Factorise through the preconditioner, with no entry dropped
    preconditioner = slowpass_mod._IluPreconditioner(matrix, drop_tol=0.0)
    preconditioner.matvec(np.zeros(dimension, dtype=complex))
    factors = preconditioner._lu

    # The factors are the ones the matrix was built from, to rounding
    assert np.allclose(factors.L.toarray(), unit_lower.toarray(), rtol=0.0, atol=1e-6)
    assert np.allclose(factors.U.toarray(), upper.toarray(), rtol=0.0, atol=1e-6)


# --- The GPU site's broadcast -----------------------------------------------


def test_the_gpu_body_takes_no_backend_argument():
    """A backend object carries a module attribute, and pickle refuses modules.

    The body therefore looks the backend up in its own process rather than
    receiving one down the broadcast channel, which is what Spinach's GPU loop
    does implicitly: MATLAB's ``\\`` and ``dot`` are polymorphic over gpuArray
    and need no dispatch object at all.
    """
    names = list(inspect.signature(slowpass_mod._slowpass_gpu_algorithm).parameters)
    assert names == ['n', 'freq_grid', 'coil_gpu', 'L_gpu', 'Id_gpu', 'rho_gpu']


# --- The two paths agree ----------------------------------------------------


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives exactly the same answer."""

    @needs_a_pool
    def test_backslash_body(self):
        """Spinach's backslash loop, the path every corpus example takes."""
        broadcast = _backslash_broadcast()
        serial = parfor(slowpass_mod._slowpass_backslash_algorithm, range(NPOINTS), broadcast, serial=True)
        concurrent = parfor(slowpass_mod._slowpass_backslash_algorithm, range(NPOINTS), broadcast, serial=False)
        assert len(serial) == len(concurrent) == NPOINTS
        for n, (one, other) in enumerate(zip(serial, concurrent)):
            assert one == other, f'point {n} differs between the serial and the parallel path'
        assert np.all(np.asarray(serial) != 0), 'the stand-in system must not produce an all-zero spectrum'

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_gmres_body_with_a_real_ilu(self):
        """Spinach's GMRES loop, driven by a real spilu preconditioner."""
        broadcast = _gmres_broadcast()
        serial = parfor(slowpass_mod._slowpass_gmres_algorithm, range(NPOINTS), broadcast, serial=True)
        concurrent = parfor(slowpass_mod._slowpass_gmres_algorithm, range(NPOINTS), broadcast, serial=False)
        for n, (one, other) in enumerate(zip(serial, concurrent)):
            assert one == other, f'point {n} differs between the serial and the parallel path'

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_gmres_body_with_a_stalled_solver(self, monkeypatch):
        """The non-converged branch runs the same in a worker as it does here.

        ``report()`` fires inside the body on both paths; the patch reaches
        the workers because fork inherits it.
        """
        monkeypatch.setattr(slowpass_mod.spla, 'gmres', _gmres_stalled)
        broadcast = _gmres_broadcast()
        serial = parfor(slowpass_mod._slowpass_gmres_algorithm, range(NPOINTS), broadcast, serial=True)
        concurrent = parfor(slowpass_mod._slowpass_gmres_algorithm, range(NPOINTS), broadcast, serial=False)
        for n, (one, other) in enumerate(zip(serial, concurrent)):
            assert one == other, f'point {n} differs between the serial and the parallel path'

    @needs_a_pool
    def test_gpu_body_on_the_numpy_backend(self):
        """Spinach's GPU loop, run through the backend abstraction on the host."""
        broadcast = _gpu_broadcast()
        serial = parfor(slowpass_mod._slowpass_gpu_algorithm, range(NPOINTS), broadcast, serial=True)
        concurrent = parfor(slowpass_mod._slowpass_gpu_algorithm, range(NPOINTS), broadcast, serial=False)
        for n, (one, other) in enumerate(zip(serial, concurrent)):
            assert one == other, f'point {n} differs between the serial and the parallel path'

    def test_the_three_bodies_agree_with_each_other(self):
        """The three solver paths are three ways to the same spectrum."""
        backslash = parfor(
            slowpass_mod._slowpass_backslash_algorithm, range(NPOINTS), _backslash_broadcast(), serial=True
        )
        on_gpu = parfor(slowpass_mod._slowpass_gpu_algorithm, range(NPOINTS), _gpu_broadcast(), serial=True)
        by_gmres = parfor(slowpass_mod._slowpass_gmres_algorithm, range(NPOINTS), _gmres_broadcast(), serial=True)
        assert np.allclose(np.asarray(backslash), np.asarray(on_gpu), rtol=1e-10, atol=1e-12)
        assert np.allclose(np.asarray(backslash), np.asarray(by_gmres), rtol=1e-6, atol=1e-10)


class TestNoBroadcastMutation:
    """A body that writes through its broadcast is path-dependent.

    The serial parametrisation is the one with teeth -- there the body holds
    the caller's live objects, so a write-through lands in the parent and this
    check sees it. The parallel parametrisation cannot fail by construction,
    since a worker's damage dies with the fork; it is here to make that
    asymmetry explicit rather than to prove anything about the workers.

    The guard therefore hangs on the ``serial=False`` parametrisation ALONE. Its
    claim -- that a forked body left the parent's operands alone -- is a claim
    about the parallel path, and where no pool is reachable ``parfor()`` runs
    the serial body instead, so the case would silently duplicate its own
    sibling. The ``serial=True`` case asserts nothing about a pool and must
    keep running on every machine; guarding the class would put the one
    parametrisation that CAN catch a write-through behind a skip.

    The inline check this replaces tested only ``poolsize()``, so it did
    not fire under ``SPINTROPY_SERIAL=1``.
    """

    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=needs_a_pool)])
    def test_backslash_body_leaves_its_operands_alone(self, serial):
        broadcast = _backslash_broadcast()
        before = _snapshot(broadcast)
        parfor(slowpass_mod._slowpass_backslash_algorithm, range(NPOINTS), broadcast, serial=serial)
        _assert_unchanged(broadcast, before, 'parallel' if serial else 'serial')

    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=[needs_a_pool, worker_cannot_see_a_patch])])
    def test_gmres_body_leaves_its_operands_alone(self, serial):
        broadcast = _gmres_broadcast()
        before = _snapshot(broadcast)
        parfor(slowpass_mod._slowpass_gmres_algorithm, range(NPOINTS), broadcast, serial=serial)
        _assert_unchanged(broadcast, before, 'parallel' if serial else 'serial')

    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=needs_a_pool)])
    def test_gpu_body_leaves_its_operands_alone(self, serial):
        broadcast = _gpu_broadcast()
        before = _snapshot(broadcast)
        parfor(slowpass_mod._slowpass_gpu_algorithm, range(NPOINTS), broadcast, serial=serial)
        _assert_unchanged(broadcast, before, 'parallel' if serial else 'serial')


# --- The call site ----------------------------------------------------------


def _one_projector(spin_system, L, coil):
    """Stand in for reduce(): a single trivial subspace."""
    return [sps.eye(L.shape[0], format='csc')]


def _two_projectors(spin_system, L, coil):
    """Stand in for reduce(): the same subspace returned twice."""
    return [sps.eye(L.shape[0], format='csc'), sps.eye(L.shape[0], format='csc')]


def _tiny_system():
    """A six-dimensional system that reaches the CPU backslash branch."""
    rng = np.random.default_rng(20260728)
    H = rng.standard_normal((SUBSPACE_DIM, SUBSPACE_DIM))
    H = sps.csc_matrix((H + H.T) / 2)
    R = sps.csc_matrix(-np.eye(SUBSPACE_DIM))
    K = sps.csc_matrix((SUBSPACE_DIM, SUBSPACE_DIM))
    spin_system = {'bas': {'formalism': 'zeeman-liouv'}, 'sys': {'enable': [], 'output': 'hush'}}
    parameters = {
        'sweep': [-100.0, 100.0],
        'npoints': NPOINTS,
        'rho0': rng.standard_normal(SUBSPACE_DIM) + 1j * rng.standard_normal(SUBSPACE_DIM),
        'coil': rng.standard_normal(SUBSPACE_DIM) + 1j * rng.standard_normal(SUBSPACE_DIM),
    }
    return spin_system, parameters, H, R, K


@needs_a_pool
def test_slowpass_end_to_end_serial_equals_parallel(monkeypatch):
    """The whole function, both ways, including the call-site accumulation."""
    monkeypatch.setattr(slowpass_mod, 'reduce', _one_projector)
    spin_system, parameters, H, R, K = _tiny_system()

    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    serial = slowpass_mod.slowpass(spin_system, parameters, H, R, K)

    monkeypatch.delenv('SPINTROPY_SERIAL')
    concurrent = slowpass_mod.slowpass(spin_system, parameters, H, R, K)

    assert np.array_equal(serial, concurrent), 'the spectrum must not depend on which path computed it'
    assert serial.shape == (NPOINTS,)
    assert np.all(serial != 0)


def test_each_subspace_is_added_once(monkeypatch):
    """Spinach accumulates ``spectrum(n)=spectrum(n)+...`` across k."""
    spin_system, parameters, H, R, K = _tiny_system()

    monkeypatch.setattr(slowpass_mod, 'reduce', _one_projector)
    one = slowpass_mod.slowpass(spin_system, parameters, H, R, K)

    monkeypatch.setattr(slowpass_mod, 'reduce', _two_projectors)
    two = slowpass_mod.slowpass(spin_system, parameters, H, R, K)

    assert np.array_equal(two, one + one), 'two identical subspaces must sum to twice one of them'


def test_the_callers_parameters_survive_the_call(monkeypatch):
    """No projection or accumulation may write back into the caller's operands."""
    monkeypatch.setattr(slowpass_mod, 'reduce', _one_projector)
    spin_system, parameters, H, R, K = _tiny_system()
    rho0_before = parameters['rho0'].copy()
    coil_before = parameters['coil'].copy()
    H_before = H.toarray().copy()

    slowpass_mod.slowpass(spin_system, parameters, H, R, K)

    assert np.array_equal(parameters['rho0'], rho0_before)
    assert np.array_equal(parameters['coil'], coil_before)
    assert np.array_equal(H.toarray(), H_before)
