"""Serial-vs-parallel equivalence for experiments/hyperpol/dnp_field_scan.py.

`dnp_field_scan.m` runs a bare `parfor` over the magnetic field offsets, and
`_dnp_field_scan_algorithm` is its body. The requirement is numeric parity
between the single-threaded and the parallelised form, so the load-bearing
claim here is narrow and exact:

- **The two paths return identical answers, element by element and in item
  order.** `parfor(serial=True)` and `parfor(serial=False)` are called over the
  same items and the same broadcast tuple, and the results are compared with
  `assert_array_equal` — bit-identical, not merely close. The same function
  object runs on both paths, so anything less would mean the fork itself had
  perturbed the arithmetic.
- **Both solver branches are covered**, `backslash` and `gmres`; the `.m`'s
  third branch (an unknown solver name) raises on both paths.
- **Neither path writes through a broadcast operand.** The parallel path hands
  the body a fork-time copy and the serial path hands it the live object, so a
  body that mutated one would be path-dependent. The caller's `L`, `b`, `coil`,
  `fields` and `parameters` are snapshotted and re-checked after both calls.
- **Stacked coils work.** `dnp_field_scan.m` documents `parameters.coil` as "a
  coil state vector or a horizontal stack thereof", and a stack of more than
  one is accepted on both paths.
- **The public function agrees with itself** under `SPINTROPY_SERIAL=1` and
  without it, which is the same claim at the whole-function level and also
  covers the row-assembly loop that collects the answers into `dnp`.

The operands are small dense matrices built from a local `default_rng` — no spin
system, no context — so the whole file runs in well under a second. The physics
is not under test here; the equality of the two paths is.

There is no reduction at this site, so there are no fold or `initial` assertions.

`TestTheBackslashSolveOrdering`, at the end, is about the `backslash` arm
alone: which column ordering its solve hands SuperLU for a sparse and for a
full Liouvillian, that the ordering moves the sparse answer by rounding only,
and that a full Liouvillian's answer keeps its bytes. It uses two fixtures of
its own, on which SuperLU's orderings permute the columns differently.

Coverage: PARTIAL — the parallelisation contract, the condition number guard
and the backslash arm's column ordering. The numerical agreement of this
experiment with MATLAB is the corpus's job, through
`dnp_sol/solid_effect_field_scan_1.py` and
`dnp_sol/cross_effect_field_scan_1.py`.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from conftest import needs_a_pool as _needs_a_pool
from scipy.sparse.linalg._dsolve import _superlu as superlu_module

from spintropy import parfor, spin
from spintropy.experiments.hyperpol.dnp_field_scan import _dnp_field_scan_algorithm, dnp_field_scan

# The parallel path needs a real pool: under `taskset -c 0`, or with SPINTROPY_SERIAL
# exported, `serial=False` falls back to the serial path. conftest.py owns the one definition
# of whether parfor() can reach its parallel path here, so it is imported, not restated
needs_a_pool = _needs_a_pool


def _pid_algorithm(n):
    """Report which process ran this item -- proves the pool is real."""
    return os.getpid()


def _operands(method='backslash', n_coils=1, n_fields=6, dim=12, seed=20260728):
    """Build one small, deterministic operand set for the loop body.

    Returns the broadcast tuple in the order the body takes it, so a test can
    hand the same object to both paths.
    """

    # Deterministic and local: the global np.random state is never touched
    rng = np.random.default_rng(seed)

    # A diagonally dominant Liouvillian, so both solvers converge
    L = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    L = L + dim * np.eye(dim)

    # The right hand side, the electron Lz operator and the detection states
    b = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    ez_oper = np.diag(rng.standard_normal(dim)).astype(complex)
    coil = rng.standard_normal((dim, n_coils)) + 1j * rng.standard_normal((dim, n_coils))

    # Field offsets, in Tesla, small enough to keep the Liouvillian dominant
    fields = np.linspace(-1e-11, 1e-11, n_fields)

    # Only the three keys the body reads
    parameters = {'ez_oper': ez_oper, 'method': method, 'rho0': np.zeros(dim, dtype=complex)}

    return fields, L, b, coil, parameters


def _spin_system_and_arguments(method='backslash', n_coils=1, n_fields=6, dim=12, seed=20260729):
    """Build a full argument set for the public function."""

    # Deterministic and local
    rng = np.random.default_rng(seed)

    # Hermitian Hamiltonian, negative-definite diagonal relaxation, no kinetics
    H = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    H = (H + H.conj().T) / 2 + dim * np.eye(dim)
    R = -np.diag(rng.uniform(1.0, 3.0, dim)).astype(complex)
    K = np.zeros((dim, dim), dtype=complex)

    # Microwave and electron Zeeman operators
    mw_oper = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    mw_oper = (mw_oper + mw_oper.conj().T) / 2
    ez_oper = np.diag(rng.standard_normal(dim)).astype(complex)

    # _grumble reads the formalism, and the condest guard the relaxation theory list and the
    # integration tolerance: every create() output carries both, so a stub without them would
    # be an impossible spin_system, not a smaller one
    spin_system = {
        'bas': {'formalism': 'sphten-liouv'},
        'rlx': {'theories': []},
        'tols': {'rlx_integration': 1e-4},
    }

    # Sequence parameters
    parameters = {
        'mw_pwr': 1e-3,
        'mw_frq': 1e-3,
        'fields': np.linspace(-1e-11, 1e-11, n_fields),
        'rho0': rng.standard_normal(dim) + 1j * rng.standard_normal(dim),
        'coil': rng.standard_normal((dim, n_coils)) + 1j * rng.standard_normal((dim, n_coils)),
        'mw_oper': mw_oper,
        'ez_oper': ez_oper,
        'method': method,
    }

    return spin_system, parameters, H, R, K


@needs_a_pool
def test_the_pool_is_real():
    """The parallel path really forks -- otherwise every test below is vacuous."""

    # Four items over at least two workers
    pids = parfor(_pid_algorithm, range(4))

    # None of them ran in this process
    assert os.getpid() not in pids


@needs_a_pool
@pytest.mark.parametrize('method', ['backslash', 'gmres'])
def test_serial_and_parallel_paths_are_identical(method):
    """The two paths return the same rows, element by element and in item order."""

    # One operand set, handed to both paths
    broadcast = _operands(method=method)
    items = range(len(broadcast[0]))

    # Serial path, then parallel path
    serial = parfor(_dnp_field_scan_algorithm, items, broadcast, serial=True)
    parallel_results = parfor(_dnp_field_scan_algorithm, items, broadcast, serial=False)

    # One result per field offset, on both paths
    assert len(serial) == len(parallel_results) == len(broadcast[0])

    # Bit-identical, row by row, in item order
    for n, (serial_row, parallel_row) in enumerate(zip(serial, parallel_results, strict=True)):
        np.testing.assert_array_equal(serial_row, parallel_row, err_msg='field offset ' + str(n) + ' differs')


@needs_a_pool
def test_stacked_coils_are_identical_on_both_paths():
    """A horizontal stack of detection states returns one row per field, on both paths."""

    # Three coils at once, which the .m documents
    broadcast = _operands(n_coils=3)
    items = range(len(broadcast[0]))

    # Both paths
    serial = parfor(_dnp_field_scan_algorithm, items, broadcast, serial=True)
    parallel_results = parfor(_dnp_field_scan_algorithm, items, broadcast, serial=False)

    # Each row carries the three expectation values
    for serial_row, parallel_row in zip(serial, parallel_results, strict=True):
        assert serial_row.shape == (3,)
        np.testing.assert_array_equal(serial_row, parallel_row)


@needs_a_pool
def test_neither_path_writes_through_a_broadcast_operand():
    """The caller's operands are unchanged after both calls -- rule 4 of the motif."""

    # One operand set and a deep-enough snapshot of it
    fields, L, b, coil, parameters = _operands()
    before = {
        'fields': fields.copy(),
        'L': L.copy(),
        'b': b.copy(),
        'coil': coil.copy(),
        'ez_oper': parameters['ez_oper'].copy(),
        'rho0': parameters['rho0'].copy(),
        'keys': sorted(parameters),
    }

    # Both paths, over the live objects
    parfor(_dnp_field_scan_algorithm, range(len(fields)), (fields, L, b, coil, parameters), serial=True)
    parfor(_dnp_field_scan_algorithm, range(len(fields)), (fields, L, b, coil, parameters), serial=False)

    # Nothing the caller owns has moved
    np.testing.assert_array_equal(fields, before['fields'])
    np.testing.assert_array_equal(L, before['L'])
    np.testing.assert_array_equal(b, before['b'])
    np.testing.assert_array_equal(coil, before['coil'])
    np.testing.assert_array_equal(parameters['ez_oper'], before['ez_oper'])
    np.testing.assert_array_equal(parameters['rho0'], before['rho0'])
    assert sorted(parameters) == before['keys']


def test_an_unknown_solver_raises():
    """The .m's third branch bombs out on the serial path."""

    # A solver name that is neither 'gmres' nor 'backslash'
    broadcast = _operands(method='cholesky')

    # The body complains, in this process
    with pytest.raises(ValueError, match='unknown solver'):
        parfor(_dnp_field_scan_algorithm, range(len(broadcast[0])), broadcast, serial=True)


@needs_a_pool
def test_an_unknown_solver_raises_on_the_parallel_path_too():
    """The same branch bombs out in a worker, and the ValueError reaches the client."""

    # The same solver name, with the pool in play this time
    broadcast = _operands(method='cholesky')

    # The worker's exception is re-raised here, not swallowed into a result
    with pytest.raises(ValueError, match='unknown solver'):
        parfor(_dnp_field_scan_algorithm, range(len(broadcast[0])), broadcast, serial=False)


@needs_a_pool
@pytest.mark.parametrize('method', ['backslash', 'gmres'])
def test_the_public_function_agrees_with_itself_serially(method, monkeypatch):
    """dnp_field_scan() returns the same array whether or not the loop parallelises."""

    # One argument set, used for both calls
    arguments = _spin_system_and_arguments(method=method)

    # Forced serial, through the environment switch parfor() owns
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    serial = dnp_field_scan(*arguments)

    # Free to parallelise
    monkeypatch.delenv('SPINTROPY_SERIAL')
    parallel_result = dnp_field_scan(*arguments)

    # Same shape, and identical to the last bit
    assert serial.shape == (len(arguments[1]['fields']), 1)
    np.testing.assert_array_equal(serial, parallel_result)


def test_the_public_function_handles_stacked_coils():
    """parameters['coil'] may be a horizontal stack, as the .m docstring says."""

    # Three detection states
    spin_system, parameters, H, R, K = _spin_system_and_arguments(n_coils=3)

    # One column per detection state, one row per field
    dnp = dnp_field_scan(spin_system, parameters, H, R, K)
    assert dnp.shape == (len(parameters['fields']), 3)

    # Each column agrees with the same calculation run for that coil alone
    for k in range(3):
        alone = dict(parameters)
        alone['coil'] = parameters['coil'][:, [k]]
        column = dnp_field_scan(spin_system, alone, H, R, K)
        np.testing.assert_allclose(dnp[:, [k]], column, rtol=1e-12, atol=0.0)


# --------------------------------------------------------------------------
# The condest guard
# --------------------------------------------------------------------------


class TestTheConditionNumberGuard:
    """The `.m`'s condest guard, both refusals.

    Without the two checks an ill-conditioned or singular `R` goes straight into
    the solver and comes back with a confident wrong answer. The second refusal
    applies under either theory of `any(ismember({'redfield','naka-zwan'},...))`.

    The theory-list arm is the one worth reading: the SAME ill-conditioned `R`
    must be refused under `naka-zwan` and allowed through under a theory that is
    in neither set. Without that pair the theory list is untested and the clause
    could be `True` unconditionally.
    """

    def _arguments(self, cond_target='well', theories=()):
        """A valid argument set whose `R` has a chosen conditioning."""

        spin_system, parameters, H, R, K = _spin_system_and_arguments()
        spin_system['rlx']['theories'] = list(theories)
        dim = R.shape[0]
        if cond_target == 'well':
            R = -np.diag(np.linspace(1.0, 2.0, dim)).astype(complex)
        elif cond_target == 'singular':
            R = np.zeros((dim, dim), dtype=complex)
            R[0, 0] = -1.0
        elif cond_target == 'ill':
            # condest ~ 1e6 against a 1/rlx_integration threshold of 1e4
            R = -np.diag(np.concatenate([[1.0], np.full(dim - 1, 1e-7)])).astype(complex)
        return spin_system, parameters, H, R, K

    def test_a_well_conditioned_R_is_allowed_through(self):
        """The guard is on the live path, so this has to keep working."""

        args = self._arguments('well', theories=['redfield'])
        assert dnp_field_scan(*args).shape[0] == len(args[1]['fields'])

    def test_a_singular_R_is_refused(self):
        """`condest` returns inf, above the 1e9 threshold of the `.m`'s guard."""

        with pytest.raises(ValueError, match='R must be non-singular.'):
            dnp_field_scan(*self._arguments('singular', theories=['redfield']))

    @pytest.mark.parametrize('theory', ['redfield', 'naka-zwan'])
    def test_an_ill_conditioned_R_is_refused_for_both_theories(self, theory):
        """The ill-conditioning refusal applies under `naka-zwan` and under `redfield` alike."""

        with pytest.raises(ValueError, match='R acuracy too low'):
            dnp_field_scan(*self._arguments('ill', theories=[theory]))

    @pytest.mark.parametrize('theory', ['t1_t2', 'lindblad', 'weizmann'])
    def test_the_same_R_is_allowed_through_for_any_other_theory(self, theory):
        """The theory list is load-bearing, not decoration.

        If this passed for every theory the clause would be vacuous and its
        theory list untestable.
        """

        args = self._arguments('ill', theories=[theory])
        assert dnp_field_scan(*args).shape[0] == len(args[1]['fields'])

    def test_an_empty_theory_list_is_allowed_through(self):
        """No relaxation theory, no accuracy claim to fail."""

        args = self._arguments('ill', theories=[])
        assert dnp_field_scan(*args).shape[0] == len(args[1]['fields'])

    def test_the_message_keeps_upstream_spelling(self):
        """The `.m`'s message says "acuracy". Message strings are byte-identical here."""

        with pytest.raises(ValueError) as excinfo:
            dnp_field_scan(*self._arguments('ill', theories=['naka-zwan']))
        assert str(excinfo.value) == 'R acuracy too low, reduce spin_system.tols.rlx_integration'


# --------------------------------------------------------------------------
# The column ordering of the backslash solve
# --------------------------------------------------------------------------


def _umfpack_is_importable():
    """Whether scipy can send a vector right-hand side to UMFPACK instead of SuperLU."""
    try:
        import scikits.umfpack  # noqa: F401
    except ImportError:
        return False
    return True


# SuperLU's ordering option is used only where scipy solves with SuperLU
NEEDS_SUPERLU = pytest.mark.skipif(
    _umfpack_is_importable(),
    reason='scikit-umfpack is installed, so spsolve sends a vector right-hand side to UMFPACK',
)

# The largest gap allowed between the two orderings' observables, relative to the largest element
ORDERING_TOLERANCE = 1e-12

# The most the requested ordering may fill the factors, as a fraction of the default ordering's fill
FILL_RATIO_BOUND = 0.7


def _sparse_backslash_case(dim=240, n_fields=5, seed=5):
    """A sparse problem shaped like the field loop's, on which SuperLU's orderings differ.

    Returns the broadcast tuple in the order the body takes it.
    """

    # Deterministic pseudo-random content, never np.random's global state
    rng = np.random.default_rng(seed)

    # Hermitian Hamiltonian with a sparse, structurally symmetric pattern and a strong diagonal
    rows = rng.integers(0, dim, size=4 * dim)
    cols = rng.integers(0, dim, size=4 * dim)
    h_random = sps.csc_matrix((rng.standard_normal(4 * dim), (rows, cols)), shape=(dim, dim))
    H = sps.csc_matrix(h_random + h_random.T + 20.0 * sps.eye(dim, format='csc'))

    # Relaxation superoperator: negative definite diagonal
    R = sps.csc_matrix(sps.diags(-1.0 - rng.random(dim)))

    # Microwave operator with a sparse symmetric pattern of its own, and a diagonal electron Lz
    rows = rng.integers(0, dim, size=2 * dim)
    cols = rng.integers(0, dim, size=2 * dim)
    mw_random = sps.csc_matrix((rng.standard_normal(2 * dim), (rows, cols)), shape=(dim, dim))
    mw_oper = sps.csc_matrix(mw_random + mw_random.T)
    ez_oper = sps.csc_matrix(sps.diags(rng.standard_normal(dim)))

    # Detection states and the thermal equilibrium state
    coil = rng.standard_normal((dim, 2))
    rho0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)

    # Compose the Liouvillian and the right hand side as the .m does above its loop
    mw_pwr, mw_frq = 0.05, 0.1
    L = sps.csc_matrix(H + 1j * R + 2 * np.pi * mw_pwr * mw_oper - 2 * np.pi * mw_frq * ez_oper)
    b = np.asarray(R @ rho0).ravel()

    # Field offsets, in Tesla, whose electron offset frequencies run from -3 to 3 rad/s
    fields = np.linspace(-3.0, 3.0, n_fields) / abs(spin('E')[1])

    # Only the three keys the body reads
    parameters = {'ez_oper': ez_oper, 'method': 'backslash', 'rho0': rho0}

    return fields, L, b, coil, parameters


def _full_backslash_case(sparse_ez, dim=40, n_fields=4, seed=11):
    """A full Liouvillian with zeros in an unsymmetric pattern, as a small spin system hands one over.

    Returns the broadcast tuple in the order the body takes it.
    """

    # Deterministic pseudo-random content, never np.random's global state
    rng = np.random.default_rng(seed)

    # A full, diagonally dominant Liouvillian, six in ten of its elements exactly zero
    L = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    L[rng.random((dim, dim)) < 0.6] = 0
    L = L + dim * np.eye(dim)

    # The right hand side, a diagonal electron Lz and one sparse detection state
    b = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    ez_oper = np.diag(rng.standard_normal(dim)).astype(complex)
    if sparse_ez:
        ez_oper = sps.csc_matrix(ez_oper)
    coil = sps.csc_matrix(rng.standard_normal((dim, 1)))

    # Field offsets, in Tesla, whose electron offset frequencies run from -3 to 3 rad/s
    fields = np.linspace(-3.0, 3.0, n_fields) / abs(spin('E')[1])

    # Only the three keys the body reads
    parameters = {'ez_oper': ez_oper, 'method': 'backslash', 'rho0': np.zeros(dim, dtype=complex)}

    return fields, L, b, coil, parameters


def _solve_matrix(n, fields, L, parameters):
    """The matrix of the body's backslash solve at field offset n, as the .m composes it."""
    omega = -fields[n] * spin('E')[1]
    return sps.csc_matrix(-1j * sps.csc_matrix(L + omega * parameters['ez_oper']))


@pytest.fixture
def superlu_options(monkeypatch):
    """The options of every call of SuperLU's simple driver, which spsolve uses for a vector."""
    recorded = []
    real_gssv = superlu_module.gssv

    def recording_gssv(*arguments, **keywords):
        recorded.append(dict(keywords.get('options') or {}))
        return real_gssv(*arguments, **keywords)

    monkeypatch.setattr(superlu_module, 'gssv', recording_gssv)
    return recorded


class TestTheBackslashSolveOrdering:
    """The column ordering SuperLU uses for the `.m`'s backslash solve.

    MATLAB's backslash on a square sparse matrix of this kind runs its own
    sparse LU, with the fill-reducing ordering that solver picks. Here
    `spla.spsolve` runs SuperLU, whose default ordering is COLAMD. On the
    sparse, structurally symmetric 576-state Liouvillian of a cross-effect
    DNP field scan, a minimum degree ordering on the pattern of A+A' filled
    the factors 0.61 times as much as COLAMD and the loop body took 0.76
    times as long, so the body asks for that ordering when the Liouvillian
    arrives sparse. On the 134-state Liouvillian of a solid-effect field
    scan, which arrives full and whose nonzero pattern is not symmetric, the
    same ordering filled the factors 1.10 times as much and the body took
    1.10 times as long, so a full Liouvillian keeps the default and the
    bytes it had (`DIV: c2608cd69b90c675d913de`). These tests pin both
    choices at SuperLU's own driver, and that on the sparse path the
    ordering changes the answer by rounding only.

    The comparison with COLAMD's answer is bounded by `ORDERING_TOLERANCE`,
    1e-12 of the largest element. Both orderings solve the same system with
    partial pivoting, so their answers differ by rounding, which the
    conditioning of the matrix amplifies. On the cross-effect example's own
    matrices, with condition estimates of 1.0e7 to 3.1e7, the two orderings'
    observables differed by at most 4.6e-12 of the largest element over the
    256 field offsets of one orientation. On this fixture, whose 1-norm
    condition number is 3.5 to 6.7, they differed by at most 7.0e-16. The
    bound is 1,400 times the fixture's own gap and about a fifth of the
    example's, so a change that moved this well-conditioned answer by as
    much as rounding moves the example's would fail.
    """

    @NEEDS_SUPERLU
    def test_the_backslash_solve_orders_columns_on_the_pattern_of_a_plus_a_transpose(self, superlu_options):
        fields, L, b, coil, parameters = _sparse_backslash_case()
        for n in range(len(fields)):
            _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
        assert [options.get('ColPerm') for options in superlu_options] == ['MMD_AT_PLUS_A'] * len(fields)

    @NEEDS_SUPERLU
    def test_a_full_liouvillian_keeps_the_default_ordering(self, superlu_options):
        """A Liouvillian that arrives full is not reordered: there the default was the faster."""
        fields, L, b, coil, parameters = _operands(method='backslash')
        for n in range(len(fields)):
            _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
        assert [options.get('ColPerm') for options in superlu_options] == [None] * len(fields)

    @pytest.mark.parametrize('sparse_ez', [False, True])
    def test_a_full_liouvillian_gets_the_bytes_of_the_default_ordering_solve(self, sparse_ez):
        """A full Liouvillian, with a full or a sparse electron Lz beside it, is solved as it was before."""
        fields, L, b, coil, parameters = _full_backslash_case(sparse_ez)
        for n in range(len(fields)):
            # The matrix the .m composes, which a full Liouvillian leaves full
            omega = -fields[n] * spin('E')[1]
            L_current = L + omega * parameters['ez_oper']
            assert not sps.issparse(L_current)

            # Guard: the two orderings permute this matrix differently, so the equality below can fail
            matrix = sps.csc_matrix(-1j * sps.csc_matrix(L_current))
            default_order = spla.splu(matrix, permc_spec='COLAMD').perm_c
            other_order = spla.splu(matrix, permc_spec='MMD_AT_PLUS_A').perm_c
            assert not np.array_equal(default_order, other_order)

            # The solve with no ordering named
            expected = coil.conj().T @ spla.spsolve(-1j * sps.csc_matrix(L_current), b)

            got = _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
            assert type(got) is type(expected) and got.shape == expected.shape and got.dtype == expected.dtype
            assert np.array_equal(got, expected)

    def test_the_two_orderings_differ_on_the_fixture(self):
        """Guard: the comparison below is vacuous if both orderings permute alike."""
        fields, L, _, _, parameters = _sparse_backslash_case()
        for n in range(len(fields)):
            matrix = _solve_matrix(n, fields, L, parameters)
            default_order = spla.splu(matrix, permc_spec='COLAMD').perm_c
            chosen_order = spla.splu(matrix, permc_spec='MMD_AT_PLUS_A').perm_c
            assert not np.array_equal(default_order, chosen_order)

    def test_the_backslash_answer_is_the_default_ordering_answer_to_rounding(self):
        fields, L, b, coil, parameters = _sparse_backslash_case()
        for n in range(len(fields)):
            # The answer of the solve with scipy's default ordering, COLAMD
            matrix = _solve_matrix(n, fields, L, parameters)
            expected = coil.conj().T @ spla.spsolve(matrix, b, permc_spec='COLAMD')

            got = _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
            assert got.shape == expected.shape and got.dtype == expected.dtype
            assert np.max(np.abs(got - expected)) <= ORDERING_TOLERANCE * np.max(np.abs(expected))

    def test_the_backslash_answer_is_the_dense_solve_projected_on_the_coils(self):
        """A dense LAPACK solve of the same system owes nothing to SuperLU's ordering option."""
        fields, L, b, coil, parameters = _sparse_backslash_case()
        for n in range(len(fields)):
            # Dense reference: the same linear system, solved by LAPACK
            expected = coil.conj().T @ np.linalg.solve(_solve_matrix(n, fields, L, parameters).toarray(), b)

            got = _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
            assert np.max(np.abs(got - expected)) <= ORDERING_TOLERANCE * np.max(np.abs(expected))

    @NEEDS_SUPERLU
    def test_the_ordering_the_solve_requests_fills_the_factors_less_than_the_default(self, superlu_options):
        fields, L, b, coil, parameters = _sparse_backslash_case()
        for n in range(len(fields)):
            superlu_options.clear()
            _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
            assert len(superlu_options) == 1

            # Factor the solve's matrix again with the ordering it asked for, and with the default
            matrix = _solve_matrix(n, fields, L, parameters)
            requested = spla.splu(matrix, permc_spec=superlu_options[0].get('ColPerm'))
            default = spla.splu(matrix, permc_spec='COLAMD')
            requested_fill = requested.L.nnz + requested.U.nnz
            default_fill = default.L.nnz + default.U.nnz
            assert requested_fill <= FILL_RATIO_BOUND * default_fill


# --------------------------------------------------------------------------
# The backslash arm on a lattice problem with no random content
# --------------------------------------------------------------------------


def _lattice_backslash_case(full_ez=False, side=12, n_fields=3):
    """A sparse problem on a square lattice, built without random numbers, with every state as a coil.

    Returns the broadcast tuple in the order the body takes it. With the
    identity as the coil matrix the body returns the steady state itself.
    """

    # Nearest-neighbour hopping Hamiltonian on a side x side lattice: real, symmetric, five-point pattern
    chain = sps.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(side, side), format='csc')
    H = sps.csc_matrix(sps.kron(sps.eye(side), chain) + sps.kron(chain, sps.eye(side)))
    dim = side * side
    index = np.arange(dim)

    # Relaxation superoperator: a negative diagonal between -2 and -1
    R = sps.csc_matrix(sps.diags(-1.0 - (index % 7) / 7.0))

    # Diagonal electron Lz with five distinct projections, sparse or full
    ez_oper = sps.csc_matrix(sps.diags((index % 5 - 2.0) / 2.0))
    if full_ez:
        ez_oper = ez_oper.toarray()

    # Compose the Liouvillian and the right hand side as the .m does above its loop
    rho0 = np.cos(index) + 1j * np.sin(3.0 * index)
    L = sps.csc_matrix(H + 1j * R)
    b = np.asarray(R @ rho0).ravel()

    # Every state is detected
    coil = sps.identity(dim, format='csc')

    # Field offsets, in Tesla, whose electron offset frequencies are -2, 0 and 2 rad/s
    fields = np.linspace(-2.0, 2.0, n_fields) / abs(spin('E')[1])

    # Only the three keys the body reads
    parameters = {'ez_oper': ez_oper, 'method': 'backslash', 'rho0': rho0}

    return fields, L, b, coil, parameters


def _lattice_system_matrix(n, fields, L, parameters):
    """The dense matrix of `(-1i*L_current)` at field offset n, written out from the `.m`'s two lines."""
    omega = -fields[n] * spin('E')[1]
    return -1j * (L.toarray() + omega * sps.csc_matrix(parameters['ez_oper']).toarray())


class TestTheBackslashArmOnALattice:
    """The backslash arm on a problem that owes nothing to the fixtures above.

    The steady state the `.m` computes is `x = (-1i*L_current)\\b`, so
    `(-1i*L_current)*x = b` whatever the order of the elimination. With the
    identity as the coil matrix the body returns x itself, and the residual
    of that system is checked directly: an identity of the linear system,
    not a comparison with another solve. The lattice matrix has a 1-norm
    condition number under 100, so its residual and the gap between two
    orderings' answers are of the order of the machine epsilon, and both are
    bounded at 1e-12, the bound the class above justifies.

    The ordering tests record what the body hands SuperLU: a minimum degree
    ordering on the pattern of A+A' when the sum `L + omega*ez_oper` is
    sparse, and no ordering, with the bytes of the plain solve, when a full
    electron operator beside a sparse Liouvillian makes the sum full.
    """

    @NEEDS_SUPERLU
    def test_each_field_point_is_one_superlu_solve_ordered_on_a_plus_a_transpose(self, superlu_options):
        fields, L, b, coil, parameters = _lattice_backslash_case()
        for n in range(len(fields)):
            superlu_options.clear()
            _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
            assert [options.get('ColPerm') for options in superlu_options] == ['MMD_AT_PLUS_A']

    def test_the_steady_state_satisfies_the_linear_system_of_the_m(self):
        fields, L, b, coil, parameters = _lattice_backslash_case()
        for n in range(len(fields)):
            system_matrix = _lattice_system_matrix(n, fields, L, parameters)
            assert np.linalg.cond(system_matrix, 1) < 100

            rho_ss = _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
            assert isinstance(rho_ss, np.ndarray) and rho_ss.shape == b.shape and rho_ss.dtype == np.complex128
            assert np.linalg.norm(system_matrix @ rho_ss - b) <= ORDERING_TOLERANCE * np.linalg.norm(b)

    def test_the_steady_state_is_the_default_ordering_steady_state_to_rounding(self):
        """Old against new: the solve as it was written before the ordering was named."""
        fields, L, b, coil, parameters = _lattice_backslash_case()
        for n in range(len(fields)):
            # The body's two lines and its solve, with no ordering named
            omega = -fields[n] * spin('E')[1]
            L_current = L + omega * parameters['ez_oper']
            expected = coil.conj().T @ spla.spsolve(-1j * sps.csc_matrix(L_current), b)

            got = _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
            assert type(got) is type(expected) and got.shape == expected.shape and got.dtype == expected.dtype
            assert np.max(np.abs(got - expected)) <= ORDERING_TOLERANCE * np.max(np.abs(expected))

    @NEEDS_SUPERLU
    def test_a_full_electron_operator_beside_a_sparse_liouvillian_keeps_the_default_ordering(self, superlu_options):
        """The condition reads the sum the solve is given, not the Liouvillian that was handed over."""
        fields, L, b, coil, parameters = _lattice_backslash_case(full_ez=True)
        assert sps.issparse(L) and not sps.issparse(parameters['ez_oper'])
        for n in range(len(fields)):
            superlu_options.clear()
            _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
            assert [options.get('ColPerm') for options in superlu_options] == [None]

    def test_a_full_electron_operator_beside_a_sparse_liouvillian_gets_the_bytes_of_the_plain_solve(self):
        fields, L, b, coil, parameters = _lattice_backslash_case(full_ez=True)
        for n in range(len(fields)):
            # The sum is full, although the Liouvillian is sparse
            omega = -fields[n] * spin('E')[1]
            L_current = L + omega * parameters['ez_oper']
            assert not sps.issparse(L_current)

            # Guard: the two orderings do not return the same bytes on this matrix
            matrix = sps.csc_matrix(-1j * sps.csc_matrix(L_current))
            plain = spla.spsolve(matrix, b)
            assert not np.array_equal(plain, spla.spsolve(matrix, b, permc_spec='MMD_AT_PLUS_A'))

            got = _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters)
            expected = coil.conj().T @ plain
            assert type(got) is type(expected) and got.shape == expected.shape and got.dtype == expected.dtype
            assert np.array_equal(got, expected)
