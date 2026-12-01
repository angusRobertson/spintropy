"""Serial-versus-parallel equivalence for the two dnp_freq_scan parfor loops.

Target: src/spintropy/experiments/hyperpol/dnp_freq_scan.py

`dnp_freq_scan.m` carries two `parfor` loops over the microwave frequency
list, one per calculation path (Fokker-Planck and Liouville space). Both are
the house `parfor()` motif over a module-level body, so the same function
object runs serially and on the pool. These tests call each body through
`parfor()` twice -- once `serial=True`, once `serial=False` -- over
identical items and broadcast tuples, and require the two answers to be
bit-identical.

The operands are real: genuine small sparse matrices and the genuine
SuperLU / GMRES calls the bodies make, at a Liouville dimension of twelve
where a solve costs microseconds. That is a stronger check than a
physics-free stand-in, because it also catches a solver that behaves
differently inside a forked child.

Every case whose claim depends on the parallel path having been taken
carries ``needs_a_pool`` from ``tests/conftest.py``. Where no pool can be
reached -- ``SPINTROPY_SERIAL=1``, a one-core ``taskset`` mask, no fork, a
live GPU runtime -- ``parfor()`` silently runs the body in this process, so
an unguarded case would compare the serial path against itself and report a
pass. Those cases skip instead. The write-through cases are guarded on the
``serial=False`` parameter alone, because ``serial=True`` is meaningful on any
machine and is in fact the only path that could corrupt a caller's object.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.sparse.linalg._dsolve import _superlu as superlu_module

from conftest import needs_a_pool
from spintropy import parfor, spin
from spintropy.experiments.hyperpol.dnp_freq_scan import (
    _dnp_freq_scan_fp_algorithm,
    _dnp_freq_scan_lvn_algorithm,
    dnp_freq_scan,
)

# Liouville space dimension of the synthetic problems below
DIM = 12

# Number of microwave frequencies, i.e. the number of parfor items
NFRQ = 7

# The two site conditions the write-through cases are run under. serial=True is
# meaningful everywhere -- it is the path that can actually hand a body the
# caller's own object -- so only the serial=False case is guarded on a pool.
SERIALS = [True, pytest.param(False, marks=needs_a_pool)]


def _worker_pid_algorithm(n):
    """Body that reports which process ran it; proves the pool really forks."""
    return os.getpid()


def _synthetic_operators(seed=0):
    """Build a small, well-conditioned H, R, K triple plus the MW operators."""

    # Deterministic pseudo-random content, never np.random's global state
    rng = np.random.default_rng(seed)

    # Hermitian Hamiltonian with a strong diagonal so the Liouvillian inverts
    h_dense = rng.standard_normal((DIM, DIM))
    h_dense = h_dense + h_dense.T + 20.0 * np.eye(DIM)
    H = sps.csc_matrix(h_dense)

    # Relaxation superoperator: negative definite diagonal, entry (0,0) stored
    R = sps.csc_matrix(np.diag(-1.0 - rng.random(DIM)))

    # Kinetics superoperator: structurally empty, as in a non-exchanging system
    K = sps.csc_matrix((DIM, DIM))

    # Microwave irradiation operator and the electron Lz operator
    mw_dense = rng.standard_normal((DIM, DIM))
    mw_oper = sps.csc_matrix(mw_dense + mw_dense.T)
    ez_oper = sps.csc_matrix(np.diag(rng.standard_normal(DIM)))

    return H, R, K, mw_oper, ez_oper


def _lvn_case(seed=0, n_coils=2):
    """Assemble the item list and broadcast tuple of the .m's Liouville space loop."""

    rng = np.random.default_rng(seed + 100)
    H, R, K, mw_oper, ez_oper = _synthetic_operators(seed)

    # Detection states and the thermal equilibrium state
    coil = rng.standard_normal((DIM, n_coils))
    rho0 = rng.standard_normal(DIM) + 1j * rng.standard_normal(DIM)

    # Microwave frequencies, already translated as the .m leaves them
    mw_frq = np.linspace(-3.0, 3.0, NFRQ)

    parameters = {'method': 'lvn-backs', 'coil': coil, 'ez_oper': ez_oper, 'mw_pwr': 0.7}

    # Compose the Liouvillian exactly as the .m does
    L = sps.csc_matrix(H + 1j * R + 1j * K + (parameters['mw_pwr'] / 2) * mw_oper)

    # Precompute the right hand side
    b = np.asarray(R @ rho0).ravel()

    return list(range(NFRQ)), (mw_frq, parameters, L, b)


def _fp_case(seed=0, n_coils=2, spc_dim=3):
    """Assemble the item list and broadcast tuple of the .m's Fokker-Planck loop."""

    rng = np.random.default_rng(seed + 200)
    H, R, K, mw_oper, _ = _synthetic_operators(seed)

    # Detection states and the thermal equilibrium state
    coil = rng.standard_normal((DIM, n_coils))
    rho0 = rng.standard_normal(DIM) + 1j * rng.standard_normal(DIM)

    # Replicate the operators over the phase dimension
    spn_dim = DIM
    eye_spc = sps.eye(spc_dim, format='csc')
    H_rep = sps.kron(eye_spc, H)
    R_rep = sps.kron(eye_spc, R)
    K_rep = sps.kron(eye_spc, K)

    # Phase turning operator and the cosine-modulated microwave operator
    phases = 2 * np.pi * np.arange(spc_dim) / spc_dim
    d_dphi = sps.csc_matrix(rng.standard_normal((spc_dim, spc_dim)))
    PT = sps.kron(d_dphi, sps.eye(spn_dim, format='csc'))
    cosines = sps.diags(np.cos(phases), 0, shape=(spc_dim, spc_dim))
    MW = 0.7 * sps.kron(cosines, mw_oper)

    # Precompute the right hand side
    b = R_rep @ np.kron(np.ones(spc_dim), rho0)

    parameters = {'method': 'fp-backs', 'coil': coil, 'mw_pwr': 0.7}
    mw_frq = np.linspace(-3.0, 3.0, NFRQ)

    broadcast = (mw_frq, parameters, H_rep, R_rep, K_rep, MW, PT, b, spn_dim, spc_dim)
    return list(range(NFRQ)), broadcast


def _snapshot(broadcast):
    """Freeze every broadcast entry so a write-through can be detected."""
    frozen = []
    for entry in broadcast:
        if sps.issparse(entry):
            frozen.append(('sparse', entry.toarray().copy()))
        elif isinstance(entry, np.ndarray):
            frozen.append(('array', entry.copy()))
        elif isinstance(entry, dict):
            frozen.append(('dict', {k: (v.toarray().copy() if sps.issparse(v) else v) for k, v in entry.items()}))
        else:
            frozen.append(('scalar', entry))
    return frozen


def _assert_unchanged(broadcast, frozen):
    """Assert that no body wrote through into a caller-owned operand."""
    assert len(broadcast) == len(frozen)
    for entry, (kind, before) in zip(broadcast, frozen):
        if kind == 'sparse':
            assert np.array_equal(entry.toarray(), before)
        elif kind == 'array':
            assert np.array_equal(entry, before)
        elif kind == 'dict':
            assert set(entry) == set(before)
            for key, value in entry.items():
                if sps.issparse(value):
                    assert np.array_equal(value.toarray(), before[key])
                elif isinstance(value, np.ndarray):
                    assert np.array_equal(value, before[key])
                else:
                    assert value == before[key]
        else:
            assert entry == before


@needs_a_pool
def test_pool_really_forks():
    """Guard: the equivalence tests below are vacuous on a one-core mask."""
    pids = parfor(_worker_pid_algorithm, range(16), (), serial=False)
    assert len(set(pids)) > 1
    assert os.getpid() not in set(pids)


@needs_a_pool
@pytest.mark.parametrize('method', ['lvn-backs', 'lvn-gmres'])
def test_lvn_body_serial_equals_parallel(method):
    """The Liouville space loop: the two paths must agree element by element."""

    items, broadcast = _lvn_case()
    broadcast[1]['method'] = method

    serial = parfor(_dnp_freq_scan_lvn_algorithm, items, broadcast, serial=True)
    parallel = parfor(_dnp_freq_scan_lvn_algorithm, items, broadcast, serial=False)

    assert len(serial) == len(parallel) == NFRQ
    for row_serial, row_parallel in zip(serial, parallel):
        assert np.array_equal(row_serial, row_parallel)
        assert np.all(np.isfinite(row_serial))


@needs_a_pool
@pytest.mark.parametrize('method', ['fp-backs', 'fp-gmres'])
def test_fp_body_serial_equals_parallel(method):
    """The Fokker-Planck loop: the two paths must agree element by element."""

    items, broadcast = _fp_case()
    broadcast[1]['method'] = method

    serial = parfor(_dnp_freq_scan_fp_algorithm, items, broadcast, serial=True)
    parallel = parfor(_dnp_freq_scan_fp_algorithm, items, broadcast, serial=False)

    assert len(serial) == len(parallel) == NFRQ
    for row_serial, row_parallel in zip(serial, parallel):
        assert np.array_equal(row_serial, row_parallel)
        assert np.all(np.isfinite(row_serial))


@needs_a_pool
def test_lvn_body_matches_hand_rolled_loop():
    """The parfor result must equal a plain comprehension over the same body."""

    items, broadcast = _lvn_case()
    expected = [_dnp_freq_scan_lvn_algorithm(n, *broadcast) for n in items]
    got = parfor(_dnp_freq_scan_lvn_algorithm, items, broadcast, serial=False)
    for row_expected, row_got in zip(expected, got):
        assert np.array_equal(row_expected, row_got)


@needs_a_pool
def test_fp_body_matches_hand_rolled_loop():
    """The parfor result must equal a plain comprehension over the same body."""

    items, broadcast = _fp_case()
    expected = [_dnp_freq_scan_fp_algorithm(n, *broadcast) for n in items]
    got = parfor(_dnp_freq_scan_fp_algorithm, items, broadcast, serial=False)
    for row_expected, row_got in zip(expected, got):
        assert np.array_equal(row_expected, row_got)


@pytest.mark.parametrize('serial', SERIALS)
def test_lvn_body_does_not_write_through(serial):
    """No broadcast entry, and no entry of the parameters dict, may be mutated."""

    items, broadcast = _lvn_case()
    frozen = _snapshot(broadcast)
    parfor(_dnp_freq_scan_lvn_algorithm, items, broadcast, serial=serial)
    _assert_unchanged(broadcast, frozen)


@pytest.mark.parametrize('serial', SERIALS)
def test_fp_body_does_not_write_through(serial):
    """No broadcast entry, and no entry of the parameters dict, may be mutated."""

    items, broadcast = _fp_case()
    frozen = _snapshot(broadcast)
    parfor(_dnp_freq_scan_fp_algorithm, items, broadcast, serial=serial)
    _assert_unchanged(broadcast, frozen)


@needs_a_pool
def test_single_coil_row_is_a_scalar_on_both_paths():
    """A one-dimensional coil yields one scalar per frequency, as size(coil,2)=1."""

    rng = np.random.default_rng(7)
    items, broadcast = _lvn_case()
    broadcast[1]['coil'] = rng.standard_normal(DIM)

    serial = parfor(_dnp_freq_scan_lvn_algorithm, items, broadcast, serial=True)
    parallel = parfor(_dnp_freq_scan_lvn_algorithm, items, broadcast, serial=False)
    for row_serial, row_parallel in zip(serial, parallel):
        assert np.ndim(row_serial) == 0
        assert row_serial == row_parallel


def test_empty_frequency_list_produces_no_rows():
    """An empty mw_frq must leave the zeros([0 ncoils]) preallocation intact.

    Deliberately unguarded: with no items ``n_workers = min(poolsize(), 0)``
    is zero, so ``parfor()`` takes the serial path whatever ``gate`` says.
    There is no parallel behaviour to lose here, and a skip would claim a
    coverage gap that does not exist.
    """
    _, broadcast = _lvn_case()
    assert parfor(_dnp_freq_scan_lvn_algorithm, [], broadcast, serial=False) == []


def test_end_to_end_assembly_and_no_parameter_leak():
    """dnp_freq_scan() must assemble the rows in item order and not touch the caller.

    Deliberately unguarded: this asserts what ``dnp_freq_scan()`` returns, not
    that two paths agree. Every claim below -- the shape and dtype of the
    preallocation, the caller's dictionary surviving the translated mw_frq
    write, each row equalling the body called by hand -- holds whichever path
    ``parfor()`` takes internally, so the test is worth running on a one-core
    mask and under SPINTROPY_SERIAL=1 as well as on a pool.
    """

    rng = np.random.default_rng(11)
    H, R, K, mw_oper, ez_oper = _synthetic_operators(3)

    spin_system = {
        'bas': {'formalism': 'sphten-liouv'},
        'inter': {'assumptions': 'esr', 'magnet': 3.4},
        'rlx': {'theories': []},
        'tols': {'freeg': 2.0023193043622, 'rlx_integration': 1e-4},
    }
    mw_frq_raw = np.linspace(-2.0, 2.0, NFRQ)
    parameters = {
        'method': 'lvn-backs',
        'mw_pwr': 0.7,
        'mw_frq': mw_frq_raw,
        'g_ref': 2.0031,
        'rho0': rng.standard_normal(DIM) + 1j * rng.standard_normal(DIM),
        'coil': rng.standard_normal((DIM, 2)),
        'mw_oper': mw_oper,
        'ez_oper': ez_oper,
    }
    before = dict(parameters)

    dnp = dnp_freq_scan(spin_system, parameters, H, R, K)

    # Shape and dtype come from zeros([numel(mw_frq) size(coil,2)],'like',1i)
    assert dnp.shape == (NFRQ, 2)
    assert dnp.dtype == complex
    assert np.all(np.isfinite(dnp))

    # The caller's parameters dictionary must survive the translated mw_frq write
    assert set(parameters) == set(before)
    assert parameters['mw_frq'] is before['mw_frq']
    assert np.array_equal(parameters['mw_frq'], mw_frq_raw)

    # Rebuild the answer by hand, straight off the .m's damping and Liouville space statements
    R_damped = R.copy()
    R_damped[0, 0] = -np.mean(np.abs(R.diagonal()))
    shift = (
        spin('E')[1]
        * spin_system['inter']['magnet']
        * (parameters['g_ref'] - spin_system['tols']['freeg'])
        / spin_system['tols']['freeg']
    )
    mw_frq = mw_frq_raw - shift
    L = sps.csc_matrix(H + 1j * R_damped + 1j * K + (parameters['mw_pwr'] / 2) * mw_oper)
    b = np.asarray(R_damped @ parameters['rho0']).ravel()
    broadcast = (mw_frq, parameters, L, b)
    for n in range(NFRQ):
        assert np.array_equal(dnp[n, :], _dnp_freq_scan_lvn_algorithm(n, *broadcast))


# --------------------------------------------------------------------------
# The condest guard
# --------------------------------------------------------------------------


class TestTheConditionNumberGuard:
    """The `.m`'s condest guard, both refusals.

    Identical in every respect to `dnp_field_scan`'s block, including upstream's
    "acuracy" spelling, so the reasoning is not repeated here -- see
    `tests/experiments/hyperpol/test_dnp_field_scan.py`. What this file adds is
    that the SECOND of the two files really carries it: the two `.m` blocks are
    duplicated upstream, and a guard in one function and not the other would
    leave half the exposure open with a green suite.
    """

    def _arguments(self, cond_target='well', theories=()):
        """A valid argument set whose `R` has a chosen conditioning."""

        rng = np.random.default_rng(11)
        H, R, K, mw_oper, ez_oper = _synthetic_operators(3)
        dim = R.shape[0]

        spin_system = {
            'bas': {'formalism': 'sphten-liouv'},
            'inter': {'assumptions': 'esr', 'magnet': 3.4},
            'rlx': {'theories': list(theories)},
            'tols': {'freeg': 2.0023193043622, 'rlx_integration': 1e-4},
        }
        parameters = {
            'method': 'lvn-backs',
            'mw_pwr': 0.7,
            'mw_frq': np.linspace(-2.0, 2.0, NFRQ),
            'g_ref': 2.0031,
            'rho0': rng.standard_normal(dim) + 1j * rng.standard_normal(dim),
            'coil': rng.standard_normal((dim, 2)),
            'mw_oper': mw_oper,
            'ez_oper': ez_oper,
        }

        if cond_target == 'well':
            R = -np.diag(np.linspace(1.0, 2.0, dim)).astype(complex)
        elif cond_target == 'singular':
            R = np.zeros((dim, dim), dtype=complex)
            R[0, 0] = -1.0
        elif cond_target == 'ill':
            R = -np.diag(np.concatenate([[1.0], np.full(dim - 1, 1e-7)])).astype(complex)

        return spin_system, parameters, H, R, K

    def test_a_well_conditioned_R_is_allowed_through(self):
        assert dnp_freq_scan(*self._arguments('well', theories=['redfield'])).shape == (NFRQ, 2)

    def test_a_singular_R_is_refused(self):
        with pytest.raises(ValueError, match='R must be non-singular.'):
            dnp_freq_scan(*self._arguments('singular', theories=['redfield']))

    @pytest.mark.parametrize('theory', ['redfield', 'naka-zwan'])
    def test_an_ill_conditioned_R_is_refused_for_both_theories(self, theory):
        with pytest.raises(ValueError, match='R acuracy too low'):
            dnp_freq_scan(*self._arguments('ill', theories=[theory]))

    @pytest.mark.parametrize('theory', ['t1_t2', 'lindblad'])
    def test_the_same_R_is_allowed_through_for_any_other_theory(self, theory):
        assert dnp_freq_scan(*self._arguments('ill', theories=[theory])).shape == (NFRQ, 2)


# --------------------------------------------------------------------------
# The column ordering of the backslash solves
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


def _sparse_lvn_case(dim=240, seed=5):
    """A sparse problem shaped like the Liouville space loop's, on which SuperLU's orderings differ."""

    # Deterministic pseudo-random content, never np.random's global state
    rng = np.random.default_rng(seed)

    # Hermitian Hamiltonian with a sparse, structurally symmetric pattern and a strong diagonal
    rows = rng.integers(0, dim, size=4 * dim)
    cols = rng.integers(0, dim, size=4 * dim)
    h_random = sps.csc_matrix((rng.standard_normal(4 * dim), (rows, cols)), shape=(dim, dim))
    H = sps.csc_matrix(h_random + h_random.T + 20.0 * sps.eye(dim, format='csc'))

    # Relaxation superoperator: negative definite diagonal
    R = sps.csc_matrix(sps.diags(-1.0 - rng.random(dim)))

    # Kinetics superoperator: structurally empty
    K = sps.csc_matrix((dim, dim))

    # Microwave operator with a sparse symmetric pattern of its own, and a diagonal electron Lz
    rows = rng.integers(0, dim, size=2 * dim)
    cols = rng.integers(0, dim, size=2 * dim)
    mw_random = sps.csc_matrix((rng.standard_normal(2 * dim), (rows, cols)), shape=(dim, dim))
    mw_oper = sps.csc_matrix(mw_random + mw_random.T)
    ez_oper = sps.csc_matrix(sps.diags(rng.standard_normal(dim)))

    # Detection states and the thermal equilibrium state
    coil = rng.standard_normal((dim, 2))
    rho0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)

    # Compose the Liouvillian and the right hand side as the Liouville space path of the .m does
    parameters = {'method': 'lvn-backs', 'coil': coil, 'ez_oper': ez_oper, 'mw_pwr': 0.7}
    L = sps.csc_matrix(H + 1j * R + 1j * K + (parameters['mw_pwr'] / 2) * mw_oper)
    b = np.asarray(R @ rho0).ravel()

    mw_frq = np.linspace(-3.0, 3.0, NFRQ)
    return list(range(NFRQ)), (mw_frq, parameters, L, b)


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
    """The column ordering SuperLU uses for the `.m`'s two backslash solves.

    MATLAB's backslash on a square sparse matrix of this kind runs its own
    sparse LU, with the fill-reducing ordering that solver picks. Here
    `spla.spsolve` runs SuperLU. On a 3,571-state solid-effect DNP
    Liouvillian, SuperLU's default ordering, COLAMD, filled the factors 2.8
    times as much as a minimum degree ordering on the pattern of A+A', and
    the solve took four times as long, so the Liouville space body asks for
    that ordering; in R2025b MATLAB's own sparse LU chose an approximate
    minimum degree ordering on A+A' for the same matrix. The Fokker-Planck
    body keeps the default: on its generator neither minimum degree ordering
    was the faster in both of the cases measured. These tests pin the two
    choices at SuperLU's own driver, and that the ordering changes the
    answer by rounding only.
    """

    @NEEDS_SUPERLU
    def test_the_lvn_backs_solve_orders_columns_on_the_pattern_of_a_plus_a_transpose(self, superlu_options):
        items, broadcast = _sparse_lvn_case()
        for n in items:
            _dnp_freq_scan_lvn_algorithm(n, *broadcast)
        assert [options.get('ColPerm') for options in superlu_options] == ['MMD_AT_PLUS_A'] * len(items)

    @NEEDS_SUPERLU
    def test_the_fp_backs_solve_keeps_the_default_ordering(self, superlu_options):
        items, broadcast = _fp_case()
        for n in items:
            _dnp_freq_scan_fp_algorithm(n, *broadcast)
        assert [options.get('ColPerm') for options in superlu_options] == [None] * len(items)

    def test_the_two_orderings_differ_on_the_fixture(self):
        """Guard: the comparison below is vacuous if both orderings permute alike."""
        _, (mw_frq, parameters, L, _) = _sparse_lvn_case()
        matrix = sps.csc_matrix(-1j * sps.csc_matrix(L - mw_frq[0] * parameters['ez_oper']))
        default_order = spla.splu(matrix, permc_spec='COLAMD').perm_c
        chosen_order = spla.splu(matrix, permc_spec='MMD_AT_PLUS_A').perm_c
        assert not np.array_equal(default_order, chosen_order)

    def test_the_lvn_backs_answer_is_the_default_ordering_answer_to_rounding(self):
        items, broadcast = _sparse_lvn_case()
        mw_frq, parameters, L, b = broadcast
        for n in items:
            # The answer of the solve with scipy's default ordering, COLAMD
            L_curr = sps.csc_matrix(L - mw_frq[n] * parameters['ez_oper'])
            expected = parameters['coil'].conj().T @ spla.spsolve(-1j * L_curr, b, permc_spec='COLAMD')

            got = _dnp_freq_scan_lvn_algorithm(n, *broadcast)
            assert np.max(np.abs(got - expected)) <= 1e-12 * np.max(np.abs(expected))


class TestTheLvnBacksSolveAgainstIndependentReferences:
    """The Liouville space solve, checked against references that owe nothing to SuperLU's ordering option.

    The `.m` solves the steady state with a backslash and projects it on the
    detection states. A dense LAPACK solve of the same system is an
    independent answer to that. The factor fill that the requested ordering
    gives, set beside the default ordering's, is what makes the solve cheap
    on a structurally symmetric Liouvillian; it is measured here by factoring
    again with whatever ordering the solve passed to SuperLU's driver.
    """

    def test_the_observable_is_the_dense_solve_projected_on_the_coils(self):
        items, broadcast = _sparse_lvn_case()
        mw_frq, parameters, L, b = broadcast
        for n in items:
            # Dense reference: the same linear system, solved by LAPACK
            matrix = (-1j * (L - mw_frq[n] * parameters['ez_oper'])).toarray()
            expected = parameters['coil'].conj().T @ np.linalg.solve(matrix, b)

            got = _dnp_freq_scan_lvn_algorithm(n, *broadcast)
            assert np.max(np.abs(got - expected)) <= 1e-12 * np.max(np.abs(expected))

    @NEEDS_SUPERLU
    def test_the_ordering_the_solve_requests_fills_the_factors_far_less_than_the_default(self, superlu_options):
        items, broadcast = _sparse_lvn_case()
        mw_frq, parameters, L, _ = broadcast
        for n in items:
            superlu_options.clear()
            _dnp_freq_scan_lvn_algorithm(n, *broadcast)
            assert len(superlu_options) == 1

            # Factor the solve's matrix again with the ordering it asked for, and with the default
            matrix = sps.csc_matrix(-1j * sps.csc_matrix(L - mw_frq[n] * parameters['ez_oper']))
            requested = spla.splu(matrix, permc_spec=superlu_options[0].get('ColPerm'))
            default = spla.splu(matrix, permc_spec='COLAMD')

            # Measured on this fixture: 23,024 entries against 38,550; MMD_ATA gives 33,346
            requested_fill = requested.L.nnz + requested.U.nnz
            default_fill = default.L.nnz + default.U.nnz
            assert requested_fill <= 0.7 * default_fill
