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

The last section covers the Fokker-Planck path's two routes. With the
polyadic option and the `fp-gmres` method the phase derivative is an implicit
FFT and GMRES runs on actions, preconditioned by spin-sized Fourier blocks;
every other combination keeps the explicit matrices. Both are compared with a
dense solve written out in this module from `np.kron` and a dense Fourier
derivative, which uses none of the code under test.

The grumble's first check is pinned as well: an H, R or K that MATLAB's
isnumeric would call not numeric (a boolean array, dense or sparse, a text
array, an object array) is refused with the .m's message.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.sparse.linalg._dsolve import _superlu as superlu_module

import spintropy.experiments.hyperpol.dnp_freq_scan as module
from conftest import needs_a_pool
from spintropy import Polyadic, parfor, spin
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

    # The explicit route never reads the last two entries, the spin-sized generator and the phase wave numbers
    static_gen = H + 1j * R + 1j * K
    wave_nums = 1j * np.fft.fftfreq(spc_dim, 1 / spc_dim)

    broadcast = (mw_frq, parameters, H_rep, R_rep, K_rep, MW, PT, b, spn_dim, spc_dim, False, static_gen, wave_nums)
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


def _nonzero_pattern(matrix):
    """The boolean pattern of a dense or sparse matrix's non-zero elements, as a dense array."""
    return (matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)) != 0


class TestTheMatricesMustBeNumeric:
    """The .m refuses an H, R or K for which isnumeric is false, as it is for a logical or a character array."""

    @pytest.mark.parametrize('position', [2, 3, 4], ids=['H', 'R', 'K'])
    @pytest.mark.parametrize(
        'not_numeric',
        [
            _nonzero_pattern,
            lambda matrix: sps.csc_matrix(_nonzero_pattern(matrix)),
            lambda matrix: np.full(matrix.shape, 'a'),
            lambda matrix: np.zeros(matrix.shape, dtype=object),
        ],
        ids=['boolean', 'boolean_sparse', 'text', 'object'],
    )
    def test_a_matrix_that_is_not_numeric_is_refused(self, position, not_numeric):
        arguments = list(TestTheConditionNumberGuard()._arguments('well'))
        arguments[position] = not_numeric(arguments[position])
        message = '^' + re.escape('H, R and K arguments must be matrices.') + '$'
        with pytest.raises(ValueError, match=message):
            dnp_freq_scan(*arguments)

    def test_the_same_arguments_with_numeric_matrices_pass(self):
        assert dnp_freq_scan(*TestTheConditionNumberGuard()._arguments('well')).shape == (NFRQ, 2)


class TestTheNumericCheckComesBeforeTheSizeCheck:
    """The .m tests isnumeric in its first condition and the sizes in its second, so the first message wins."""

    def test_a_sparse_boolean_k_of_the_wrong_size_is_refused_as_not_a_matrix(self):
        arguments = list(TestTheConditionNumberGuard()._arguments('well'))
        arguments[4] = sps.csr_matrix(np.eye(2, dtype=bool))
        message = '^' + re.escape('H, R and K arguments must be matrices.') + '$'
        with pytest.raises(ValueError, match=message):
            dnp_freq_scan(*arguments)

    @pytest.mark.parametrize('integer_type', [np.int8, np.int32, np.uint16])
    def test_an_integer_h_of_the_wrong_size_passes_the_numeric_check(self, integer_type):
        arguments = list(TestTheConditionNumberGuard()._arguments('well'))
        arguments[2] = np.eye(2, dtype=integer_type)
        message = '^' + re.escape('H, R and K matrices must have the same dimension.') + '$'
        with pytest.raises(ValueError, match=message):
            dnp_freq_scan(*arguments)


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


# --------------------------------------------------------------------------
# The Fokker-Planck path: explicit matrices and the implicit Fourier route
# --------------------------------------------------------------------------

# Spin space dimension of the Fokker-Planck fixtures, a square so that zeeman-liouv can find its unit state
FP_DIM = 16


def _hand_derivative(npoints):
    """The first-derivative Fourier differentiation matrix on equispaced phases, by a dense transform."""
    wave = np.fft.fftfreq(npoints, 1 / npoints)
    if npoints % 2 == 0:
        wave[npoints // 2] = 0
    return np.real(np.fft.ifft(1j * wave[:, np.newaxis] * np.fft.fft(np.eye(npoints), axis=0), axis=0))


def _fp_arguments(formalism='sphten-liouv', enable=(), method='fp-backs', nphases=4, sparse=True, seed=3):
    """A Fokker-Planck problem whose carrier frequency is of the size of the Hamiltonian, so phase turning matters."""

    rng = np.random.default_rng(seed)

    # Hermitian Hamiltonian, negative definite relaxation, a little exchange, and a Hermitian microwave operator
    h_dense = rng.standard_normal((FP_DIM, FP_DIM)) + 1j * rng.standard_normal((FP_DIM, FP_DIM))
    h_dense = h_dense + h_dense.conj().T + 5.0 * np.diag(np.arange(FP_DIM) % 5)
    r_dense = -np.diag(1.0 + rng.random(FP_DIM)).astype(complex)
    k_dense = -0.1 * np.diag(rng.random(FP_DIM)).astype(complex)
    mw_dense = rng.standard_normal((FP_DIM, FP_DIM))
    mw_dense = (mw_dense + mw_dense.T).astype(complex)
    form = sps.csc_matrix if sparse else np.asarray

    # A magnet weak enough to put the microwave carrier at about nine radians per second
    spin_system = {
        'bas': {'formalism': formalism},
        'inter': {'assumptions': 'labframe', 'magnet': 5e-11},
        'rlx': {'theories': []},
        'tols': {'freeg': 2.0023193043622, 'rlx_integration': 1e-4},
        'sys': {'enable': list(enable)},
    }
    parameters = {
        'method': method,
        'mw_pwr': 0.7,
        'mw_frq': np.array([-2.0, 0.5, 3.0]),
        'g_ref': 2.0031,
        'rho0': rng.standard_normal(FP_DIM) + 1j * rng.standard_normal(FP_DIM),
        'coil': rng.standard_normal((FP_DIM, 2)) + 1j * rng.standard_normal((FP_DIM, 2)),
        'mw_oper': form(mw_dense),
        'nphases': nphases,
    }
    return spin_system, parameters, form(h_dense), form(r_dense), form(k_dense)


def _dense(matrix):
    """Whatever came in, as a dense complex array."""
    return np.asarray(matrix.toarray() if sps.issparse(matrix) else matrix, dtype=complex)


def _reference_fp_scan(spin_system, parameters, H, R, K):
    """The Fokker-Planck steady state by a dense solve of the generator written out with np.kron."""

    H, R, K, mw_oper = _dense(H), _dense(R), _dense(K), _dense(parameters['mw_oper'])
    spn_dim = H.shape[0]
    nphases = int(parameters['nphases'])

    # Damp the trace direction
    damping = np.mean(np.abs(np.diag(R)))
    if spin_system['bas']['formalism'] == 'sphten-liouv':
        R[0, 0] = -damping
    else:
        dim = int(np.sqrt(spn_dim))
        unit = np.eye(dim).flatten(order='F')
        R = R - (damping / dim) * np.outer(unit, unit)

    # Carrier frequencies
    carrier = -spin('E')[1] * (parameters['g_ref'] / spin_system['tols']['freeg']) * spin_system['inter']['magnet']
    frequencies = carrier + np.asarray(parameters['mw_frq'], dtype=float)

    # Phase grid operators
    phases = 2 * np.pi * np.arange(nphases) / nphases
    turning = np.kron(_hand_derivative(nphases), np.eye(spn_dim))
    static = np.kron(np.eye(nphases), H + 1j * R + 1j * K) + parameters['mw_pwr'] * np.kron(
        np.diag(np.cos(phases)), mw_oper
    )
    rhs = np.kron(np.ones(nphases), R @ np.asarray(parameters['rho0']).ravel())

    # One dense solve per frequency, folded over the phases
    coil = np.asarray(parameters['coil'])
    answer = np.zeros((frequencies.size, coil.shape[1]), dtype=complex)
    for n, frequency in enumerate(frequencies):
        steady = np.linalg.solve(-1j * (static + 1j * frequency * turning), rhs)
        answer[n, :] = coil.conj().T @ np.mean(steady.reshape((spn_dim, nphases), order='F'), axis=1)
    return answer


def _tapped(log, entry_of, real):
    """A stand-in that notes each call in a list and then does the real work."""

    def stand_in(*args, **kwargs):
        log.append(entry_of(*args, **kwargs))
        return real(*args, **kwargs)

    return stand_in


def _worst_gap(got, expected):
    """max|a-b| over max|b|."""
    return np.max(np.abs(got - expected)) / np.max(np.abs(expected))


@pytest.fixture
def in_this_process(monkeypatch):
    """Run the frequency loop here, and keep the broadcast tuple of each call for inspection."""
    broadcasts = []

    def plain_loop(body, items, broadcast, **options):
        broadcasts.append(broadcast)
        return [body(n, *broadcast) for n in items]

    monkeypatch.setattr(module, 'parfor', plain_loop)
    return broadcasts


class TestTheFokkerPlanckRoutesAgainstADenseSolve:
    """Every route gives the steady state of one generator."""

    def test_the_reference_feels_the_phase_turning(self):
        """Otherwise a route that dropped the derivative term would pass."""
        arguments = _fp_arguments(nphases=5)
        turning = _reference_fp_scan(*arguments)
        arguments[0]['inter']['magnet'] = 5e-9
        assert _worst_gap(_reference_fp_scan(*arguments), turning) > 1e-3

    def test_the_reference_feels_the_microwave_field_and_the_phase_grid(self):
        arguments = _fp_arguments(nphases=5)
        driven = _reference_fp_scan(*arguments)
        arguments[1]['mw_pwr'] = 0.0
        assert _worst_gap(_reference_fp_scan(*arguments), driven) > 1e-3
        assert _worst_gap(_reference_fp_scan(*_fp_arguments(nphases=1)), driven) > 1e-3

    @pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv'])
    @pytest.mark.parametrize('nphases', [1, 2, 4, 5, 8])
    def test_the_direct_solve(self, formalism, nphases):
        arguments = _fp_arguments(formalism, method='fp-backs', nphases=nphases)
        assert _worst_gap(dnp_freq_scan(*arguments), _reference_fp_scan(*arguments)) < 1e-10

    @pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv'])
    @pytest.mark.parametrize('nphases', [1, 2, 4, 5, 8])
    def test_the_explicit_iterative_solve(self, formalism, nphases):
        arguments = _fp_arguments(formalism, method='fp-gmres', nphases=nphases)
        assert _worst_gap(dnp_freq_scan(*arguments), _reference_fp_scan(*arguments)) < 1e-8

    @pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv'])
    @pytest.mark.parametrize('nphases', [1, 2, 4, 5, 8])
    def test_the_implicit_iterative_solve(self, formalism, nphases):
        """Complete multi-coil scans, on odd and even phase grids, in both Liouville bases."""
        arguments = _fp_arguments(formalism, enable=['polyadic'], method='fp-gmres', nphases=nphases)
        got = dnp_freq_scan(*arguments)
        assert got.shape == (3, 2)
        assert got.dtype == np.complex128
        assert _worst_gap(got, _reference_fp_scan(*arguments)) < 1e-8

    @pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv'])
    @pytest.mark.parametrize('enable', [[], ['polyadic']])
    @pytest.mark.parametrize('method', ['fp-backs', 'fp-gmres'])
    def test_dense_operands(self, in_this_process, formalism, enable, method):
        """Dense H, R, K and microwave operator: the Fourier blocks are then factorised densely."""
        arguments = _fp_arguments(formalism, enable=enable, method=method, nphases=4, sparse=False)
        assert _worst_gap(dnp_freq_scan(*arguments), _reference_fp_scan(*arguments)) < 1e-8
        assert type(in_this_process[0][11]) is np.ndarray

    @pytest.mark.parametrize('enable', [[], ['polyadic']])
    @pytest.mark.parametrize('method', ['fp-backs', 'fp-gmres'])
    @pytest.mark.parametrize('nphases', [1, 4, 5])
    def test_no_drive_and_no_hamiltonian_keep_the_equilibrium_state(self, enable, method, nphases):
        """With only relaxation and phase turning, the steady state is the supplied state at every phase."""
        spin_system, parameters, H, R, K = _fp_arguments(enable=enable, method=method, nphases=nphases)
        parameters['mw_pwr'] = 0.0
        got = dnp_freq_scan(spin_system, parameters, 0 * H, R, 0 * K)
        expected = np.tile(parameters['coil'].conj().T @ parameters['rho0'], (3, 1))
        assert np.allclose(got, expected, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize('enable', [[], ['polyadic']])
    def test_an_integer_valued_float_phase_count(self, enable):
        as_int = dnp_freq_scan(*_fp_arguments(enable=enable, method='fp-gmres', nphases=4))
        as_float = dnp_freq_scan(*_fp_arguments(enable=enable, method='fp-gmres', nphases=4.0))
        assert np.array_equal(as_int, as_float)

    @needs_a_pool
    def test_the_implicit_route_is_the_same_on_the_pool(self, monkeypatch):
        """The polyadic generator terms cross the broadcast, and each worker gives the bits of this process."""
        arguments = _fp_arguments(enable=['polyadic'], method='fp-gmres', nphases=5)
        pooled = dnp_freq_scan(*arguments)
        monkeypatch.setattr(
            module, 'parfor', lambda body, items, broadcast, **options: [body(n, *broadcast) for n in items]
        )
        assert np.array_equal(dnp_freq_scan(*arguments), pooled)


class TestWhatSwitchesTheImplicitRouteOn:
    """The polyadic option AND the fp-gmres method; neither alone, and never the rotating frame solvers."""

    @pytest.mark.parametrize(
        ('enable', 'method', 'implicit'),
        [
            ([], 'fp-backs', False),
            ([], 'fp-gmres', False),
            (['polyadic'], 'fp-backs', False),
            (['polyadic'], 'fp-gmres', True),
            (['gpu', 'polyadic'], 'fp-gmres', True),
        ],
    )
    def test_the_gate(self, in_this_process, monkeypatch, enable, method, implicit):
        """What the loop is handed, what the derivative is asked for, and whether the Fourier blocks are used."""
        asked: list = []
        applied: list = []
        real_fourdif, real_inverse = module.fourdif, module._phase_inverse
        monkeypatch.setattr(
            module, 'fourdif', _tapped(asked, lambda system, *rest: list(system['sys']['enable']), real_fourdif)
        )
        monkeypatch.setattr(module, '_phase_inverse', _tapped(applied, lambda *args, **kwargs: 1, real_inverse))
        arguments = _fp_arguments(enable=enable, method=method, nphases=4)
        dnp_freq_scan(*arguments)
        broadcast = in_this_process[0]
        assert broadcast[10] is implicit
        assert [isinstance(broadcast[position], Polyadic) for position in (2, 3, 4, 5, 6)] == [implicit] * 5
        assert ('polyadic' in asked[0]) is implicit
        assert (len(applied) > 0) is implicit
        if not implicit:
            assert all(sps.issparse(broadcast[position]) for position in (2, 3, 4, 5, 6))

    def test_the_other_options_reach_the_derivative_unchanged(self, in_this_process, monkeypatch):
        """Only the polyadic option is taken out for the explicit route."""
        asked: list = []
        real_fourdif = module.fourdif
        monkeypatch.setattr(
            module, 'fourdif', _tapped(asked, lambda system, *rest: list(system['sys']['enable']), real_fourdif)
        )
        dnp_freq_scan(*_fp_arguments(enable=['caching', 'polyadic', 'greedy'], method='fp-backs'))
        assert asked == [['caching', 'greedy']]

    @pytest.mark.parametrize('method', ['fp-backs', 'fp-gmres'])
    def test_the_callers_option_list_is_left_alone(self, method):
        arguments = _fp_arguments(enable=['polyadic'], method=method)
        option_list = arguments[0]['sys']['enable']
        system_block = arguments[0]['sys']
        dnp_freq_scan(*arguments)
        assert arguments[0]['sys'] is system_block
        assert arguments[0]['sys']['enable'] is option_list
        assert option_list == ['polyadic']

    def test_the_direct_solve_is_bit_identical_under_the_option(self):
        """Direct Fokker-Planck solves remain explicit even when polyadics are enabled."""
        plain = dnp_freq_scan(*_fp_arguments(enable=[], method='fp-backs', nphases=5))
        optioned = dnp_freq_scan(*_fp_arguments(enable=['polyadic'], method='fp-backs', nphases=5))
        assert np.array_equal(plain, optioned)

    @pytest.mark.parametrize('method', ['lvn-backs', 'lvn-gmres'])
    def test_the_rotating_frame_solvers_are_bit_identical_under_the_option(self, method):
        answers = []
        for enable in ([], ['polyadic']):
            spin_system, parameters, H, R, K = _fp_arguments(enable=enable, method=method)
            spin_system['inter']['assumptions'] = 'esr'
            parameters['ez_oper'] = sps.csc_matrix(np.diag(np.arange(FP_DIM) % 3 - 1.0))
            answers.append(dnp_freq_scan(spin_system, parameters, H, R, K))
        assert np.array_equal(answers[0], answers[1])

    def test_the_fokker_planck_path_reads_the_option_list(self):
        """A spin system without one is an error on this path, and of no interest to the rotating frame one."""
        spin_system, parameters, H, R, K = _fp_arguments(method='fp-backs')
        del spin_system['sys']
        with pytest.raises(KeyError):
            dnp_freq_scan(spin_system, parameters, H, R, K)


class TestTheImplicitSolve:
    """The pieces of the implicit route: the Fourier-block preconditioner, the GMRES call, and its failure."""

    @pytest.mark.parametrize('nphases', [1, 2, 3, 4, 5, 8])
    def test_the_fourier_blocks_invert_the_undriven_generator(self, in_this_process, nphases):
        """Without the microwave term the generator is block diagonal in the phase Fourier basis.

        On an even grid that holds only because the wave number of the Nyquist
        mode is zeroed, as the implicit derivative zeroes it.
        """
        spin_system, parameters, H, R, K = _fp_arguments(enable=['polyadic'], method='fp-gmres', nphases=nphases)
        parameters['mw_pwr'] = 0.0
        dnp_freq_scan(spin_system, parameters, H, R, K)
        mw_frq, _, H_rep, R_rep, K_rep, MW, PT, b, spn_dim, spc_dim, use_poly, static_gen, wave_nums = in_this_process[
            0
        ]
        assert (spn_dim, spc_dim) == (FP_DIM, nphases)
        rng = np.random.default_rng(nphases)
        probe = rng.standard_normal(b.size) + 1j * rng.standard_normal(b.size)
        for n in range(mw_frq.size):
            generator = H_rep + 1j * R_rep + 1j * K_rep + MW + 1j * mw_frq[n] * PT
            inverses = [
                module._block_inverse(static_gen, mw_frq[n] * wave_nums[phase], spn_dim) for phase in range(spc_dim)
            ]
            recovered = module._phase_inverse(module._generator_action(generator, probe), inverses, spn_dim, spc_dim)
            assert np.allclose(recovered, probe, rtol=0, atol=1e-11 * np.max(np.abs(probe)))

    def test_the_implicit_body_writes_into_nothing_it_is_handed(self, in_this_process):
        """A second pass over the same broadcast gives the same bits, and the entries it reads are unchanged."""
        first = dnp_freq_scan(*_fp_arguments(enable=['polyadic'], method='fp-gmres', nphases=5))
        broadcast = in_this_process[0]
        frozen = (broadcast[0].copy(), broadcast[7].copy(), _dense(broadcast[11]).copy(), broadcast[12].copy())
        probe = np.cos(np.arange(broadcast[7].size)) + 0j
        actions = [broadcast[position] @ probe for position in (2, 3, 4, 5, 6)]
        again = np.array([_dnp_freq_scan_fp_algorithm(n, *broadcast) for n in range(3)])
        assert np.array_equal(again, first)
        assert np.array_equal(broadcast[0], frozen[0])
        assert np.array_equal(broadcast[7], frozen[1])
        assert np.array_equal(_dense(broadcast[11]), frozen[2])
        assert np.array_equal(broadcast[12], frozen[3])
        for position, action in zip((2, 3, 4, 5, 6), actions):
            assert np.array_equal(broadcast[position] @ probe, action)

    def test_the_wave_numbers_are_those_of_the_phase_derivative(self, in_this_process):
        dnp_freq_scan(*_fp_arguments(enable=['polyadic'], method='fp-gmres', nphases=6))
        assert np.array_equal(in_this_process[0][12], 1j * np.array([0, 1, 2, 0, -2, -1]))
        in_this_process.clear()
        dnp_freq_scan(*_fp_arguments(enable=['polyadic'], method='fp-gmres', nphases=5))
        assert np.allclose(in_this_process[0][12], 1j * np.array([0, 1, 2, -2, -1]), rtol=0, atol=1e-15)

    def test_the_static_generator_is_spin_sized_and_damped(self, in_this_process):
        """H + iR + iK of the spin space, with the damped relaxation superoperator."""
        spin_system, parameters, H, R, K = _fp_arguments(enable=['polyadic'], method='fp-gmres', nphases=4)
        dnp_freq_scan(spin_system, parameters, H, R, K)
        damped = _dense(R)
        damped[0, 0] = -np.mean(np.abs(np.diag(_dense(R))))
        assert np.allclose(_dense(in_this_process[0][11]), _dense(H) + 1j * damped + 1j * _dense(K), rtol=1e-14, atol=0)

    @pytest.mark.parametrize(('nphases', 'restart'), [(1, 10), (4, 10)])
    def test_the_gmres_call(self, in_this_process, monkeypatch, nphases, restart):
        """Actions for the generator and the preconditioner, restart ten, tolerance 1e-10, one cycle per unknown."""
        calls = []
        real_gmres = spla.gmres

        def recording_gmres(A, b, **options):
            calls.append((A, b, options))
            return real_gmres(A, b, **options)

        monkeypatch.setattr(module.spla, 'gmres', recording_gmres)
        dnp_freq_scan(*_fp_arguments(enable=['polyadic'], method='fp-gmres', nphases=nphases))
        assert len(calls) == 3
        for A, b, options in calls:
            assert isinstance(A, spla.LinearOperator) and isinstance(options['M'], spla.LinearOperator)
            assert A.shape == (FP_DIM * nphases, FP_DIM * nphases)
            assert options['restart'] == restart
            assert options['rtol'] == 1e-10
            assert options['maxiter'] == FP_DIM * nphases

    def test_the_restart_is_capped_by_the_number_of_unknowns(self, monkeypatch):
        """Four unknowns restart after four vectors, not ten."""
        calls: list = []
        real_gmres = spla.gmres
        monkeypatch.setattr(module.spla, 'gmres', _tapped(calls, lambda A, b, **options: options, real_gmres))
        rng = np.random.default_rng(2)
        broadcast = (
            np.array([0.7]),
            {'method': 'fp-gmres', 'coil': rng.standard_normal((4, 1))},
            sps.csc_matrix(np.diag([1.0, 2.0, 3.0, 4.0])),
            sps.csc_matrix(-1j * np.eye(4)),
            sps.csc_matrix((4, 4)),
            sps.csc_matrix((4, 4)),
            sps.csc_matrix((4, 4)),
            rng.standard_normal(4) + 0j,
            4,
            1,
            True,
            sps.csc_matrix(np.diag([1.0, 2.0, 3.0, 4.0]) + np.eye(4)),
            np.array([0j]),
        )
        row = _dnp_freq_scan_fp_algorithm(0, *broadcast)
        assert calls[0]['restart'] == 4
        assert np.all(np.isfinite(row))

    def test_a_failed_implicit_solve_is_an_error(self, in_this_process, monkeypatch):
        """A nonzero convergence flag stops the scan, with the flag and the preconditioned residual in the message."""
        monkeypatch.setattr(module.spla, 'gmres', lambda A, b, **options: (np.zeros_like(b), 7))
        with pytest.raises(ValueError) as caught:
            dnp_freq_scan(*_fp_arguments(enable=['polyadic'], method='fp-gmres', nphases=4))
        assert str(caught.value) == 'implicit DNP GMRES failed: flag=7, relative residual=1.'

    def test_the_residual_reported_is_the_preconditioned_one(self, in_this_process, monkeypatch):
        """The residual of the returned vector through the Fourier blocks, over the right hand side through them."""
        real_gmres = spla.gmres
        expected = []

        def spoiled_gmres(A, b, **options):
            solution, _ = real_gmres(A, b, **options)
            solution = solution + 0.25 * np.max(np.abs(solution)) * np.cos(np.arange(b.size))
            precond = options['M'].matvec
            expected.append(np.linalg.norm(precond(b - A.matvec(solution))) / np.linalg.norm(precond(b)))
            expected.append(np.linalg.norm(b - A.matvec(solution)) / np.linalg.norm(b))
            return solution, -1

        monkeypatch.setattr(module.spla, 'gmres', spoiled_gmres)
        with pytest.raises(ValueError) as caught:
            dnp_freq_scan(*_fp_arguments(enable=['polyadic'], method='fp-gmres', nphases=4))
        assert f'{expected[0]:g}' != f'{expected[1]:g}'
        assert str(caught.value) == f'implicit DNP GMRES failed: flag=-1, relative residual={expected[0]:g}.'

    def test_the_explicit_iterative_solve_does_not_look_at_its_flag(self, in_this_process, monkeypatch):
        """Its .m call takes the solution alone."""
        monkeypatch.setattr(module.spla, 'gmres', lambda A, b, **options: (np.ones_like(b, dtype=complex), 7))
        got = dnp_freq_scan(*_fp_arguments(enable=[], method='fp-gmres', nphases=4))
        assert got.shape == (3, 2)
