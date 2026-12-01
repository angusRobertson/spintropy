"""Tests for the kernel-form edits to kernel/includes/redfield_integral_async.py.

The include builds the auxiliary matrix as the serial one does:

    if rlx_onshell
        D=B-1i*(rates{s}(j)-rlx_shift)*speye(size(B));
    else
        D=-1i*(rates{s}(j)-rlx_shift)*speye(size(B));
    end

and its empty-Q warning is not Redfield-specific, because the include serves
two relaxation theories. `_brw_compute_kernel` cleans the fragment, not the
accumulator.

**This code path has no dispatcher.** `relaxation.py` carries no
`isworkernode`/`asyredf` branch and never calls this function, so nothing here is
reachable from a simulation. The tests below therefore pin the arithmetic
directly, by capturing the D that reaches the compute kernel, rather than
asserting on a superoperator no production caller can produce.

**The mask is written into copies.** ``A_mat`` is the caller's ``Q[n][k][m]``
itself, so a mask written into it would zero the caller's cell in the
species-0 pass, and the species-1 pass would build its ``A`` and ``C`` from the
damaged one. MATLAB's ``A=Q{n}{k,m}`` is copy-on-write, so the masked
assignments of ``redfield_integral_async.m`` never reach ``Q``. The three tests
on a dense cell of two species pin the caller's deck, each species' mask, and
the end-to-end answer. The reference is MATLAB R2026a's serial include on the
same deck, because the async include needs a parallel pool.

**The masked block of a sparse operand stays sparse.** MATLAB's
``A(~states{s},~states{s})=0`` is a sparse assignment whose cost follows the
stored elements. With scipy 1.16.1, a LIL assignment of the scalar ``0`` to an
index block copies a dense array of the block's shape and the operand's dtype,
``k x k`` for ``k`` states outside the species, and loops over every element of
it, so the include zeroes the stored elements inside the block of a CSC copy and
drops them (``KEEP: aa27ae00948656d8da4d4b``). Either route gives the right
values, so what the memory test asserts is the peak allocation inside the
include, measured with tracemalloc. The value tests check every queued operand
against MATLAB's assignment on a dense copy, and the end-to-end answer on a
sparse ``Q`` cell against MATLAB itself. Because ``tolil()`` returns a LIL
matrix as itself, a LIL route would also mask a LIL ``Q`` cell, or a LIL ``L0``
that ``clean_up`` hands back unchanged, in place.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.includes import redfield_integral_async as async_mod

RATE = 2.0
L0_VALUE = 0.5j


def fixture(empty_q=False):
    """The minimal Spinach object the include reads, and a rank-1 tensor deck."""

    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {
            'rlx_integration': 1e-6,
            'rlx_zero': 1e-14,
            'prop_chop': 1e-14,
            'small_matrix': 10,
            'dense_matrix': 0.5,
        },
        'bas': {'formalism': 'sphten-liouv', 'basis': np.array([[1]])},
        'chem': {'parts': [[0]]},
        'rlx': {'tau_c': [1 / 3]},
    }

    # One non-zero element in Q, so the quadruple loop queues exactly one job
    Q = [[[sps.csc_matrix((1, 1)) for _ in range(3)] for _ in range(3)]]
    if not empty_q:
        Q[0][0][0] = sps.csc_matrix(np.array([[1.0]]))
    L0 = sps.csc_matrix(np.array([[L0_VALUE]]))

    return spin_system, Q, L0


def stub_corrfun(spin_system, n, k, m, p, q, extract_states=False):
    """corrfun.m's three outputs for one chemical species and one exponential."""

    return [np.array([1.0])], [np.array([RATE])], [np.array([True])]


def scalar(matrix):
    """The single element of a 1x1 matrix, sparse or dense."""

    return complex(np.asarray(matrix.todense() if sps.issparse(matrix) else matrix).ravel()[0])


def run(monkeypatch, rlx_onshell=None, rlx_shift=None):
    """Queues the jobs and captures the (B, D) pair each one carries.

    `_brw_compute_kernel` is replaced rather than `expmint`, because the kernel
    resolves `expmint` through the lazy top-level namespace, which is
    deliberately uncached and must not be monkeypatched.
    """

    seen = []

    def stub_kernel(spin_system, w, A, B, C, D, upper_lim):
        seen.append((scalar(B), scalar(D)))
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=complex)

    monkeypatch.setattr(async_mod, '_brw_compute_kernel', stub_kernel)

    spin_system, Q, L0 = fixture()
    R = sps.csc_matrix((1, 1))
    if rlx_onshell is None and rlx_shift is None:
        # The oracle call sites pass exactly six positional arguments
        async_mod.redfield_integral_async(spin_system, Q, L0, R, stub_corrfun, None)
    else:
        async_mod.redfield_integral_async(
            spin_system, Q, L0, R, stub_corrfun, None, rlx_onshell=rlx_onshell, rlx_shift=rlx_shift
        )

    assert len(seen) == 1, f'the include queued {len(seen)} jobs, not one'
    return seen[0]


def test_the_default_is_the_on_shell_kernel_at_zero_shift(monkeypatch):
    """Redfield theory is the on-shell kernel at zero shift.

    The two kernel-form parameters come after `max_workers`, so a call that passes
    no more than the arguments up to `max_workers` by position leaves them at their
    defaults; the call here passes six, as the oracle call sites do.
    """

    B, D = run(monkeypatch)

    assert D == B - 1j * RATE


def test_the_on_shell_kernel_subtracts_the_shift_from_the_rate(monkeypatch):
    """redfield_integral_async.m, the on-shell branch -- D=B-1i*(rate-rlx_shift)*I."""

    B, D = run(monkeypatch, rlx_onshell=True, rlx_shift=0.5)

    assert D == B - 1j * (RATE - 0.5)


def test_the_off_shell_kernel_drops_the_background_liouvillian(monkeypatch):
    """redfield_integral_async.m, the off-shell branch -- D=-1i*(rate-rlx_shift)*I, with no B."""

    B, D = run(monkeypatch, rlx_onshell=False, rlx_shift=0.0)

    assert B != 0, 'the fixture has no background Liouvillian, so dropping it proves nothing'
    assert D == -1j * RATE
    assert D != B - 1j * RATE


def test_the_off_shell_kernel_also_takes_the_shift(monkeypatch):
    """redfield_integral_async.m, the off-shell branch -- the shift applies to both kernel forms."""

    _, D = run(monkeypatch, rlx_onshell=False, rlx_shift=0.5)

    assert D == -1j * (RATE - 0.5)


def test_the_empty_q_warning_is_no_longer_redfield_specific():
    """The include serves two relaxation theories, so the warning does not name Redfield."""

    spin_system, Q, L0 = fixture(empty_q=True)
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    async_mod.redfield_integral_async(spin_system, Q, L0, sps.csc_matrix((1, 1)), stub_corrfun, None)

    assert 'WARNING - relaxation integral found no significant elements in Q.' in sink.getvalue()
    assert 'Redfield module' not in sink.getvalue()


# --------------------------------------------------------------------------
# Two chemical species and a dense Q cell
# --------------------------------------------------------------------------

# Three basis states: the unit state, one belonging to species 1, one to species 2
TWO_SPECIES_STATES = [np.array([False, True, False]), np.array([False, False, True])]
TWO_SPECIES_WEIGHTS = [np.array([1.0]), np.array([0.5])]
TWO_SPECIES_RATES = [np.array([-2.0]), np.array([-3.0])]
TWO_SPECIES_Q = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
TWO_SPECIES_L0 = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.0, 0.5, -1.0]])

# MATLAB R2026a's serial include redfield_integral_serial.m on the same object, Q{1}{2,2}, L0
# and a corrfun handle returning the weights, rates and states above; the async include queues
# the same A, B, C, D but needs a parallel pool, so the serial answer is the reference for both
# fmt: off
MATLAB_TWO_SPECIES_R = np.array([
    [ -8.1738585549530196 -  6.2884679933235246j, -16.459521492450694 -  9.1159177219419085j,
     -22.141921005509467  -  1.0024857160884602j],
    [ -0.055638433651060026 + 16.876840986149961j, -76.691664455859069 -  9.5635056365096673j,
      49.110284186782081  + 40.926131623776442j],
    [-43.902844666998298  -  0.45245278060535554j, -117.57159583917483 - 32.788949429868495j,
     -103.94850961217094  -  5.1910707601148456j],
])
# fmt: on


def two_species_fixture():
    """A dense rank-1 deck with one non-zero cell, and a dense background."""

    spin_system, _, _ = fixture()
    spin_system['bas']['basis'] = np.array([[0], [1], [2]])
    Q = [[[sps.csc_matrix((3, 3)) for _ in range(3)] for _ in range(3)]]
    Q[0][1][1] = TWO_SPECIES_Q.copy()
    return spin_system, Q, TWO_SPECIES_L0.copy()


def two_species_corrfun(spin_system, n, k, m, p, q, extract_states=False):
    """corrfun.m's three outputs for two chemical species, one exponential each."""

    return TWO_SPECIES_WEIGHTS, TWO_SPECIES_RATES, TWO_SPECIES_STATES


def masked(matrix, states):
    """MATLAB's A(~states,~states)=0 on a copy."""

    answer = np.array(matrix)
    answer[np.ix_(~states, ~states)] = 0
    return answer


def test_a_dense_q_cell_and_background_are_not_written_into():
    """A=Q{n}{k,m} is a by-value copy in MATLAB, so the caller's Q and L0 survive."""

    # Run the whole include, compute kernel and all
    spin_system, Q, L0 = two_species_fixture()
    async_mod.redfield_integral_async(spin_system, Q, L0, sps.csc_matrix((3, 3)), two_species_corrfun, None)

    # Every element of the dense cell and of the background is still there
    np.testing.assert_array_equal(Q[0][1][1], TWO_SPECIES_Q)
    np.testing.assert_array_equal(L0, TWO_SPECIES_L0)


def test_each_species_masks_only_its_own_block(monkeypatch):
    """The .m's masked assignments -- species s zeroes (~states{s},~states{s}) and nothing else."""

    # Capture the coupling matrices each queued job carries
    seen = []

    def stub_kernel(spin_system, w, A, B, C, D, upper_lim):
        seen.append((np.array(A), np.array(C)))
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=complex)

    monkeypatch.setattr(async_mod, '_brw_compute_kernel', stub_kernel)
    spin_system, Q, L0 = two_species_fixture()
    async_mod.redfield_integral_async(spin_system, Q, L0, sps.csc_matrix((3, 3)), two_species_corrfun, None)

    # One job per species, each masked from the pristine cell
    assert len(seen) == 2, f'the include queued {len(seen)} jobs, not two'
    for s, (A, C) in enumerate(seen):
        np.testing.assert_array_equal(A, masked(TWO_SPECIES_Q, TWO_SPECIES_STATES[s]))
        np.testing.assert_array_equal(C, masked(TWO_SPECIES_Q.conj().T, TWO_SPECIES_STATES[s]))


def test_two_species_agree_with_matlab_and_with_the_serial_include():
    """The two MATLAB includes queue the same terms, so the two Python includes must agree too."""

    # The async include, end to end, against the MATLAB serial answer
    from spintropy import redfield_integral_serial
    from spintropy.kernel.utilities.expmint import expmint

    spin_system, Q, L0 = two_species_fixture()
    R = async_mod.redfield_integral_async(spin_system, Q, L0, sps.csc_matrix((3, 3)), two_species_corrfun, None)
    R = R.toarray() if sps.issparse(R) else np.asarray(R)
    np.testing.assert_allclose(R, MATLAB_TWO_SPECIES_R, rtol=1e-12, atol=0.0)

    # And against the Python serial include on a fresh deck
    spin_system, Q, L0 = two_species_fixture()
    R_serial = redfield_integral_serial(spin_system, Q, L0, sps.csc_matrix((3, 3)), two_species_corrfun, expmint)
    R_serial = R_serial.toarray() if sps.issparse(R_serial) else np.asarray(R_serial)
    np.testing.assert_allclose(R, R_serial, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize('make', [sps.csc_matrix, sps.csr_matrix], ids=['csc', 'csr'])
def test_a_sparse_q_cell_agrees_with_matlab_and_with_the_serial_include(make):
    """The sparse route masks A and C as MATLAB does, so the integral is MATLAB's.

    The cell is sparse, so A and C take the sparse route. clean_up turns the
    3 x 3 background dense, as it turns any non-empty matrix with a dimension
    below tols.small_matrix, so B and D take the dense one.
    """

    from spintropy import redfield_integral_serial
    from spintropy.kernel.utilities.expmint import expmint

    # The async include, end to end, against the MATLAB serial answer
    spin_system, Q, L0 = two_species_fixture()
    Q[0][1][1] = make(TWO_SPECIES_Q)
    R = async_mod.redfield_integral_async(
        spin_system, Q, sps.csc_matrix(L0), sps.csc_matrix((3, 3)), two_species_corrfun, None
    )
    R = R.toarray() if sps.issparse(R) else np.asarray(R)
    np.testing.assert_allclose(R, MATLAB_TWO_SPECIES_R, rtol=1e-12, atol=0.0)

    # And against the Python serial include on a fresh deck
    spin_system, Q, L0 = two_species_fixture()
    Q[0][1][1] = make(TWO_SPECIES_Q)
    R_serial = redfield_integral_serial(
        spin_system, Q, sps.csc_matrix(L0), sps.csc_matrix((3, 3)), two_species_corrfun, expmint
    )
    R_serial = R_serial.toarray() if sps.issparse(R_serial) else np.asarray(R_serial)
    np.testing.assert_allclose(R, R_serial, rtol=1e-12, atol=0.0)


# --------------------------------------------------------------------------
# The masked block of each chemical species
#
# Six states: the unit state, which belongs to no species, two states of the
# first species and three of the second. Clean-up is disabled, so B is L0
# itself, and every value compared is exact. The queued jobs are captured
# where the compute kernel receives them.
# --------------------------------------------------------------------------

# Each species' states, and its correlation function weight and rate
SIX_STATES = [np.array([False, True, True, False, False, False]), np.array([False, False, False, True, True, True])]
SIX_WEIGHTS = [np.array([1.0]), np.array([0.5])]
SIX_RATES = [np.array([-2.0]), np.array([-3.0])]

# A coupling matrix with no zero element, and a background with a zero diagonal element
SIX_Q = np.arange(1.0, 37.0).reshape(6, 6) + 1j * np.arange(36.0, 0.0, -1.0).reshape(6, 6)
SIX_L0 = np.diag([0.0, 1.0, -1.0, 2.0, -2.0, 3.0]) + np.diag([0.5j] * 5, 1) - np.diag([0.5j] * 5, -1)

# Each sparse kind an operand may arrive in, and the kind of the masked copy
SPARSE_KINDS = [
    (sps.csc_matrix, sps.csc_matrix),
    (sps.csr_matrix, sps.csc_matrix),
    (sps.coo_matrix, sps.csc_matrix),
    (sps.lil_matrix, sps.csc_matrix),
    (sps.csc_array, sps.csc_array),
    (sps.csr_array, sps.csc_array),
]
SPARSE_IDS = ['csc', 'csr', 'coo', 'lil', 'csc-array', 'csr-array']


def six_state_system():
    """The fixture's object, with clean-up disabled."""

    spin_system, _, _ = fixture()
    spin_system['sys']['disable'] = ['clean-up']
    return spin_system


def rank_one_deck(cell):
    """A rank-1 deck whose only non-zero cell is the one given, at the middle projections."""

    dim = cell.shape[0]
    Q = [[[sps.csc_matrix((dim, dim)) for _ in range(3)] for _ in range(3)]]
    Q[0][1][1] = cell
    return Q


def six_state_corrfun(spin_system, n, k, m, p, q, extract_states=False):
    """corrfun.m's three outputs for the two species, one exponential each."""

    return SIX_WEIGHTS, SIX_RATES, SIX_STATES


def stored_twice(matrix):
    """A CSC matrix storing each non-zero element of a dense one twice, at half its value, rows in decreasing order."""

    columns, rows = np.nonzero(matrix.T)
    order = np.lexsort((-rows, columns))
    rows, columns = rows[order], columns[order]
    indptr = 2 * np.concatenate([[0], np.cumsum(np.bincount(columns, minlength=matrix.shape[1]))])
    halves = np.repeat(matrix[rows, columns] / 2, 2)
    return sps.csc_matrix((halves, np.repeat(rows, 2), indptr), shape=matrix.shape)


def stored_once_in_order(matrix):
    """Whether every column of a CSC matrix stores each of its rows once, in increasing order."""

    return all(
        bool(np.all(np.diff(matrix.indices[matrix.indptr[n] : matrix.indptr[n + 1]]) > 0))
        for n in range(matrix.shape[1])
    )


class JobRecorder:
    """A stub compute kernel that keeps the A, B, C and D of every job and returns no elements."""

    def __init__(self):
        self.seen = []

    def __call__(self, spin_system, w, A, B, C, D, upper_lim):
        self.seen.append((A, B, C, D))
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=complex)


@pytest.mark.parametrize(('make', 'expected_type'), SPARSE_KINDS, ids=SPARSE_IDS)
def test_each_sparse_operand_is_masked_as_the_dense_assignment_masks_it(monkeypatch, make, expected_type):
    """A(~states{s},~states{s})=0, and the same for B, C and D: values, stored elements and CSC storage.

    The references are dense copies with each species' block assigned zero,
    as the .m assigns it. The coupling matrix and the background arrive in
    the kind under test, each element stored twice at half its value where
    the kind can hold that, so that a copy which kept a duplicate, or a
    zeroed element, would store more elements than MATLAB does.
    """

    # Queue both species' jobs and capture them
    recorder = JobRecorder()
    monkeypatch.setattr(async_mod, '_brw_compute_kernel', recorder)
    async_mod.redfield_integral_async(
        six_state_system(),
        rank_one_deck(make(stored_twice(SIX_Q))),
        make(stored_twice(SIX_L0)),
        sps.csc_matrix((6, 6), dtype=complex),
        six_state_corrfun,
        None,
    )

    # A, B, C and D carry exactly the elements MATLAB's masked assignment leaves
    assert len(recorder.seen) == 2, f'the include queued {len(recorder.seen)} jobs, not two'
    for s, (A, B, C, D) in enumerate(recorder.seen):
        D_unmasked = SIX_L0 - 1j * SIX_RATES[s][0] * np.eye(6)
        for operand, unmasked in ((A, SIX_Q), (B, SIX_L0), (C, SIX_Q.conj().T), (D, D_unmasked)):
            reference = masked(unmasked, SIX_STATES[s])
            assert type(operand) is expected_type
            np.testing.assert_array_equal(operand.toarray(), reference)
            assert operand.nnz == np.count_nonzero(reference)
            assert stored_once_in_order(operand)


@pytest.mark.parametrize('make', [sps.csc_matrix, sps.lil_matrix], ids=['csc', 'lil'])
def test_a_sparse_q_cell_and_background_are_not_written_into(monkeypatch, make):
    """A=Q{n}{k,m} and B=clean_up(...,L0,...) are by-value copies in MATLAB, so the caller's Q and L0 survive.

    With clean-up disabled, clean_up hands L0 back as itself, so B is the
    caller's object. tolil() returns a LIL matrix as itself, so a LIL route
    would zero a LIL cell and a LIL background in place, and the second species
    would then queue its job from the first species' masked copies. tocsc() would
    do the same to CSC storage without its copy.
    """

    # Queue both species' jobs
    monkeypatch.setattr(async_mod, '_brw_compute_kernel', JobRecorder())
    Q = rank_one_deck(make(SIX_Q))
    L0 = make(SIX_L0)
    async_mod.redfield_integral_async(
        six_state_system(), Q, L0, sps.csc_matrix((6, 6), dtype=complex), six_state_corrfun, None
    )

    # Every element of the cell and of the background is still there
    np.testing.assert_array_equal(Q[0][1][1].toarray(), SIX_Q)
    np.testing.assert_array_equal(L0.toarray(), SIX_L0)


# --------------------------------------------------------------------------
# The cost of the masked block
#
# 2048 states: the unit state, 16 states of the first species and 2031 of the
# second. The first species' mask leaves k = 2032 states, whose complex block
# is k*k*16 = 66,064,384 B. Each operand stores 4096 elements, 64 KiB of
# values, so a masking that costs what MATLAB's sparse assignment costs fits
# many times over in a sixteenth of that block, the queue of both species'
# jobs included.
# --------------------------------------------------------------------------

# The number of states
BIG_DIM = 2048

# The first species owns states 1 to 16 and the second the rest; state 0 is the unit state
BIG_STATES = [(np.arange(BIG_DIM) >= 1) & (np.arange(BIG_DIM) <= 16), np.arange(BIG_DIM) >= 17]


def big_operand(offset, scale):
    """A complex CSC matrix storing its main diagonal and one wrapped off-diagonal, none of it zero."""

    columns = np.repeat(np.arange(BIG_DIM), 2)
    rows = (columns + np.tile([0, offset], BIG_DIM)) % BIG_DIM
    values = scale * ((1 + rows % 7) + 1j * (1 + columns % 5))
    return sps.csc_matrix((values, (rows, columns)), shape=(BIG_DIM, BIG_DIM))


def big_system():
    """The fixture's object, with tolerances under which clean_up keeps the background sparse, and its deck."""

    spin_system, _, _ = fixture()
    spin_system['tols']['small_matrix'] = 200
    spin_system['tols']['dense_matrix'] = 0.15
    return spin_system, rank_one_deck(big_operand(1, 1.0)), big_operand(5, 0.5)


def big_corrfun(spin_system, n, k, m, p, q, extract_states=False):
    """corrfun.m's three outputs for the two species of the big object, one exponential each."""

    return SIX_WEIGHTS, SIX_RATES, BIG_STATES


def test_the_masked_block_of_a_sparse_operand_is_never_built_dense(monkeypatch):
    """The .m's sparse assignment costs what the stored elements cost, and so must the include's.

    Through LIL, scipy 1.16.1 builds the first species' whole 2032 x 2032
    complex block, 66,064,384 B, for each of the four operands, and loops
    over its 4,129,024 elements. That route still gives the right values, so the
    peak allocation inside the include is what is asserted, against a sixteenth of
    that block. A first call is made untraced, because the first call imports
    modules, and their allocations are not the masking's.
    """

    import tracemalloc

    # The object, the size of the first species' block, and an untraced first call
    monkeypatch.setattr(async_mod, '_brw_compute_kernel', JobRecorder())
    spin_system, Q, L0 = big_system()
    R = sps.csc_matrix((BIG_DIM, BIG_DIM), dtype=complex)
    wiped = int(np.count_nonzero(~BIG_STATES[0]))
    assert wiped == 2032
    dense_block = wiped * wiped * 16
    async_mod.redfield_integral_async(spin_system, Q, L0, R, big_corrfun, None)

    # The traced call
    recorder = JobRecorder()
    monkeypatch.setattr(async_mod, '_brw_compute_kernel', recorder)
    tracemalloc.start()
    try:
        async_mod.redfield_integral_async(spin_system, Q, L0, R, big_corrfun, None)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    sparse_jobs = [all(sps.issparse(operand) for operand in job) for job in recorder.seen]
    assert sparse_jobs == [True, True], 'precondition: A, B, C and D are queued sparse, for both species'
    assert peak < dense_block / 16, f'peak {peak} B inside the include -- a dense {wiped} x {wiped} block was built'


# --------------------------------------------------------------------------
# Three species whose states overlap
#
# Seven states: the unit state, which belongs to no species, and three species
# that share states 2, 3 and 5 pairwise, so that the block where masked rows
# meet masked columns differs from the union of masked rows and columns. The
# compute kernel is a stub returning the elements of -w*A*(B*C + D), so that
# R carries all four masked operands, and the reference is MATLAB's
# assignment on dense copies with the same algebra. The second species has
# two exponentials.
# --------------------------------------------------------------------------

# Each species' states, weights and rates
OVERLAP_STATES = [
    np.array([False, True, True, True, False, False, False]),
    np.array([False, False, False, True, True, True, False]),
    np.array([False, False, True, False, False, True, True]),
]
OVERLAP_WEIGHTS = [np.array([0.7]), np.array([0.25, -0.4]), np.array([1.3])]
OVERLAP_RATES = [np.array([-1.5]), np.array([-2.5, -4.0]), np.array([-3.5])]


def overlap_operands():
    """A sparse-patterned complex coupling matrix and background, from a fixed seed."""

    generator = np.random.default_rng(20261029)
    shape = (7, 7)
    coupling = (generator.standard_normal(shape) + 1j * generator.standard_normal(shape)) * (
        generator.random(shape) < 0.6
    )
    background = (generator.standard_normal(shape) + 1j * generator.standard_normal(shape)) * (
        generator.random(shape) < 0.5
    )
    return coupling, background


def overlap_corrfun(spin_system, n, k, m, p, q, extract_states=False):
    """corrfun.m's three outputs for the three overlapping species."""

    return OVERLAP_WEIGHTS, OVERLAP_RATES, OVERLAP_STATES


def product_kernel(spin_system, w, A, B, C, D, upper_lim):
    """A stub compute kernel returning the elements of -w*A*(B*C + D), so that every masked operand reaches R."""

    fragment = sps.coo_matrix(-w * (A @ (B @ C + D)))
    return fragment.row, fragment.col, fragment.data.astype(complex)


def overlap_reference(coupling, background):
    """The sum over species and exponentials of -w*A*(B*C + D), each operand masked as the .m masks it."""

    reference = np.zeros((7, 7), dtype=complex)
    for s in range(3):
        for j in range(len(OVERLAP_WEIGHTS[s])):
            A = masked(coupling, OVERLAP_STATES[s])
            B = masked(background, OVERLAP_STATES[s])
            C = masked(coupling.conj().T, OVERLAP_STATES[s])
            D = masked(background - 1j * OVERLAP_RATES[s][j] * np.eye(7), OVERLAP_STATES[s])
            reference = reference - OVERLAP_WEIGHTS[s][j] * (A @ (B @ C + D))
    return reference


@pytest.mark.parametrize('make', [sps.csc_matrix, sps.lil_matrix, sps.csr_array], ids=['csc', 'lil', 'csr-array'])
def test_overlapping_species_give_the_dense_assignment_answer_with_no_lil_write(monkeypatch, make):
    """A(~states{s},~states{s})=0 for overlapping species, through R, and no LIL element write on the way.

    The .m's assignment is a sparse operation whose cost follows the stored
    elements, so the include's sparse operands are never written element by
    element through LIL, whose scalar block assignment builds the dense block.
    Every LIL write is counted, and passed on, so the values are checked on
    any route.
    """

    # Count every element write into LIL storage
    lil_writes = []
    for lil_kind in (sps.lil_matrix, sps.lil_array):
        original = lil_kind.__setitem__

        def counted(self, index, value, original=original):
            lil_writes.append(type(self).__name__)
            return original(self, index, value)

        monkeypatch.setattr(lil_kind, '__setitem__', counted)

    # Queue and compute the three species' jobs, on sparse inputs of the kind under test
    monkeypatch.setattr(async_mod, '_brw_compute_kernel', product_kernel)
    coupling, background = overlap_operands()
    Q = rank_one_deck(make(coupling))
    L0 = make(background)
    lil_writes.clear()
    R = async_mod.redfield_integral_async(
        six_state_system(), Q, L0, sps.csc_matrix((7, 7), dtype=complex), overlap_corrfun, None
    )

    # The answer is the dense assignment's, and nothing was written through LIL
    R = R.toarray() if sps.issparse(R) else np.asarray(R)
    np.testing.assert_allclose(R, overlap_reference(coupling, background), rtol=1e-13, atol=1e-13)
    assert lil_writes == [], f'{len(lil_writes)} element writes through LIL inside the include'
