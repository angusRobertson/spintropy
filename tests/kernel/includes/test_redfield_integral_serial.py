"""Tests for the kernel-form edits to kernel/includes/redfield_integral_serial.py.

The auxiliary matrix D depends on two values the calling theory block sets,
and the `clean_up` call rounds the integral fragment, not the accumulator:

    if rlx_onshell
        D=B-1i*(rates{s}(j)-rlx_shift)*speye(size(B));
    else
        D=-1i*(rates{s}(j)-rlx_shift)*speye(size(B));
    end
    ...
    R_int=clean_up(spin_system,R_int,1e-2*spin_system.tols.rlx_zero);
    R=R+R_int;

Both sit on the innermost loop of every Redfield build, and
neither is visible in the returned superoperator of a system small enough to
assert on by hand. So these tests do not run any physics: they hand the include
a stub `corrfun` and a stub `expmint`, capture the D it builds, and compare it
against the arithmetic the `.m` writes. The physics-level consequences -- that
on-shell at zero shift IS Redfield theory, and that the shift sign resolves to
`tau_c/(1+k*tau_c)` -- are pinned in `tests/kernel/test_relaxation.py`.

NOT covered here: the integral itself, which `src/spintropy/tests/kernel/
test_dynamic_integrity_includes_mex_suite.py` checks against the analytical
one-dimensional Redfield integral.

The tests at the end pin the masking of each chemical species' block,

    A(~states{s},~states{s})=0; B(~states{s},~states{s})=0;
    C(~states{s},~states{s})=0; D(~states{s},~states{s})=0;

which MATLAB does with a sparse assignment whose cost follows the stored
elements. With scipy 1.16.1, a LIL assignment of the scalar ``0`` to an index
block copies a dense array of the block's shape and the operand's dtype,
``k x k`` for ``k`` states outside the species, and loops over every element of
it, so the include zeroes the stored elements inside the block of a CSC copy and
drops them (``KEEP: 7075299679e30825aa8179``). Either route gives the right
values, so what the memory test asserts is the peak allocation inside the
include, measured with tracemalloc. The value tests check every operand against
MATLAB's assignment on a dense copy, and the end-to-end answer against MATLAB
itself. Because ``tolil()`` returns a LIL matrix as itself, a LIL route would
also mask a LIL ``Q`` cell, or a LIL ``L0`` that ``clean_up`` hands back
unchanged, in place.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import redfield_integral_serial

# The rate the stub correlation function reports, and the background
# Liouvillian, chosen so that B, the rate and the shift are all distinguishable
RATE = 2.0
L0_VALUE = 0.5j

# Below 0.5 * (1e-2 * rlx_zero), so accumulator cleaning would annihilate it
SUB_GRID = 1e-18


def fixture():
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

    # One non-zero element in Q, so the quadruple loop enters exactly once
    Q = [[[sps.csc_matrix((1, 1)) for _ in range(3)] for _ in range(3)]]
    Q[0][0][0] = sps.csc_matrix(np.array([[1.0]]))
    L0 = sps.csc_matrix(np.array([[L0_VALUE]]))

    return spin_system, Q, L0


def stub_corrfun(spin_system, n, k, m, p, q, extract_states=False):
    """corrfun.m's three outputs for one chemical species and one exponential."""

    return [np.array([1.0])], [np.array([RATE])], [np.array([True])]


def scalar(matrix):
    """The single element of a 1x1 matrix, sparse or dense."""

    return complex(np.asarray(matrix.todense() if sps.issparse(matrix) else matrix).ravel()[0])


class DRecorder:
    """A stub expmint that records the B and D it was handed, integrating to zero."""

    def __init__(self):
        self.seen = []

    def __call__(self, spin_system, B, C, D, upper_limit):
        self.seen.append((scalar(B), scalar(D)))
        return sps.csc_matrix((1, 1))

    @property
    def only(self):
        """The (B, D) pair of the single expected pass through the inner loop.

        B is compared against rather than L0 because the include hands expmint a
        clean_up()'d L0, quantised to a tols.rlx_integration/|upper_limit| grid.
        The relationship the .m asserts is between D and that B, not between D
        and the L0 the caller passed in.
        """

        assert len(self.seen) == 1, f'the include ran the inner loop {len(self.seen)} times, not once'
        return self.seen[0]


def run(rlx_onshell=None, rlx_shift=None, R=None):
    """Calls the include, positionally when neither kernel-form value is given."""

    spin_system, Q, L0 = fixture()
    if R is None:
        R = sps.csc_matrix((1, 1))
    recorder = DRecorder()

    if rlx_onshell is None and rlx_shift is None:
        # The four oracle call sites in test_dynamic_integrity_includes_mex_suite
        # pass exactly six positional arguments, and must keep working
        out = redfield_integral_serial(spin_system, Q, L0, R, stub_corrfun, recorder)
    else:
        out = redfield_integral_serial(
            spin_system, Q, L0, R, stub_corrfun, recorder, rlx_onshell=rlx_onshell, rlx_shift=rlx_shift
        )

    return recorder, out


def test_the_default_is_the_on_shell_kernel_at_zero_shift():
    """Redfield theory is the on-shell kernel at zero shift.

    The six-positional-argument form is what the oracle callers use, and
    it must give the Redfield kernel, D = B - 1i*rate*I.
    """

    recorder, _ = run()
    B, D = recorder.only

    assert D == B - 1j * RATE


def test_the_on_shell_kernel_subtracts_the_shift_from_the_rate():
    """redfield_integral_serial.m, the on-shell branch -- D=B-1i*(rate-rlx_shift)*I."""

    recorder, _ = run(rlx_onshell=True, rlx_shift=0.5)
    B, D = recorder.only

    assert D == B - 1j * (RATE - 0.5)


def test_the_off_shell_kernel_drops_the_background_liouvillian():
    """redfield_integral_serial.m, the off-shell branch -- D=-1i*(rate-rlx_shift)*I, with no B.

    The off-shell form is not a shifted version of the on-shell one: B is gone
    from D entirely, which is the whole difference between the Nakajima-Zwanzig
    resolvent kernel and the back-rotated one.
    """

    recorder, _ = run(rlx_onshell=False, rlx_shift=0.0)
    B, D = recorder.only

    assert B != 0, 'the fixture has no background Liouvillian, so dropping it proves nothing'
    assert D == -1j * RATE
    assert D != B - 1j * RATE


def test_the_off_shell_kernel_also_takes_the_shift():
    """redfield_integral_serial.m, the off-shell branch -- the shift applies to both kernel forms."""

    recorder, _ = run(rlx_onshell=False, rlx_shift=0.5)
    _, D = recorder.only

    assert D == -1j * (RATE - 0.5)


def test_the_accumulator_is_no_longer_rounded_on_every_iteration():
    """clean_up rounds the fragment R_int, not the running total R.

    Rounding the running total to a 1e-2*rlx_zero grid before every addition
    would annihilate an accumulated element below half a grid step on each
    pass. This fixture seeds R with exactly such an element; the fragment is
    zero, so anything other than the seed surviving means the accumulator was
    cleaned.
    """

    seeded = sps.csc_matrix(np.array([[SUB_GRID]]))
    _, out = run(R=seeded)

    assert scalar(out) == SUB_GRID


def test_the_report_string_is_no_longer_redfield_specific():
    """The include serves two relaxation theories, so the report does not name Redfield."""

    spin_system, Q, L0 = fixture()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    redfield_integral_serial(spin_system, Q, L0, sps.csc_matrix((1, 1)), stub_corrfun, DRecorder())

    assert 'relaxation integral evaluation done.' in sink.getvalue()
    assert 'Redfield superoperator done.' not in sink.getvalue()


# ---------------------------------------------------------------------------
# The masked block of each chemical species
#
# Six states: the unit state, which belongs to no species, two states of the
# first species and three of the second. Clean-up is disabled, so B is L0
# itself and no fragment is rounded, and every value compared is exact.
# ---------------------------------------------------------------------------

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


def masked(matrix, states):
    """MATLAB's A(~states,~states)=0 on a dense copy."""

    answer = np.array(matrix)
    answer[np.ix_(~states, ~states)] = 0
    return answer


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


class OperandRecorder:
    """A stub expmint that keeps the B, C and D it was handed and returns the identity, so that R reveals A."""

    def __init__(self):
        self.seen = []

    def __call__(self, spin_system, B, C, D, upper_limit):
        self.seen.append((B, C, D))
        return sps.identity(B.shape[0], dtype=complex, format='csc')


@pytest.mark.parametrize(('make', 'expected_type'), SPARSE_KINDS, ids=SPARSE_IDS)
def test_each_sparse_operand_is_masked_as_the_dense_assignment_masks_it(make, expected_type):
    """A(~states{s},~states{s})=0, and the same for B, C and D: values, stored elements and CSC storage.

    The references are dense copies with each species' block assigned zero,
    as the .m assigns it. The coupling matrix and the background arrive in
    the kind under test, each element stored twice at half its value where
    the kind can hold that, so that a copy which kept a duplicate, or a
    zeroed element, would store more elements than MATLAB does. The
    integral returns the identity, so R is the sum of -w*A over the two
    species, and shows A's masked values.
    """

    # Run both species through the include
    spin_system = six_state_system()
    recorder = OperandRecorder()
    R = redfield_integral_serial(
        spin_system,
        rank_one_deck(make(stored_twice(SIX_Q))),
        make(stored_twice(SIX_L0)),
        sps.csc_matrix((6, 6), dtype=complex),
        six_state_corrfun,
        recorder,
    )

    # B, C and D carry exactly the elements MATLAB's masked assignment leaves
    assert len(recorder.seen) == 2, f'the include ran the inner loop {len(recorder.seen)} times, not twice'
    for s, (B, C, D) in enumerate(recorder.seen):
        D_unmasked = SIX_L0 - 1j * SIX_RATES[s][0] * np.eye(6)
        for operand, unmasked in ((B, SIX_L0), (C, SIX_Q.conj().T), (D, D_unmasked)):
            reference = masked(unmasked, SIX_STATES[s])
            assert type(operand) is expected_type
            np.testing.assert_array_equal(operand.toarray(), reference)
            assert operand.nnz == np.count_nonzero(reference)
            assert stored_once_in_order(operand)

    # R is the sum of the two species' -w*A, each A masked by its own species
    reference = np.zeros((6, 6), dtype=complex)
    for s in range(2):
        reference = reference + (-SIX_WEIGHTS[s][0]) * masked(SIX_Q, SIX_STATES[s])
    np.testing.assert_array_equal(R.toarray(), reference)


@pytest.mark.parametrize('make', [sps.csc_matrix, sps.lil_matrix], ids=['csc', 'lil'])
def test_a_sparse_q_cell_and_background_are_not_written_into(make):
    """A=Q{n}{k,m} and B=clean_up(...,L0,...) are by-value copies in MATLAB, so the caller's Q and L0 survive.

    With clean-up disabled, clean_up hands L0 back as itself, so B is the
    caller's object. tolil() returns a LIL matrix as itself, so a LIL route
    would zero a LIL cell and a LIL background in place, and the second species
    would then build its terms from the first species' masked copies. tocsc() would
    do the same to CSC storage without its copy.
    """

    # Run both species through the include
    spin_system = six_state_system()
    Q = rank_one_deck(make(SIX_Q))
    L0 = make(SIX_L0)
    redfield_integral_serial(
        spin_system, Q, L0, sps.csc_matrix((6, 6), dtype=complex), six_state_corrfun, OperandRecorder()
    )

    # Every element of the cell and of the background is still there
    np.testing.assert_array_equal(Q[0][1][1].toarray(), SIX_Q)
    np.testing.assert_array_equal(L0.toarray(), SIX_L0)


# ---------------------------------------------------------------------------
# The cost of the masked block
#
# 2048 states: the unit state, 16 states of the first species and 2031 of the
# second. The first species' mask leaves k = 2032 states, whose complex block
# is k*k*16 = 66,064,384 B. Each operand stores 4096 elements, 64 KiB of
# values, so a masking that costs what MATLAB's sparse assignment costs fits
# many times over in a sixteenth of that block.
# ---------------------------------------------------------------------------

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


class ZeroIntegral:
    """A stub expmint that integrates to zero and notes whether B, C and D arrived sparse."""

    def __init__(self):
        self.all_sparse = []

    def __call__(self, spin_system, B, C, D, upper_limit):
        self.all_sparse.append(all(sps.issparse(operand) for operand in (B, C, D)))
        return sps.csc_matrix(B.shape, dtype=complex)


def test_the_masked_block_of_a_sparse_operand_is_never_built_dense():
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
    spin_system, Q, L0 = big_system()
    R = sps.csc_matrix((BIG_DIM, BIG_DIM), dtype=complex)
    wiped = int(np.count_nonzero(~BIG_STATES[0]))
    assert wiped == 2032
    dense_block = wiped * wiped * 16
    redfield_integral_serial(spin_system, Q, L0, R, big_corrfun, ZeroIntegral())

    # The traced call
    integral = ZeroIntegral()
    tracemalloc.start()
    try:
        redfield_integral_serial(spin_system, Q, L0, R, big_corrfun, integral)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert integral.all_sparse == [True, True], 'precondition: B, C and D reach the integral sparse, for both species'
    assert peak < dense_block / 16, f'peak {peak} B inside the include -- a dense {wiped} x {wiped} block was built'


# ---------------------------------------------------------------------------
# The end-to-end answer on a sparse coupling matrix
# ---------------------------------------------------------------------------

# Three basis states: the unit state, one belonging to species 1, one to species 2
THREE_STATES = [np.array([False, True, False]), np.array([False, False, True])]
THREE_WEIGHTS = [np.array([1.0]), np.array([0.5])]
THREE_RATES = [np.array([-2.0]), np.array([-3.0])]
THREE_Q = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
THREE_L0 = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.0, 0.5, -1.0]])

# MATLAB R2026a's redfield_integral_serial.m on a hand-built object with the fixture's tolerances,
# a dense Q{1}{2,2}=THREE_Q, L0=THREE_L0 and a corrfun handle returning the weights, rates and states above
# fmt: off
MATLAB_THREE_R = np.array([
    [ -8.1738585549530196 -  6.2884679933235246j, -16.459521492450694 -  9.1159177219419085j,
     -22.141921005509467  -  1.0024857160884602j],
    [ -0.055638433651060026 + 16.876840986149961j, -76.691664455859069 -  9.5635056365096673j,
      49.110284186782081  + 40.926131623776442j],
    [-43.902844666998298  -  0.45245278060535554j, -117.57159583917483 - 32.788949429868495j,
     -103.94850961217094  -  5.1910707601148456j],
])
# fmt: on


def three_state_corrfun(spin_system, n, k, m, p, q, extract_states=False):
    """corrfun.m's three outputs for the two species of the MATLAB object, one exponential each."""

    return THREE_WEIGHTS, THREE_RATES, THREE_STATES


@pytest.mark.parametrize('make', [sps.csc_matrix, sps.csr_matrix], ids=['csc', 'csr'])
def test_a_sparse_q_cell_gives_the_matlab_two_species_answer(make):
    """The sparse route masks A and C as MATLAB does, so the integral is MATLAB's.

    The cell is sparse, so A and C take the sparse route. clean_up turns the
    3 x 3 background dense, as it turns any non-empty matrix with a dimension
    below tols.small_matrix, so B and D take the dense one.
    """

    from spintropy.kernel.utilities.expmint import expmint

    # The include with the real integral, on a sparse cell and a sparse background
    spin_system, _, _ = fixture()
    Q = rank_one_deck(make(THREE_Q))
    R = redfield_integral_serial(
        spin_system, Q, sps.csc_matrix(THREE_L0), sps.csc_matrix((3, 3)), three_state_corrfun, expmint
    )

    R = R.toarray() if sps.issparse(R) else np.asarray(R)
    np.testing.assert_allclose(R, MATLAB_THREE_R, rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------------------
# Three species whose states overlap
#
# Seven states: the unit state, which belongs to no species, and three species
# that share states 2, 3 and 5 pairwise, so that the block where masked rows
# meet masked columns differs from the union of masked rows and columns. The
# integral is a stub returning B*C + D, so that R carries all four masked
# operands, and the reference is MATLAB's assignment on dense copies with the
# same algebra. The second species has two exponentials.
# ---------------------------------------------------------------------------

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


def product_integral(spin_system, B, C, D, upper_limit):
    """A stub expmint returning B*C + D, so that every masked operand reaches R."""

    return sps.csc_matrix(B @ C + D)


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

    # Run the three species through the include, on sparse inputs of the kind under test
    coupling, background = overlap_operands()
    spin_system = six_state_system()
    Q = rank_one_deck(make(coupling))
    L0 = make(background)
    lil_writes.clear()
    R = redfield_integral_serial(
        spin_system, Q, L0, sps.csc_matrix((7, 7), dtype=complex), overlap_corrfun, product_integral
    )

    # The answer is the dense assignment's, and nothing was written through LIL
    R = R.toarray() if sps.issparse(R) else np.asarray(R)
    np.testing.assert_allclose(R, overlap_reference(coupling, background), rtol=1e-13, atol=1e-13)
    assert lil_writes == [], f'{len(lil_writes)} element writes through LIL inside the include'
