"""Contract tests for symmetry().

The permutation-table `parfor` in symmetry.m (the one under 'Compute the
permutation table') runs serially here, so there is no `parfor()` call in this
file and no serial-versus-parallel pair to compare.

The basis is densified once, ahead of that loop, rather than once per group
element. The first three tests pin that: the loop's output is compared column
by column against a loop that densifies once per element, the identity element
is checked to give the identity permutation, and symmetry()'s projector is
compared across a sparse-stored and a dense-stored basis, which is the branch
the single densification adds.

The rest covers the A1g branch, the full-irrep branch, the direct-product path,
and the promise that symmetry() does not write into the caller's basis.

The banner below headed "The coefficient matrix" lists five behaviours. The
tests after it exercise each through symmetry(), never through a copy of its
inlined arithmetic. Four of the five are pinned: a mutant of each fails at
least one test. The fifth, skipping zero characters when the coefficient
matrix is built, cannot be pinned from outside, because eliminate_zeros()
removes the explicit zeros that the skipped entries would add; a mutant that
keeps them passes every test. The expected dimensions, column positions and
column values are the MATLAB R2026a oracle's, measured by probes that ran
symmetry.m on hand-built spin systems. Every test that compares columns
with the oracle's first asserts that its basis rows are the oracle's rows in
the oracle's order, which is lexicographic. The group-theory identities
(orthonormality, completeness, invariance under every group element) are
checked independently of both implementations.

Oracle case N measures the normalisation of 1-D irrep columns, where
symmetry.m divides each column by its norm. Multiplying by the reciprocal of
the norm instead stores ten A1 entries one ulp away, and the test fails on that
form.

The last two tests pin the identical-column step: symmetry.m hands each irrep's
coefficient matrix to spunicols as a sparse matrix, and so must symmetry(),
because the dense form of that matrix is basis_dim x basis_dim. The first of
them checks the call; the second measures the memory symmetry() allocates for
two of the 18-spin fluoroisooctane example's S3 groups on twelve protons, where
one dense coefficient matrix is 128 MiB and its stored entries take a few MiB.
"""

from __future__ import annotations

import importlib
import itertools
import re
import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, perm_group, symmetry


def build_spin_system(nspins, formalism='sphten-liouv', isotope='1H'):
    """A fully equivalent set of scalar-coupled spins (protons by default), with no symmetry keys.

    Leaving `sym_group` out of the basis specification stops basis() from
    running the SALC procedure, so each test can drive symmetry() itself.

    Every spin carries the same chemical shift and every pair the same
    J-coupling, so the interactions are invariant under EVERY permutation of
    the spins and each of the declared groups below is a symmetry the system
    actually possesses. That matters because symmetry.m calls validate_sym.m,
    which refuses a declaration the interactions do not support: an
    inequivalent chain -- shifts 1.0, 1.5, 2.0, ... and couplings only between
    neighbours -- is rejected outright. None of the assertions below reads an
    interaction value: the sphten-liouv basis at approximation 'none' is
    combinatorial.
    """
    sys_spec = {'magnet': 14.1, 'isotopes': [isotope] * nspins, 'output': 'hush'}
    coupling = [[0.0] * nspins for _ in range(nspins)]
    for n in range(nspins):
        for m in range(n + 1, nspins):
            coupling[n][m] = 7.0
    inter_spec = {
        'zeeman': {'scalar': [1.0] * nspins},
        'coupling': {'scalar': coupling},
    }
    bas_spec = {'formalism': formalism, 'approximation': 'none'}
    return basis(create(sys_spec, inter_spec), bas_spec)


def direct_product(group_names):
    """The group direct product, transliterated from symmetry.m's 'Compute direct product element list' block."""
    groups = [perm_group(name) for name in group_names]
    group = {'elements': groups[0]['elements'].copy(), 'order': groups[0]['order']}
    for n in range(1, len(groups)):
        left = np.kron(group['elements'], np.ones((groups[n]['order'], 1), dtype=int))
        right = np.kron(np.ones((group['order'], 1), dtype=int), groups[n]['elements'] + group['elements'].shape[1])
        group['elements'] = np.hstack([left, right])
        group['order'] = group['order'] * groups[n]['order']
    return group


def per_element_densify_table(spin_system, spins, group):
    """The permutation-table loop with the basis densified once per group element.

    Gathers columns out of the sparse basis and calls .toarray() inside the
    loop, once per group element. This is the reference the loop that densifies
    once must reproduce exactly.
    """
    stored_basis = spin_system['bas']['basis']
    nspins = spin_system['comp']['nspins']
    table = np.zeros((stored_basis.shape[0], group['order']), dtype=int)
    for n in range(group['order']):
        group_element = np.arange(nspins, dtype=int)
        group_element[spins] = group_element[spins[group['elements'][n, :]]]
        permuted_basis = stored_basis[:, group_element]
        pb_dense = permuted_basis
        if sps.issparse(pb_dense):
            pb_dense = np.asarray(pb_dense.toarray())
        table[:, n] = np.lexsort(pb_dense[:, ::-1].T)
    return table


def hoisted_table(spin_system, spins, group):
    """The shipped loop text of symmetry.py: one densification, ahead of the loop."""
    stored_basis = spin_system['bas']['basis']
    nspins = spin_system['comp']['nspins']
    basis_dense = np.asarray(stored_basis.toarray()) if sps.issparse(stored_basis) else np.asarray(stored_basis)
    table = np.zeros((stored_basis.shape[0], group['order']), dtype=int)
    for n in range(group['order']):
        group_element = np.arange(nspins, dtype=int)
        group_element[spins] = group_element[spins[group['elements'][n, :]]]
        permuted_basis = basis_dense[:, group_element]
        table[:, n] = np.lexsort(permuted_basis[:, ::-1].T)
    return table


@pytest.fixture(scope='module')
def four_spin_system():
    """Four scalar-coupled protons, 4^4 = 256 states in sphten-liouv."""
    return build_spin_system(4)


@pytest.fixture(scope='module')
def three_spin_system():
    """Three scalar-coupled protons, 4^3 = 64 states -- the cheapest full-irrep case."""
    return build_spin_system(3)


@pytest.mark.parametrize(
    'group_names,sym_spins',
    [
        (['S2'], [[0, 1]]),
        (['S3'], [[1, 2, 3]]),
        (['S2', 'S2'], [[0, 1], [2, 3]]),
    ],
)
def test_hoisted_densify_reproduces_the_per_element_densify(four_spin_system, group_names, sym_spins):
    """The one densification ahead of the loop gives the per-element table exactly."""
    group = direct_product(group_names)
    spins = np.array([s for one_group in sym_spins for s in one_group], dtype=int)

    reference = per_element_densify_table(four_spin_system, spins, group)
    hoisted = hoisted_table(four_spin_system, spins, group)

    assert reference.shape == (four_spin_system['bas']['basis'].shape[0], group['order'])
    assert np.array_equal(reference, hoisted)


def test_permutation_table_starts_from_the_identity_element(four_spin_system):
    """perm_group's first element is the identity and the basis is already sorted."""
    group = perm_group('S3')
    spins = np.array([1, 2, 3], dtype=int)

    table = hoisted_table(four_spin_system, spins, group)

    basis_dim = four_spin_system['bas']['basis'].shape[0]
    assert np.array_equal(table[:, 0], np.arange(basis_dim))


def test_projector_is_the_same_for_a_sparse_and_a_dense_basis(four_spin_system):
    """The hoist branches on sps.issparse; both branches must agree.

    basis.m stores the sphten-liouv basis sparse, as sortrows(basis_spec), and
    the Zeeman one dense, as zeros(prod(spin_system.comp.mults),
    spin_system.comp.nspins), so both storage forms are reachable in MATLAB.
    """
    bas_spec = {'sym_group': ['S3'], 'sym_spins': [[1, 2, 3]]}

    sparse_side = dict(four_spin_system)
    sparse_side['bas'] = dict(four_spin_system['bas'])
    sparse_side['comp'] = dict(four_spin_system['comp'])
    sparse_side = symmetry(sparse_side, bas_spec)

    dense_side = dict(four_spin_system)
    dense_side['bas'] = dict(four_spin_system['bas'])
    dense_side['comp'] = dict(four_spin_system['comp'])
    dense_side['bas']['basis'] = np.asarray(four_spin_system['bas']['basis'].toarray())
    dense_side = symmetry(dense_side, bas_spec)

    assert len(sparse_side['bas']['irrep']) == len(dense_side['bas']['irrep'])
    for from_sparse, from_dense in zip(sparse_side['bas']['irrep'], dense_side['bas']['irrep']):
        assert from_sparse['dimension'] == from_dense['dimension']
        left = from_sparse['projector']
        right = from_dense['projector']
        left = left.toarray() if sps.issparse(left) else np.asarray(left)
        right = right.toarray() if sps.issparse(right) else np.asarray(right)
        assert np.array_equal(left, right)


def test_a1g_projector_columns_are_the_symmetry_orbits(four_spin_system):
    """The A1g projector is the orbit-indicator matrix of the permutation table.

    symmetry.m's A1g branch ('Prune the permutation table', then 'Populate the
    coefficient matrix' and 'Normalize the coefficient matrix') prunes the table
    to its unique sorted rows and turns each into one normalised row of the
    coefficient matrix, so the support of column n of the returned projector is
    exactly orbit n.
    """
    bas_spec = {'sym_group': ['S3'], 'sym_spins': [[1, 2, 3]]}
    spin_system = dict(four_spin_system)
    spin_system['bas'] = dict(four_spin_system['bas'])
    spin_system['comp'] = dict(four_spin_system['comp'])

    spin_system = symmetry(spin_system, bas_spec)

    reference = per_element_densify_table(four_spin_system, np.array([1, 2, 3]), perm_group('S3'))
    orbits = np.unique(np.sort(reference, axis=1), axis=0)

    irreps = spin_system['bas']['irrep']
    assert len(irreps) == 1
    projector = irreps[0]['projector'].toarray()
    assert irreps[0]['dimension'] == orbits.shape[0]
    assert projector.shape == (four_spin_system['bas']['basis'].shape[0], orbits.shape[0])

    for n in range(orbits.shape[0]):
        support = set(np.flatnonzero(projector[:, n]).tolist())
        assert support == set(orbits[n].tolist())

    # Every column carries unit norm, so the projector is an isometry
    assert np.allclose(np.sum(projector**2, axis=0), 1.0)


def test_full_irrep_dimensions_sum_to_the_basis_dimension(three_spin_system):
    """With sym_a1g_only off, the irreps partition the whole state space."""
    bas_spec = {'sym_group': ['S2'], 'sym_spins': [[0, 1]], 'sym_a1g_only': 0}
    spin_system = dict(three_spin_system)
    spin_system['bas'] = dict(three_spin_system['bas'])
    spin_system['comp'] = dict(three_spin_system['comp'])

    spin_system = symmetry(spin_system, bas_spec)

    basis_dim = three_spin_system['bas']['basis'].shape[0]
    irreps = spin_system['bas']['irrep']
    assert len(irreps) == 2
    assert sum(irrep['dimension'] for irrep in irreps) == basis_dim
    for irrep in irreps:
        columns = irrep['projector'].toarray()
        assert np.allclose(columns.T @ columns, np.eye(columns.shape[1]))


def test_direct_product_uses_the_product_of_the_group_orders(four_spin_system):
    """symmetry.m's group.order=group.order*groups{n}.order multiplies the orders; S2 x S2 gives four elements."""
    bas_spec = {'sym_group': ['S2', 'S2'], 'sym_spins': [[0, 1], [2, 3]]}
    spin_system = dict(four_spin_system)
    spin_system['bas'] = dict(four_spin_system['bas'])
    spin_system['comp'] = dict(four_spin_system['comp'])

    spin_system = symmetry(spin_system, bas_spec)

    group = direct_product(['S2', 'S2'])
    assert group['order'] == 4
    reference = per_element_densify_table(four_spin_system, np.array([0, 1, 2, 3]), group)
    orbits = np.unique(np.sort(reference, axis=1), axis=0)
    assert spin_system['bas']['irrep'][0]['dimension'] == orbits.shape[0]


def test_symmetry_does_not_write_into_the_stored_basis(four_spin_system):
    """The hoist takes a copy; the caller's basis object must come back untouched."""
    stored_basis = four_spin_system['bas']['basis']
    before_data = stored_basis.data.copy()
    before_indices = stored_basis.indices.copy()
    before_indptr = stored_basis.indptr.copy()

    spin_system = dict(four_spin_system)
    spin_system['bas'] = dict(four_spin_system['bas'])
    spin_system['comp'] = dict(four_spin_system['comp'])
    symmetry(spin_system, {'sym_group': ['S3'], 'sym_spins': [[1, 2, 3]]})

    assert four_spin_system['bas']['basis'] is stored_basis
    assert np.array_equal(stored_basis.data, before_data)
    assert np.array_equal(stored_basis.indices, before_indices)
    assert np.array_equal(stored_basis.indptr, before_indptr)


# ---------------------------------------------------------------------------
# The coefficient matrix: no zero characters, the column signs fixed in one vectorised step, the overlap graph
# thresholded at tols.liouv_zero, single-vector subspaces normalised directly, and the refusals of non-integer
# spin labels and of groups that cross a chemical substance boundary
# ---------------------------------------------------------------------------

# The value MATLAB R2026a stores for +-4/norm([4 -4]) in oracle cases C and D
HALF_ROOT_TWO = 0.7071067811865475

# The values MATLAB R2026a stores for [1 -2 1]/norm([1 -2 1]) in oracle case I
ONE_OVER_ROOT_SIX = 0.4082482904638631
TWO_OVER_ROOT_SIX = 0.8164965809277261

# Oracle case C: (column, row of +, row of -) of the three single-vector subspaces of the S4 standard irrep
S4_HILBERT_SINGLE_VECTORS = ((3, 6, 9), (4, 5, 10), (5, 3, 12))

# Oracle case D: the same for the 256-state sphten-liouv basis, eighteen of them
S4_SPHTEN_SINGLE_VECTORS = (
    (3, 190, 235),
    (4, 187, 238),
    (5, 175, 250),
    (12, 125, 215),
    (19, 119, 221),
    (29, 105, 150),
    (30, 102, 153),
    (31, 95, 245),
    (38, 90, 165),
    (48, 60, 195),
    (61, 51, 204),
    (71, 40, 130),
    (78, 34, 136),
    (103, 20, 65),
    (104, 17, 68),
    (105, 15, 240),
    (118, 10, 160),
    (125, 5, 80),
)

# Oracle case I: the six columns of the E irrep, each one (rows, values)
S3_THRESHOLD_COLUMNS = (
    ((3, 5, 6), (ONE_OVER_ROOT_SIX, -TWO_OVER_ROOT_SIX, ONE_OVER_ROOT_SIX)),
    ((3, 5, 6), (ONE_OVER_ROOT_SIX, ONE_OVER_ROOT_SIX, -TWO_OVER_ROOT_SIX)),
    ((3, 5, 6), (TWO_OVER_ROOT_SIX, -ONE_OVER_ROOT_SIX, -ONE_OVER_ROOT_SIX)),
    ((1, 2, 4), (ONE_OVER_ROOT_SIX, -TWO_OVER_ROOT_SIX, ONE_OVER_ROOT_SIX)),
    ((1, 2, 4), (ONE_OVER_ROOT_SIX, ONE_OVER_ROOT_SIX, -TWO_OVER_ROOT_SIX)),
    ((1, 2, 4), (TWO_OVER_ROOT_SIX, -ONE_OVER_ROOT_SIX, -ONE_OVER_ROOT_SIX)),
)

# The values MATLAB R2026a stores for [2 -6 2 2]/norm([2 -6 2 2]) in oracle case L, by true division
ONE_OVER_ROOT_TWELVE = 0.2886751345948129
ROOT_THREE_OVER_TWO = 0.8660254037844387

# Oracle case L: the eleven columns of the S4 standard irrep, every one a single-vector subspace, each (rows, values)
S4_THRESHOLD_COLUMNS = (
    ((7, 11, 13, 14), (ONE_OVER_ROOT_TWELVE, -ROOT_THREE_OVER_TWO, ONE_OVER_ROOT_TWELVE, ONE_OVER_ROOT_TWELVE)),
    ((7, 11, 13, 14), (ONE_OVER_ROOT_TWELVE, ONE_OVER_ROOT_TWELVE, -ROOT_THREE_OVER_TWO, ONE_OVER_ROOT_TWELVE)),
    ((7, 11, 13, 14), (ONE_OVER_ROOT_TWELVE, ONE_OVER_ROOT_TWELVE, ONE_OVER_ROOT_TWELVE, -ROOT_THREE_OVER_TWO)),
    ((7, 11, 13, 14), (ROOT_THREE_OVER_TWO, -ONE_OVER_ROOT_TWELVE, -ONE_OVER_ROOT_TWELVE, -ONE_OVER_ROOT_TWELVE)),
    ((6, 9), (HALF_ROOT_TWO, -HALF_ROOT_TWO)),
    ((5, 10), (HALF_ROOT_TWO, -HALF_ROOT_TWO)),
    ((3, 12), (HALF_ROOT_TWO, -HALF_ROOT_TWO)),
    ((1, 2, 4, 8), (ONE_OVER_ROOT_TWELVE, -ROOT_THREE_OVER_TWO, ONE_OVER_ROOT_TWELVE, ONE_OVER_ROOT_TWELVE)),
    ((1, 2, 4, 8), (ONE_OVER_ROOT_TWELVE, ONE_OVER_ROOT_TWELVE, -ROOT_THREE_OVER_TWO, ONE_OVER_ROOT_TWELVE)),
    ((1, 2, 4, 8), (ONE_OVER_ROOT_TWELVE, ONE_OVER_ROOT_TWELVE, ONE_OVER_ROOT_TWELVE, -ROOT_THREE_OVER_TWO)),
    ((1, 2, 4, 8), (ROOT_THREE_OVER_TWO, -ONE_OVER_ROOT_TWELVE, -ONE_OVER_ROOT_TWELVE, -ONE_OVER_ROOT_TWELVE)),
)

# The projection m of each spin-1/2 sphten-liouv index l*l+l-m: T(0,0), T(1,+1), T(1,0), T(1,-1)
SPIN_HALF_PROJECTIONS = np.array([0, 1, 0, -1])

# Oracle case M: (column, row of +, row of -) of the six single-vector subspaces of the S4 standard irrep
S4_PROJECTION_SINGLE_VECTORS = ((0, 19, 24), (1, 18, 25), (2, 14, 26), (12, 2, 6), (13, 1, 7), (14, 0, 10))

# The values MATLAB R2026a stores in the S5 A1 columns of oracle case N, by true division
ONE_OVER_ROOT_FIVE = 0.4472135954999579
ONE_OVER_ROOT_TEN = 0.31622776601683794

# Oracle case N: the six columns of the A1 irrep, each one (rows, value on every one of those rows)
S5_A1_COLUMNS = (
    ((31,), 1.0),
    ((15, 23, 27, 29, 30), ONE_OVER_ROOT_FIVE),
    ((7, 11, 13, 14, 19, 21, 22, 25, 26, 28), ONE_OVER_ROOT_TEN),
    ((3, 5, 6, 9, 10, 12, 17, 18, 20, 24), ONE_OVER_ROOT_TEN),
    ((1, 2, 4, 8, 16), ONE_OVER_ROOT_FIVE),
    ((0,), 1.0),
)

INCORRECT_LABELS = "incorrect spin labels in bas['sym_spins']."
SAME_SPIN_TWICE = "same spin is listed in multiple symmetry groups in bas['sym_spins']."
CROSSES_SUBSTANCES = "a symmetry group in bas['sym_spins'] crosses chemical substance boundaries."


def fresh_copy(spin_system):
    """A copy whose sys, bas, comp and tols dicts can be written without touching the fixture."""
    copy = dict(spin_system)
    for key in ('sys', 'bas', 'comp', 'tols'):
        copy[key] = dict(spin_system[key])
    return copy


def dense_projectors(spin_system):
    """The irrep projectors as dense arrays, in the order symmetry() stored them."""
    projectors = []
    for irrep in spin_system['bas']['irrep']:
        projector = irrep['projector']
        projectors.append(projector.toarray() if sps.issparse(projector) else np.asarray(projector))
    return projectors


def assert_basis_rows_are_the_oracle_rows(spin_system, levels, nspins):
    """The stored basis is the oracle's: every level combination, in lexicographic order.

    The MATLAB oracle built its bases by hand, and they are exactly
    itertools.product order. Column positions below are only meaningful on
    those rows, so this is asserted before any column is compared.
    """
    stored = spin_system['bas']['basis']
    rows = stored.toarray() if sps.issparse(stored) else np.asarray(stored)
    assert np.array_equal(rows, np.array(list(itertools.product(levels, repeat=nspins))))


def expected_pair_column(basis_dim, plus_row, minus_row):
    """A single-vector subspace of the S4 standard irrep, as MATLAB stores it."""
    column = np.zeros(basis_dim)
    column[plus_row] = HALF_ROOT_TWO
    column[minus_row] = -HALF_ROOT_TWO
    return column


@pytest.fixture(scope='module')
def four_proton_hilbert():
    """Four scalar-coupled protons, 2^4 = 16 states in zeeman-hilb -- oracle case C."""
    return build_spin_system(4, 'zeeman-hilb')


@pytest.fixture(scope='module')
def three_proton_hilbert():
    """Three scalar-coupled protons, 2^3 = 8 states in zeeman-hilb -- oracle case I."""
    return build_spin_system(3, 'zeeman-hilb')


@pytest.fixture(scope='module')
def s3_hilbert_result(three_proton_hilbert):
    """symmetry() on oracle case B: S3 over all three spins, every irrep, stock tolerances."""
    return symmetry(fresh_copy(three_proton_hilbert), {'sym_group': ['S3'], 'sym_spins': [[0, 1, 2]]})


@pytest.fixture(scope='module')
def s4_hilbert_result(four_proton_hilbert):
    """symmetry() on oracle case C: S4 over all four spins, every irrep."""
    return symmetry(fresh_copy(four_proton_hilbert), {'sym_group': ['S4'], 'sym_spins': [[0, 1, 2, 3]]})


@pytest.fixture(scope='module')
def s4_sphten_result(four_spin_system):
    """symmetry() on oracle case D: S4 over all four spins, sphten-liouv, sym_a1g_only off."""
    bas_spec = {'sym_group': ['S4'], 'sym_spins': [[0, 1, 2, 3]], 'sym_a1g_only': False}
    return symmetry(fresh_copy(four_spin_system), bas_spec)


def test_s3_hilbert_irrep_dimensions_are_the_oracle_dimensions(s3_hilbert_result):
    """Oracle case B keeps A1 = 4 and E = 4, at stock tolerances.

    Each E orbit gives three columns 2e_k - e_k' - e_k''; after the sign fix
    they overlap by +3, +3 and -3, so each orbit is one subspace and orth()
    leaves two orthonormal columns per orbit. This is the multi-vector path at
    stock tolerances, where no single-vector subspace occurs.
    """
    assert [irrep['dimension'] for irrep in s3_hilbert_result['bas']['irrep']] == [4, 4]


def test_s4_hilbert_irrep_dimensions_are_the_oracle_dimensions(s4_hilbert_result):
    """Oracle case C keeps A1 = 5, E = 2 and the standard irrep = 9.

    The standard irrep is where the coefficient matrix carries coset sums that
    cancel to exactly zero above a surviving entry of the same column. MATLAB's
    sparse() never stores such a zero; scipy keeps it, and a sign taken from it
    would zero the column and lose states from this count.
    """
    assert [irrep['dimension'] for irrep in s4_hilbert_result['bas']['irrep']] == [5, 2, 9]


def test_s4_hilbert_single_vector_subspaces_are_normalised_without_orth(s4_hilbert_result):
    """The three single-vector subspaces are v/norm(v): unquantised, first non-zero positive.

    Through orth() and clean_up() they would store 0.7071067812 -- 1.3e-11
    away from the value asserted here.
    """
    assert_basis_rows_are_the_oracle_rows(s4_hilbert_result, range(1, 3), 4)
    standard = dense_projectors(s4_hilbert_result)[2]

    for column, plus_row, minus_row in S4_HILBERT_SINGLE_VECTORS:
        assert np.array_equal(standard[:, column], expected_pair_column(16, plus_row, minus_row))


def test_s4_sphten_irrep_dimensions_are_the_oracle_dimensions(s4_sphten_result):
    """Oracle case D, the symmetry_1 configuration without its electrons."""
    assert [irrep['dimension'] for irrep in s4_sphten_result['bas']['irrep']] == [35, 1, 40, 45, 135]


def test_s4_sphten_single_vector_subspaces_are_the_oracle_columns(s4_sphten_result):
    """All eighteen single-vector columns of oracle case D, at the oracle's positions, bit for bit."""
    assert_basis_rows_are_the_oracle_rows(s4_sphten_result, range(0, 4), 4)
    standard = dense_projectors(s4_sphten_result)[4]

    for column, plus_row, minus_row in S4_SPHTEN_SINGLE_VECTORS:
        assert np.array_equal(standard[:, column], expected_pair_column(256, plus_row, minus_row))


def permutation_matrices(spin_system, spins, group):
    """One sparse permutation matrix per group element, from the restated permutation table."""
    table = hoisted_table(spin_system, spins, group)
    basis_dim = table.shape[0]
    return [
        sps.csc_matrix((np.ones(basis_dim), (table[:, n], np.arange(basis_dim))), shape=(basis_dim, basis_dim))
        for n in range(group['order'])
    ]


@pytest.mark.parametrize('case', ['s3_hilbert', 's4_hilbert', 's4_sphten'])
def test_full_irrep_projectors_satisfy_the_group_theory_identities(case, request):
    """Orthonormal columns, mutually orthogonal irreps, completeness, and isotypic invariance.

    None of these reads the SALC algorithm: they hold for any correct set of
    projectors into the irreps of the declared group, whichever rotation orth()
    picked inside a multi-vector subspace.
    """
    source_name, result_name, group_name, spins = {
        's3_hilbert': ('three_proton_hilbert', 's3_hilbert_result', 'S3', [0, 1, 2]),
        's4_hilbert': ('four_proton_hilbert', 's4_hilbert_result', 'S4', [0, 1, 2, 3]),
        's4_sphten': ('four_spin_system', 's4_sphten_result', 'S4', [0, 1, 2, 3]),
    }[case]
    source = request.getfixturevalue(source_name)
    result = request.getfixturevalue(result_name)
    projectors = dense_projectors(result)
    basis_dim = projectors[0].shape[0]

    # Each projector has orthonormal columns and is orthogonal to the others
    for m, left in enumerate(projectors):
        for n, right in enumerate(projectors):
            expected = np.eye(left.shape[1]) if m == n else np.zeros((left.shape[1], right.shape[1]))
            assert np.allclose(left.T @ right, expected, rtol=0.0, atol=1e-9)

    # Together they resolve the identity
    completeness = sum(projector @ projector.T for projector in projectors)
    assert np.allclose(completeness, np.eye(basis_dim), rtol=0.0, atol=1e-9)

    # Every group element leaves every isotypic projector invariant
    group = perm_group(group_name)
    for element in permutation_matrices(source, np.array(spins), group):
        permutation = element.toarray()
        for projector in projectors:
            isotypic = projector @ projector.T
            assert np.allclose(permutation @ isotypic @ permutation.T, isotypic, rtol=0.0, atol=1e-9)


def test_a_user_liouv_zero_is_the_overlap_threshold(three_proton_hilbert):
    """Oracle case I: liouv_zero=3 with clean-up disabled splits the S3 E irrep into six single vectors.

    With clean_up() disabled the E columns stay integer, 2e_k - e_k' - e_k'',
    with Gram off-diagonals of magnitude 3. The overlap graph is thresholded
    strictly above tols['liouv_zero'], so at 3.0 every column is its own
    subspace and goes through the single-vector normalisation: six columns,
    not orthogonal to one another. An exact-zero threshold or a '>='
    threshold merges them, orth() runs, and E keeps four. A threshold on the
    signed overlap is not caught here -- each orbit stays connected through its
    +3 overlaps -- and oracle case J below is the test that catches it.
    """
    spin_system = fresh_copy(three_proton_hilbert)
    spin_system['tols']['liouv_zero'] = 3.0
    spin_system['sys']['disable'] = ['clean-up']
    assert_basis_rows_are_the_oracle_rows(spin_system, range(1, 3), 3)

    spin_system = symmetry(spin_system, {'sym_group': ['S3'], 'sym_spins': [[0, 1, 2]]})

    assert [irrep['dimension'] for irrep in spin_system['bas']['irrep']] == [4, 6]
    irrep_e = dense_projectors(spin_system)[1]
    for column, (rows, values) in enumerate(S3_THRESHOLD_COLUMNS):
        expected = np.zeros(8)
        expected[list(rows)] = values
        assert np.array_equal(irrep_e[:, column], expected)

    # Nothing orthogonalised them: columns from one orbit overlap by 1/2 in magnitude, as MATLAB's do
    gram = np.abs(irrep_e.T @ irrep_e)
    orbit_block = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    expected_gram = np.block([[orbit_block, np.zeros((3, 3))], [np.zeros((3, 3)), orbit_block]])
    assert np.allclose(gram, expected_gram, rtol=0.0, atol=1e-15)


def test_a_threshold_between_overlap_magnitudes_reads_the_absolute_overlap():
    """Oracle case J: four 14N spins, S4, liouv_zero=11.5 with clean-up disabled.

    Here some subspaces are held together only by overlaps below -11.5, so the
    absolute value in the overlap threshold is observable: MATLAB keeps 18 and
    54 states in the two 3-dimensional irreps, and a threshold on the signed
    overlap splits more single vectors out and gives 62 in the last one.
    """
    spin_system = fresh_copy(build_spin_system(4, 'zeeman-hilb', isotope='14N'))
    spin_system['tols']['liouv_zero'] = 11.5
    spin_system['sys']['disable'] = ['clean-up']

    spin_system = symmetry(spin_system, {'sym_group': ['S4'], 'sym_spins': [[0, 1, 2, 3]]})

    assert [irrep['dimension'] for irrep in spin_system['bas']['irrep']] == [15, 12, 18, 54]


def test_single_vector_subspaces_are_divided_by_their_norm_as_matlab_divides(four_proton_hilbert):
    """Oracle case L: four protons, S4, liouv_zero=23.5 with clean-up disabled.

    Every column of the standard irrep is its own subspace here, and eight of
    them carry the values 2, 2, 2 and 6 up to sign. MATLAB divides each stored
    value by the norm and stores 6/sqrt(48) as 0.8660254037844387. scipy's
    `vector / norm` multiplies by the reciprocal instead and stores
    0.8660254037844388, one ulp away, so this is where the two forms part.
    """
    spin_system = fresh_copy(four_proton_hilbert)
    spin_system['tols']['liouv_zero'] = 23.5
    spin_system['sys']['disable'] = ['clean-up']
    assert_basis_rows_are_the_oracle_rows(spin_system, range(1, 3), 4)

    spin_system = symmetry(spin_system, {'sym_group': ['S4'], 'sym_spins': [[0, 1, 2, 3]]})

    assert [irrep['dimension'] for irrep in spin_system['bas']['irrep']] == [5, 2, 11]
    expected = np.zeros((16, len(S4_THRESHOLD_COLUMNS)))
    for column, (rows, values) in enumerate(S4_THRESHOLD_COLUMNS):
        expected[list(rows), column] = values
    assert np.array_equal(dense_projectors(spin_system)[2], expected)


def test_a_single_vector_with_a_non_zero_first_entry_is_not_orthogonalised(four_spin_system):
    """Oracle case M: four protons, S4, sphten-liouv, on the 28 states whose total projection is 2.

    Row 0 of this basis is [0, 0, 1, 1], which S4 does not fix, so the last
    single-vector subspace of the standard irrep has its first non-zero in row
    0. There orth() and v/norm(v) part: MATLAB's orth() gives
    0.7071067811865472 in that row and scipy's gives the same, while the oracle
    stores 0.7071067811865475. The rows are selected by hand from the complete
    basis, as the MATLAB probe selected them; basis() is not asked to filter.
    """
    assert_basis_rows_are_the_oracle_rows(four_spin_system, range(0, 4), 4)
    complete = four_spin_system['bas']['basis'].toarray()
    kept = complete[SPIN_HALF_PROJECTIONS[complete.astype(int)].sum(axis=1) == 2]
    assert kept.shape == (28, 4)
    assert kept[0].tolist() == [0, 0, 1, 1]

    spin_system = fresh_copy(four_spin_system)
    spin_system['bas']['basis'] = sps.csc_matrix(kept)
    bas_spec = {'sym_group': ['S4'], 'sym_spins': [[0, 1, 2, 3]], 'sym_a1g_only': False}
    spin_system = symmetry(spin_system, bas_spec)

    assert [irrep['dimension'] for irrep in spin_system['bas']['irrep']] == [4, 6, 3, 15]
    standard = dense_projectors(spin_system)[3]
    for column, plus_row, minus_row in S4_PROJECTION_SINGLE_VECTORS:
        assert np.array_equal(standard[:, column], expected_pair_column(28, plus_row, minus_row))


def test_one_dimensional_irrep_columns_are_divided_by_their_norms_as_matlab_divides():
    """Oracle case N: five protons, S5, zeeman-hilb, stock tolerances.

    The A1 irrep keeps six columns. Two of them carry one value on five rows,
    and symmetry.m's coeff_matrix./sqrt(sum(coeff_matrix.^2,1)) stores it as
    0.4472135954999579. Multiplying by the reciprocal of the column norm
    stores 0.447213595499958 instead, one ulp away, so this is where the two
    forms part in the 1-D branch, and the final assertion fails on those ten
    entries under the reciprocal form.
    """
    spin_system = build_spin_system(5, 'zeeman-hilb')
    assert_basis_rows_are_the_oracle_rows(spin_system, range(1, 3), 5)

    spin_system = symmetry(spin_system, {'sym_group': ['S5'], 'sym_spins': [[0, 1, 2, 3, 4]]})

    assert [irrep['dimension'] for irrep in spin_system['bas']['irrep']] == [6, 16, 10]
    expected = np.zeros((32, len(S5_A1_COLUMNS)))
    for column, (rows, value) in enumerate(S5_A1_COLUMNS):
        expected[list(rows), column] = value
    assert np.array_equal(dense_projectors(spin_system)[0], expected)


def grumble_system(nspins, parts):
    """The smallest spin_system symmetry() reads when sys['disable'] holds 'symmetry'."""
    return {'sys': {'output': 'hush', 'disable': ['symmetry']}, 'comp': {'nspins': nspins}, 'chem': {'parts': parts}}


def raises_exactly(message):
    """pytest.raises for a ValueError whose message is exactly `message`."""
    return pytest.raises(ValueError, match=r'\A' + re.escape(message) + r'\Z')


@pytest.mark.parametrize(
    'nspins,parts,sym_group,sym_spins,message',
    [
        pytest.param(3, [[0, 1, 2]], ['S2'], [[0, 1.5]], INCORRECT_LABELS, id='G01_non_integer_label'),
        pytest.param(3, [[0, 1, 2]], ['S2'], [[0, np.nan]], INCORRECT_LABELS, id='G02_nan_label'),
        pytest.param(3, [[0, 1, 2]], ['S3'], [[0, 0, 1]], CROSSES_SUBSTANCES, id='G04_duplicate_label_one_part'),
        pytest.param(4, [[0, 1], [2, 3]], ['S2'], [[1, 2]], CROSSES_SUBSTANCES, id='G05_crosses_two_parts'),
        pytest.param(
            3, [[0], [1, 2]], ['S2', 'S2'], [[0, 1], [1, 2]], SAME_SPIN_TWICE, id='G07_intersection_before_parts'
        ),
        pytest.param(
            5,
            [[0], [1, 2, 3, 4]],
            ['S2', 'S2'],
            [[0, 1], [2, 3.5]],
            CROSSES_SUBSTANCES,
            id='G08_parts_m1_before_sense_m2',
        ),
        pytest.param(
            6, [[0, 1], [2, 3], [4, 5]], ['S3'], [[2, 3, 4]], CROSSES_SUBSTANCES, id='G11_three_parts_group_spans_two'
        ),
        pytest.param(3, [[0, 1, 2]], ['S2'], [[-1, 0]], INCORRECT_LABELS, id='G12_label_below_zero'),
        pytest.param(4, [[0, 1], [2, 3]], ['S2'], [[1, 2.5]], INCORRECT_LABELS, id='G13_sense_before_parts_same_m'),
        pytest.param(3, [[0, 1, 2]], ['S2'], [[0, np.inf]], INCORRECT_LABELS, id='G15_inf_label'),
        pytest.param(3, [[0, 1, 2]], ['S2'], [[1, 1]], CROSSES_SUBSTANCES, id='G16_duplicate_label_two_spins'),
    ],
)
def test_grumble_refusals_match_the_oracle_messages_and_order(nspins, parts, sym_group, sym_spins, message):
    """The 0-based translation of the grumble oracle's refusals, with MATLAB's message for each.

    Order per group m, as symmetry.m has it: label sense, then intersection with
    every other group, then every chemical substance part; then the next m.
    A repeated label raises the substance message, because numel counts the
    repeat and intersect does not.
    """
    with raises_exactly(message):
        symmetry(grumble_system(nspins, parts), {'sym_group': sym_group, 'sym_spins': sym_spins})


@pytest.mark.parametrize(
    'nspins,parts,sym_spins',
    [
        pytest.param(3, [[0, 1, 2]], [[0, 1.0]], id='G03_whole_double_label'),
        pytest.param(4, [[2, 3], [0, 1]], [[0, 1]], id='G06_inside_second_part'),
        pytest.param(3, [], [[0, 1]], id='G09_empty_parts'),
        pytest.param(4, [[0, 1, 2, 3]], [[1, 2]], id='G14_strictly_inside_larger_part'),
    ],
)
def test_grumble_acceptances_match_the_oracle(nspins, parts, sym_spins):
    """The oracle accepted these; symmetry() must return, with its disable switch honoured."""
    spin_system = symmetry(grumble_system(nspins, parts), {'sym_group': ['S2'], 'sym_spins': sym_spins})

    assert spin_system['comp']['sym_group'] == []


def test_a_symmetry_declaration_needs_the_chem_field():
    """Oracle G10: MATLAB raises 'Unrecognized field name "chem".'; the dict counterpart is a KeyError."""
    spin_system = grumble_system(3, [[0, 1, 2]])
    del spin_system['chem']

    with pytest.raises(KeyError, match='chem'):
        symmetry(spin_system, {'sym_group': ['S2'], 'sym_spins': [[0, 1]]})


def test_no_symmetry_declaration_does_not_read_the_chem_field():
    """The parts check sits inside the sym_group branch, so a system with no chem field is untouched."""
    spin_system = grumble_system(3, [[0, 1, 2]])
    del spin_system['chem']

    spin_system = symmetry(spin_system, {})

    assert spin_system['comp']['sym_group'] == []


# ---------------------------------------------------------------------------
# Identical columns
#
# symmetry.m removes them with spunicols(sparse(coeff_matrix)) for every irrep,
# and never forms the dense basis_dim x basis_dim coefficient matrix.
# ---------------------------------------------------------------------------


def test_identical_columns_are_removed_by_spunicols_on_the_sparse_matrix(four_proton_hilbert, monkeypatch):
    """symmetry.m removes identical columns with spunicols(sparse(coeff_matrix)), once per irrep.

    Each irrep's coefficient matrix is basis_dim x basis_dim, so a dense copy
    of it is out of reach for a large spin system: 512 GiB at 2^18 states. The
    step must therefore hand spunicols the sparse matrix, for every irrep of
    the group, including an irrep whose columns were all removed as zero.
    """
    symmetry_module = importlib.import_module('spintropy.kernel.utilities.symmetry')
    real_spunicols = symmetry_module.spunicols
    arguments = []

    def recording_spunicols(matrix):
        arguments.append(matrix)
        return real_spunicols(matrix)

    monkeypatch.setattr(symmetry_module, 'spunicols', recording_spunicols)
    result = symmetry(fresh_copy(four_proton_hilbert), {'sym_group': ['S4'], 'sym_spins': [[0, 1, 2, 3]]})

    basis_dim = four_proton_hilbert['bas']['basis'].shape[0]
    assert len(arguments) == perm_group('S4')['n_irreps']
    for matrix in arguments:
        assert sps.issparse(matrix)
        assert matrix.dtype == np.float64
        assert matrix.shape[0] == basis_dim
    assert min(matrix.shape[1] for matrix in arguments) == 0
    assert [irrep['dimension'] for irrep in result['bas']['irrep']] == [5, 2, 9]


def traced_peak_bytes(function):
    """Run function() and return its result and the peak memory tracemalloc traced during the call.

    numpy reports every array it allocates to tracemalloc, so the peak covers
    each dense array made inside the call, however briefly it lived. Tracing
    that was already on, under -X tracemalloc say, is left on.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        result = function()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return result, peak - before


def test_two_s3_groups_on_twelve_protons_never_allocate_a_dense_coefficient_matrix():
    """symmetry() stays below half of one dense coefficient matrix, whose stored entries are under 3 percent of it.

    The 18-spin example declares S3 x S3 x S3 in zeeman-hilb, so each irrep's
    coefficient matrix has 2^18 columns, 512 GiB dense. Two of those S3 groups
    on twelve protons give 4096 states: the dense matrix is 128 MiB, and with
    at most 36 stored entries per column (the group order) the sparse one is a
    few MiB. The bound is half of one dense matrix, so a single dense copy of a
    coefficient matrix, as removing identical columns through np.unique made,
    fails it. A positive control first shows that the measurement sees such a
    copy when one is made.
    """
    spin_system = build_spin_system(12, 'zeeman-hilb')
    basis_dim = spin_system['bas']['basis'].shape[0]
    dense_bytes = basis_dim * basis_dim * np.dtype(np.float64).itemsize
    assert basis_dim == 4096

    # The measurement sees a dense basis_dim x basis_dim matrix when one is made
    _, control_peak = traced_peak_bytes(lambda: sps.identity(basis_dim, format='csc').toarray())
    assert control_peak >= dense_bytes

    # symmetry() itself never makes one
    bas_spec = {'sym_group': ['S3', 'S3'], 'sym_spins': [[0, 1, 2], [3, 4, 5]]}
    result, symmetry_peak = traced_peak_bytes(lambda: symmetry(spin_system, bas_spec))
    assert symmetry_peak < dense_bytes / 2

    # Each S3 splits its three spins' eight states into A1 (the four quartet states), A2 (none) and E (two
    # doublets, four states), so the four irreps with no A2 factor hold 4 x 4 x 2^6 = 1024 states each and
    # the five with one are removed
    assert [irrep['dimension'] for irrep in result['bas']['irrep']] == [1024, 1024, 1024, 1024]


def _irrep_dimension_lines(monkeypatch, nspins, bas_spec):
    """Run symmetry() on nspins equivalent protons and return the 'dimensions of the irreps' reports."""
    symmetry_module = importlib.import_module('spintropy.kernel.utilities.symmetry')
    lines: list[str] = []
    monkeypatch.setattr(symmetry_module, 'report', lambda _spin_system, message: lines.append(message))
    symmetry(build_spin_system(nspins), bas_spec)
    return [line for line in lines if line.startswith('dimensions of the irreps')]


def test_the_irrep_dimensions_are_padded_as_num2str_pads_them(monkeypatch):
    """S3 has irreps of dimension 1, 1 and 2; num2str on that integer row puts two blanks between the columns."""
    lines = _irrep_dimension_lines(monkeypatch, 3, {'sym_group': ['S3'], 'sym_spins': [[0, 1, 2]], 'sym_a1g_only': 0})
    assert lines == ['dimensions of the irreps 1  1  2']


def test_the_direct_product_dimensions_are_padded_the_same_way(monkeypatch):
    """The direct-product branch prints through the same num2str."""
    lines = _irrep_dimension_lines(
        monkeypatch, 4, {'sym_group': ['S2', 'S2'], 'sym_spins': [[0, 1], [2, 3]], 'sym_a1g_only': 0}
    )
    assert lines == ['dimensions of the irreps 1  1  1  1']
