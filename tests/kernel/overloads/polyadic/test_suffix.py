"""Tests for kernel/overloads/polyadic/suffix.py.

Target: src/spintropy/kernel/overloads/polyadic/suffix.py

`suffix.m` turns a scalar suffix into an opium of the polyadic's column count,
`opium(size(p,2),a)`, and attaches it like any other suffix. It multiplies no
core, so a polyadic whose cores are all implicit keeps both of its dimensions.
A 1x1 array is a scalar in MATLAB, dense or sparse; `np.isscalar` is false for
every array.

MATLAB R2025b, with `A` a complex 2x3 matrix and `small` the polyadic of the
one implicit core that applies it:

    sf=suffix(small,2i);  class(sf.suffix{1})          ->  opium
    sf.suffix{1}.dim                                   ->  3
    size(sf)                                           ->  [2 3]
    sf*ones(3,1)                                       ->  2i*A*ones(3,1)
    suffix(small,eye(2))                               ->  error 'matrix dimension mismatch.'
    full(suffix(polyadic({{[1 2;3 4]}}),opium(2,3)))   ->  3*[1 2;3 4]
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.full import full
from spintropy.kernel.overloads.polyadic.mtimes import mtimes
from spintropy.kernel.overloads.polyadic.simplify import simplify
from spintropy.kernel.overloads.polyadic.size import size
from spintropy.kernel.overloads.polyadic.suffix import suffix

EYE2 = np.eye(2)
A = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])
ONE_ELEMENT = [2.0, np.float64(2.0), np.array(2.0), np.array([2.0]), np.array([[2.0]]), sps.csr_matrix([[2.0]])]


def _small():
    """The polyadic of one implicit core, which applies the 2x3 matrix A."""
    return Polyadic([[{'action': lambda x: A @ x, 'adjoint': lambda x: A.conj().T @ x, 'dims': [2, 3]}]])


@pytest.mark.parametrize('scalar', ONE_ELEMENT, ids=lambda s: f'{type(s).__name__}{np.shape(s)}')
def test_a_scalar_becomes_an_opium_of_the_column_count(scalar):
    """`suffix(P,2)`: an opium of dimension `size(p,2)` behind, and no core touched."""
    last = np.array([[1.0, 2.0], [3.0, 4.0]])
    polyadic = Polyadic([[EYE2, last]])

    result = suffix(polyadic, scalar)

    assert len(result.suffix) == 1
    assert isinstance(result.suffix[0], Opium)
    assert result.suffix[0].dim == 4
    assert result.suffix[0].coeff == 2.0
    assert np.array_equal(result.cores[0][0], EYE2)
    assert np.array_equal(result.cores[0][1], last)
    assert np.array_equal(_dense(result), 2.0 * np.kron(EYE2, last))


def test_a_scalar_after_implicit_cores_keeps_both_dimensions():
    """`suffix(small,2i)`, as MATLAB returned it: the size, the opium and the product."""
    result = suffix(_small(), 2j)

    assert size(result) == [2, 3]
    assert isinstance(result.suffix[0], Opium)
    assert result.suffix[0].dim == 3
    assert result.suffix[0].coeff == 2j
    assert callable(result.cores[0][0])
    np.testing.assert_allclose(mtimes(result, np.ones((3, 1))), 2j * A @ np.ones((3, 1)), rtol=1e-14, atol=0)


def test_a_zero_scalar_gives_a_zero_matrix_of_the_polyadics_size():
    """`simplify(suffix(small,0))`: a 2x3 sparse zero."""
    result = simplify(suffix(_small(), 0))

    assert sps.issparse(result)
    assert result.shape == (2, 3)
    assert result.nnz == 0


def test_a_complex_1x1_array_keeps_its_imaginary_part():
    """The value is taken whole."""
    result = suffix(Polyadic([[EYE2, EYE2]]), np.array([[1.5 - 2.0j]]))

    assert result.suffix[0].coeff == 1.5 - 2.0j
    assert np.array_equal(_dense(result), (1.5 - 2.0j) * np.eye(4))


@pytest.mark.parametrize('scalar', [5.0, np.array(5.0), np.array([[5.0]]), sps.csr_matrix([[5.0]])])
def test_a_scalar_after_a_polyadic_of_one_column_is_an_opium_too(scalar):
    """The opium has dimension one, and the cores stay as they were."""
    result = suffix(Polyadic([[np.array([[1.0], [2.0]]), np.array([[1.0], [0.0]])]]), scalar)

    assert isinstance(result.suffix[0], Opium)
    assert result.suffix[0].dim == 1
    assert np.array_equal(result.cores[0][1], np.array([[1.0], [0.0]]))
    assert np.array_equal(_dense(result), np.array([[5.0], [0.0], [10.0], [0.0]]))


def test_an_opium_is_attached_as_it_is():
    """`suffix(P,opium(2,3))`: an opium is not a scalar, and goes through the dimension check."""
    opium = Opium(2, 3)
    core = np.array([[1.0, 2.0], [3.0, 4.0]])

    result = suffix(Polyadic([[core]]), opium)

    assert result.suffix[0] is opium
    assert np.array_equal(full(result), 3 * core)
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        suffix(_small(), Opium(5, 3))


def test_a_conforming_matrix_stays_a_suffix():
    """Anything larger than 1x1 is attached, behind what is there."""
    first_suffix = np.arange(8.0).reshape(4, 2)
    second_suffix = np.arange(6.0).reshape(2, 3)

    result = suffix(suffix(Polyadic([[EYE2, EYE2]]), first_suffix), second_suffix)

    assert len(result.suffix) == 2
    assert np.array_equal(result.suffix[0], first_suffix)
    assert result.suffix[1] is second_suffix


def test_a_matrix_of_the_wrong_size_is_refused():
    """`suffix(P4,eye(2))` and `suffix(small,eye(2))`, as MATLAB refused them."""
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        suffix(Polyadic([[EYE2, EYE2]]), EYE2)
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        suffix(_small(), EYE2)


def test_a_flat_array_of_several_elements_is_refused():
    """A suffix is a matrix: a flat array longer than one element is neither a column nor a row."""
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        suffix(Polyadic([[EYE2, EYE2]]), np.ones(4))


@pytest.mark.parametrize(
    'logical', [True, np.array([[True]]), sps.csr_matrix([[True]])], ids=['bool', 'dense', 'sparse']
)
def test_a_logical_scalar_is_refused_by_the_opium(logical):
    """MATLAB's opium refuses a logical coefficient, 'coeff must be a scalar.'"""
    with pytest.raises(ValueError, match='coeff must be a scalar'):
        suffix(_small(), logical)


def test_the_first_argument_must_be_a_polyadic():
    """The grumble of the `.m`."""
    with pytest.raises(ValueError, match='p must be a Polyadic'):
        suffix(EYE2, 2.0)


def test_the_polyadic_is_left_unchanged():
    """MATLAB passes by value."""
    polyadic = Polyadic([[EYE2.copy(), EYE2.copy()]])

    suffix(polyadic, np.array([[2.0]]))

    assert np.array_equal(polyadic.cores[0][1], EYE2)
    assert polyadic.suffix == []


REAL_CORE = np.array([[1.0, 2.0], [3.0, 4.0]])
BLOCK = np.arange(1.0, 9.0).reshape(4, 2, order='F')


@pytest.mark.parametrize(
    ('scalar', 'single_type'),
    [
        (np.array([[2.0]], dtype=np.float32), np.float32),
        (sps.csr_matrix(np.array([[2.0]], dtype=np.float32)), np.float32),
        (np.array(2.0, dtype=np.float32), np.float32),
        (np.float32(2.0), np.float32),
        (np.array([[2.0j]], dtype=np.complex64), np.complex64),
    ],
    ids=['1x1', 'sparse 1x1', '0-d', 'number', 'complex 1x1'],
)
def test_a_single_scalar_gives_an_opium_of_single_coefficient(scalar, single_type):
    """`suffix(P,single(2))`, `suffix(P,sparse(single(2)))` and `suffix(P,single(2i))`, MATLAB R2025b: the opium's
    coefficient is single, and the product with a double block is single, real for a real coefficient and complex
    for a complex one."""
    result = suffix(Polyadic([[REAL_CORE, REAL_CORE]]), scalar)
    product = mtimes(result, BLOCK)

    assert isinstance(result.suffix[0], Opium)
    assert isinstance(result.suffix[0].coeff, single_type)
    assert product.dtype == single_type
    assert np.array_equal(product, result.suffix[0].coeff * (np.kron(REAL_CORE, REAL_CORE) @ BLOCK))


def test_a_polyadic_suffix_is_attached_as_a_copy():
    """`simplify(suffix(P,inner))`, MATLAB R2025b: the caller's `inner` keeps its two double cores, because MATLAB
    passes by value, and simplifying the product simplifies its own suffix."""
    inner = Polyadic([[EYE2.copy(), EYE2.copy()]])

    result = suffix(Polyadic([[REAL_CORE, REAL_CORE]]), inner)
    attached = result.suffix[0]
    simplified = simplify(result)

    assert attached is not inner
    assert [type(core) for core in inner.cores[0]] == [np.ndarray, np.ndarray]
    assert np.array_equal(inner.cores[0][0], EYE2) and np.array_equal(inner.cores[0][1], EYE2)
    assert np.array_equal(mtimes(simplified, BLOCK), np.kron(REAL_CORE, REAL_CORE) @ BLOCK)


def test_a_polyadic_suffix_whose_only_term_vanishes_leaves_the_callers_polyadic_whole():
    """`inner=polyadic({{zeros(2),eye(2)}}); simplify(suffix(polyadic({{A1,A1}}),inner))`, MATLAB R2025b: a 4x4
    sparse zero of class double, and `inner` still holds its one term of two cores, of size [4 4].

    Simplifying the product simplifies its suffix, whose zero core kills its only term. MATLAB passes the polyadic by
    value, so the caller's `inner` keeps the term and its size."""
    inner = Polyadic([[np.zeros((2, 2)), np.eye(2)]])

    flushed = simplify(suffix(Polyadic([[REAL_CORE, REAL_CORE]]), inner))

    assert sps.issparse(flushed) and flushed.shape == (4, 4) and flushed.dtype == np.float64
    assert flushed.count_nonzero() == 0
    assert len(inner.cores) == 1
    assert [type(core) for core in inner.cores[0]] == [np.ndarray, np.ndarray]
    assert size(inner) == [4, 4]
    assert np.array_equal(_dense(inner), np.zeros((4, 4)))


COMPLEX_CORE = np.array([[0.0, 1.0j], [-1.0j, 2.0]])

# MATLAB's `simplify(prefix(2,polyadic({{single(A1),A2}})))*B`, of class single, row by row: 2*kron(A1,A2)*B
MATLAB_ABSORBED_PRODUCT = np.array([[0, 0], [40, 88], [0, 0], [88, 200]]) + 1j * np.array(
    [[20, 44], [-14, -38], [44, 100], [-30, -86]]
)


@pytest.mark.parametrize(
    ('scalar', 'first_core'),
    [
        (np.array([[2.0]], dtype=np.float32), REAL_CORE),
        (np.array([[2.0]]), REAL_CORE.astype(np.float32)),
        (np.float64(2.0), REAL_CORE.astype(np.float32)),
    ],
    ids=['single 1x1 beside double cores', 'double 1x1 beside a single core', 'double number beside a single core'],
)
def test_simplify_absorbs_a_scalar_suffix_into_the_smallest_core_in_matlabs_precision(scalar, first_core):
    """`simplify(suffix(polyadic({{A1,A2}}),single(2)))` and `simplify(suffix(polyadic({{single(A1),A2}}),2))`,
    MATLAB R2025b: polyadics whose cores are single and double. A scalar commutes with every matrix, so the product
    with a double block is the prefix form's, `MATLAB_ABSORBED_PRODUCT`, and single as a single core makes it.

    `simplify.m` absorbs an opium suffix as its coefficient times the polyadic, and `mtimes.m` multiplies the first
    of the two smallest cores. MATLAB's single times double and double times single are both single, so the scaled
    core is single both times: from the number the first time, and from the core the second."""
    absorbed = simplify(suffix(Polyadic([[first_core, COMPLEX_CORE]]), scalar))
    product = mtimes(absorbed, BLOCK)

    assert isinstance(absorbed, Polyadic) and absorbed.prefix == [] and absorbed.suffix == []
    assert [core.dtype for core in absorbed.cores[0]] == [np.float32, np.complex128]
    assert np.array_equal(absorbed.cores[0][0], 2 * REAL_CORE) and np.array_equal(absorbed.cores[0][1], COMPLEX_CORE)
    assert product.dtype == np.complex64
    assert np.array_equal(product, MATLAB_ABSORBED_PRODUCT)
    assert np.array_equal(MATLAB_ABSORBED_PRODUCT, 2 * np.kron(REAL_CORE, COMPLEX_CORE) @ BLOCK)


def _dense(polyadic):
    """The matrix a polyadic stands for, opened with NumPy alone."""

    # A sum of Kronecker products
    matrix = 0
    for term in polyadic.cores:
        kron_product = term[0]
        for core in term[1:]:
            kron_product = np.kron(kron_product, core)
        matrix = matrix + kron_product

    # Before its suffixes
    for suffix_matrix in polyadic.suffix:
        if isinstance(suffix_matrix, Opium):
            suffix_matrix = suffix_matrix.coeff * np.eye(suffix_matrix.dim)
        matrix = matrix @ (suffix_matrix.toarray() if sps.issparse(suffix_matrix) else suffix_matrix)
    return matrix
