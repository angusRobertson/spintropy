"""Tests for kernel/overloads/polyadic/prefix.py.

Target: src/spintropy/kernel/overloads/polyadic/prefix.py

`prefix.m` turns a scalar prefix into an opium of the polyadic's row count,
`opium(size(p,1),a)`, and attaches it like any other prefix. It multiplies no
core, so a polyadic whose cores are all implicit keeps both of its dimensions.
A 1x1 array is a scalar in MATLAB, dense or sparse; `np.isscalar` is false for
every array.

MATLAB R2025b, with `A` a complex 2x3 matrix and `small` the polyadic of the
one implicit core that applies it:

    pf=prefix(2i,small);  class(pf.prefix{1})          ->  opium
    pf.prefix{1}.dim, pf.prefix{1}.coeff               ->  2, 2i
    size(pf)                                           ->  [2 3]
    pf*ones(3,1)                                       ->  2i*A*ones(3,1)
    prefix(5,polyadic({{[1 2],[1 0]}}))                ->  the prefix is an opium
    prefix(opium(2,3),small)                           ->  the opium is attached as it is
    prefix(opium(5,3),small), prefix(eye(3),small)     ->  error 'matrix dimension mismatch.'
    prefix(true,small)                                 ->  error 'coeff must be a scalar.'
    size(simplify(prefix(0,small)))                    ->  [2 3], a sparse zero matrix
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.mtimes import mtimes
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.simplify import simplify
from spintropy.kernel.overloads.polyadic.size import size

EYE2 = np.eye(2)
A = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])
ONE_ELEMENT = [2.0, np.float64(2.0), np.array(2.0), np.array([2.0]), np.array([[2.0]]), sps.csr_matrix([[2.0]])]


def _small():
    """The polyadic of one implicit core, which applies the 2x3 matrix A."""
    return Polyadic([[{'action': lambda x: A @ x, 'adjoint': lambda x: A.conj().T @ x, 'dims': [2, 3]}]])


@pytest.mark.parametrize('scalar', ONE_ELEMENT, ids=lambda s: f'{type(s).__name__}{np.shape(s)}')
def test_a_scalar_becomes_an_opium_of_the_row_count(scalar):
    """`prefix(2,P)`: an opium of dimension `size(p,1)` in front, and no core touched."""
    first = np.array([[1.0, 2.0], [3.0, 4.0]])
    polyadic = Polyadic([[first, EYE2]])

    result = prefix(scalar, polyadic)

    assert len(result.prefix) == 1
    assert isinstance(result.prefix[0], Opium)
    assert result.prefix[0].dim == 4
    assert result.prefix[0].coeff == 2.0
    assert result.cores[0][0] is not polyadic.cores[0][0]
    assert np.array_equal(result.cores[0][0], first)
    assert np.array_equal(result.cores[0][1], EYE2)
    assert np.array_equal(_dense(result), 2.0 * np.kron(first, EYE2))


def test_a_scalar_before_implicit_cores_keeps_both_dimensions():
    """`prefix(2i,small)`, as MATLAB returned it: the size, the opium and the product."""
    result = prefix(2j, _small())

    assert size(result) == [2, 3]
    assert isinstance(result.prefix[0], Opium)
    assert result.prefix[0].dim == 2
    assert result.prefix[0].coeff == 2j
    assert callable(result.cores[0][0])
    np.testing.assert_allclose(mtimes(result, np.ones((3, 1))), 2j * A @ np.ones((3, 1)), rtol=1e-14, atol=0)


def test_a_matrix_prefix_after_a_scalar_one_sees_the_row_count():
    """`prefix([1 2],prefix(2i,small))*ones(3,1)` is `[1 2]*(2i*A)*ones(3,1)`, which MATLAB gave as -14+52i."""
    result = prefix(np.array([[1.0, 2.0]]), prefix(2j, _small()))

    product = mtimes(result, np.ones((3, 1)))

    assert size(result) == [1, 3]
    np.testing.assert_allclose(product, np.array([[1.0, 2.0]]) @ (2j * A) @ np.ones((3, 1)), rtol=1e-14, atol=0)
    np.testing.assert_allclose(product, [[-14.0 + 52.0j]], rtol=1e-14, atol=0)


def test_a_zero_scalar_gives_a_zero_matrix_of_the_polyadics_size():
    """`simplify(prefix(0,small))`: a 2x3 sparse zero, as in MATLAB."""
    result = simplify(prefix(0, _small()))

    assert sps.issparse(result)
    assert result.shape == (2, 3)
    assert result.nnz == 0


def test_a_complex_1x1_array_keeps_its_imaginary_part():
    """The value is taken whole."""
    result = prefix(np.array([[1.5 - 2.0j]]), Polyadic([[EYE2, EYE2]]))

    assert result.prefix[0].coeff == 1.5 - 2.0j
    assert np.array_equal(_dense(result), (1.5 - 2.0j) * np.eye(4))


@pytest.mark.parametrize('scalar', [5.0, np.array([[5.0]]), sps.csr_matrix([[5.0]])], ids=['number', 'dense', 'sparse'])
def test_a_scalar_before_a_polyadic_of_one_row_is_an_opium_too(scalar):
    """`prefix(5,polyadic({{[1 2],[1 0]}}))`: MATLAB's prefix is an opium, of dimension one."""
    result = prefix(scalar, Polyadic([[np.array([[1.0, 2.0]]), np.array([[1.0, 0.0]])]]))

    assert isinstance(result.prefix[0], Opium)
    assert result.prefix[0].dim == 1
    assert np.array_equal(result.cores[0][0], np.array([[1.0, 2.0]]))
    assert np.array_equal(_dense(result), np.array([[5.0, 0.0, 10.0, 0.0]]))


def test_an_opium_is_attached_as_it_is():
    """`prefix(opium(2,3),small)`: an opium is not a scalar, and goes through the dimension check."""
    opium = Opium(2, 3)

    result = prefix(opium, _small())

    assert result.prefix[0] is opium
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        prefix(Opium(5, 3), _small())


def test_a_conforming_matrix_stays_a_prefix():
    """Anything larger than 1x1 is attached, in front of what is there."""
    first_prefix = np.arange(8.0).reshape(2, 4)
    second_prefix = np.arange(6.0).reshape(3, 2)

    result = prefix(second_prefix, prefix(first_prefix, Polyadic([[EYE2, EYE2]])))

    assert len(result.prefix) == 2
    assert result.prefix[0] is second_prefix
    assert np.array_equal(result.prefix[1], first_prefix)


def test_a_matrix_of_the_wrong_size_is_refused():
    """`prefix(eye(2),P4)` and `prefix(eye(3),small)`, as MATLAB refused them."""
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        prefix(EYE2, Polyadic([[EYE2, EYE2]]))
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        prefix(np.eye(3), _small())


def test_a_flat_array_of_several_elements_is_refused():
    """A prefix is a matrix: a flat array longer than one element has no column count to check."""
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        prefix(np.ones(4), Polyadic([[EYE2, EYE2]]))


@pytest.mark.parametrize(
    'logical', [True, np.array([[True]]), sps.csr_matrix([[True]])], ids=['bool', 'dense', 'sparse']
)
def test_a_logical_scalar_is_refused_by_the_opium(logical):
    """`prefix(true,small)`: MATLAB's opium refuses a logical coefficient, 'coeff must be a scalar.'"""
    with pytest.raises(ValueError, match='coeff must be a scalar'):
        prefix(logical, _small())


def test_the_second_argument_must_be_a_polyadic():
    """The grumble of the `.m`."""
    with pytest.raises(ValueError, match='p must be a Polyadic'):
        prefix(2.0, EYE2)


def test_the_polyadic_is_left_unchanged():
    """MATLAB passes by value."""
    polyadic = Polyadic([[EYE2.copy(), EYE2.copy()]])

    prefix(np.array([[2.0]]), polyadic)

    assert np.array_equal(polyadic.cores[0][0], EYE2)
    assert polyadic.prefix == []


REAL_CORE = np.array([[1.0, 2.0], [3.0, 4.0]])
BLOCK = np.arange(1.0, 9.0).reshape(4, 2, order='F')

# MATLAB's `prefix(single(2),polyadic({{A1,A1}}))*B`, of class single and real, row by row
MATLAB_SINGLE_PREFIX_PRODUCT = np.array([[54.0, 126.0], [122.0, 290.0], [118.0, 286.0], [266.0, 658.0]])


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
    """`prefix(single(2),P)`, `prefix(sparse(single(2)),P)` and `prefix(single(2i),P)`, MATLAB R2025b: the opium's
    coefficient is single, and the product with a double block is single, real for a real coefficient and complex
    for a complex one."""
    result = prefix(scalar, Polyadic([[REAL_CORE, REAL_CORE]]))
    product = mtimes(result, BLOCK)

    assert isinstance(result.prefix[0], Opium)
    assert isinstance(result.prefix[0].coeff, single_type)
    assert product.dtype == single_type
    assert np.array_equal(product, (MATLAB_SINGLE_PREFIX_PRODUCT / 2) * result.prefix[0].coeff)


def test_a_double_one_element_array_gives_a_double_product():
    """`prefix(2,P)`, MATLAB R2025b: the coefficient and the product are double."""
    product = mtimes(prefix(np.array([[2.0]]), Polyadic([[REAL_CORE, REAL_CORE]])), BLOCK)

    assert product.dtype == np.float64
    assert np.array_equal(product, MATLAB_SINGLE_PREFIX_PRODUCT)


def test_a_polyadic_prefix_is_attached_as_a_copy():
    """`simplify(prefix(inner,P))`, MATLAB R2025b: the caller's `inner` keeps its two double cores, because MATLAB
    passes by value, and simplifying the product simplifies its own prefix."""
    inner = Polyadic([[EYE2.copy(), EYE2.copy()]])

    result = prefix(inner, Polyadic([[REAL_CORE, REAL_CORE]]))
    attached = result.prefix[0]
    simplified = simplify(result)

    assert attached is not inner
    assert [type(core) for core in inner.cores[0]] == [np.ndarray, np.ndarray]
    assert np.array_equal(inner.cores[0][0], EYE2) and np.array_equal(inner.cores[0][1], EYE2)
    assert np.array_equal(mtimes(simplified, BLOCK), np.kron(REAL_CORE, REAL_CORE) @ BLOCK)


def test_a_polyadic_prefix_whose_only_term_vanishes_leaves_the_callers_polyadic_whole():
    """`inner=polyadic({{zeros(2),eye(2)}}); simplify(prefix(inner,polyadic({{A1,A1}})))`, MATLAB R2025b: a 4x4
    sparse zero of class double, and `inner` still holds its one term of two double cores, of size [4 4], whose
    `full` is zeros(4).

    Simplifying the product simplifies its prefix, whose zero core kills its only term. MATLAB passes the polyadic by
    value, so the caller's `inner` keeps the term and its size."""
    inner = Polyadic([[np.zeros((2, 2)), np.eye(2)]])

    flushed = simplify(prefix(inner, Polyadic([[REAL_CORE, REAL_CORE]])))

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
def test_simplify_absorbs_a_scalar_prefix_into_the_smallest_core_in_matlabs_precision(scalar, first_core):
    """`simplify(prefix(single(2),polyadic({{A1,A2}})))` and `simplify(prefix(2,polyadic({{single(A1),A2}})))`,
    MATLAB R2025b: polyadics whose cores are single and double, and whose products with a double block are single,
    the second's `MATLAB_ABSORBED_PRODUCT`.

    `simplify.m` absorbs an opium prefix as its coefficient times the polyadic, and `mtimes.m` multiplies the first
    of the two smallest cores. MATLAB's single times double and double times single are both single, so the scaled
    core is single both times: from the number the first time, and from the core the second."""
    absorbed = simplify(prefix(scalar, Polyadic([[first_core, COMPLEX_CORE]])))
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

    # Between its prefixes
    for prefix_matrix in reversed(polyadic.prefix):
        if isinstance(prefix_matrix, Opium):
            prefix_matrix = prefix_matrix.coeff * np.eye(prefix_matrix.dim)
        matrix = (prefix_matrix.toarray() if sps.issparse(prefix_matrix) else prefix_matrix) @ matrix
    return matrix
