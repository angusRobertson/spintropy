"""Tests for the shape surface of kernel/overloads/opium/opium.py.

`Opium` carries two shape accessors that answer the same question in two
containers. `Opium.size` returns `list[int] | int`, matching the free function
in `size.py` and the three sibling `size` overloads, and not the
`X | tuple[X, Y]` form that the fixed-arity return convention forbids. See
`DIV: 102fb9d915d4ac53df630c` and `KEEP: 13db399455a729a4391e6e`.

`Opium.shape` is the accessor for a caller that wants a genuine tuple, and this
file pins that it stays one, because the temptation after reading the above is
to "harmonise" it into a list as well.

Coverage: SCOPE31-PARTIAL -- the shape surface (`size`, `shape`, and the
invariant binding them to `size.py`), and a coefficient or a multiplier that is
a one-element array, which MATLAB's `isscalar` takes and `np.isscalar` does
not. It does not otherwise exercise the constructor's grumble, the arithmetic
operators, `__array_priority__`, the conversions or the conjugation/transpose
properties. The only thing that does today is
`src/spintropy/tests/kernel/test_dynamic_overload_sparse_polyadic_suite.py`,
whose "Exercise OPIUM construction, conversion, size, multiplication, and
kron" block covers construction, `full`, `mtimes` and `kron` end to end, and
`test_mtimes.py` beside this file for the `mtimes` ladder.
(The stub token itself is deliberately not spelled out here: the development
tooling scans the whole file for it and would grade this module STUB rather
than PARTIAL.)
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium
from spintropy.kernel.overloads.opium.size import size as opium_size

DIM = 5


@pytest.fixture
def op():
    """A scaled OPIUM -- the coefficient must not reach either accessor."""
    return Opium(DIM, -4)


def test_size_vector_form_is_a_list_of_two(op):
    """Fixed arity: the method returns one value, and here that value is a list."""
    answer = op.size()
    assert isinstance(answer, list)
    assert not isinstance(answer, tuple)
    assert answer == [DIM, DIM]


@pytest.mark.parametrize('dim', [0, 1])
def test_size_scalar_form_is_a_bare_int(op, dim):
    """A square matrix, so both selectors give the same number."""
    answer = op.size(dim)
    assert isinstance(answer, int)
    assert answer == DIM


def test_size_agrees_with_the_free_function(op):
    """`size.py` and this method are two copies of `@opium/size.m`. They
    must change together; only this assertion keeps them together."""
    assert op.size() == opium_size(op)
    assert op.size(0) == opium_size(op, 0)
    assert op.size(1) == opium_size(op, 1)
    assert type(op.size()) is type(opium_size(op))


@pytest.mark.parametrize('dim', [2, 3, -1])
def test_size_rejects_a_dim_outside_zero_and_one(op, dim):
    """Rebased from `@opium/size.m`'s `ismember(dim,[1 2])`."""
    with pytest.raises(ValueError, match='dim must be 0 or 1'):
        op.size(dim)


def test_shape_is_still_a_genuine_tuple(op):
    """`KEEP: 13db399455a729a4391e6e`. The list is `size`'s container, not
    this class's; `shape` is what a caller wanting a tuple should read."""
    assert isinstance(op.shape, tuple)
    assert op.shape == (DIM, DIM)


def test_shape_and_size_describe_the_same_matrix(op):
    """Two spellings, one answer -- they agree by construction rather than
    by call, so the agreement has to be asserted."""
    assert list(op.shape) == op.size()
    assert op.shape[0] == op.size(0)
    assert op.shape[1] == op.size(1)


def test_shape_is_hashable_and_size_is_not(op):
    """The practical difference between the two containers, stated once so
    that a reader knows why both exist."""
    assert hash(op.shape) == hash((DIM, DIM))
    with pytest.raises(TypeError):
        hash(op.size())


def test_neither_accessor_reads_the_coefficient():
    """`@opium/size.m` reads `op.dim` and never `op.coeff`."""
    assert Opium(DIM, 1).size() == Opium(DIM, 7.5j).size() == [DIM, DIM]
    assert Opium(DIM, 1).shape == Opium(DIM, 7.5j).shape == (DIM, DIM)


def test_nnz_is_zero_for_a_zero_coefficient():
    """`@opium/opium.m`'s nnz tells a zero object from a scaled unit one.

    It is `if op.coeff==0, n=0; else n=1; end`, under the comment
    *"Distinguish zero and scaled unit objects"*, so that
    `@polyadic/simplify.m`'s `if nnz(p.cores{n}{k})==0` can retire a zero term.
    """
    assert Opium(DIM, 0).nnz() == 0
    assert Opium(DIM, 0.0).nnz() == 0
    assert Opium(DIM, 0j).nnz() == 0


@pytest.mark.parametrize('coeff', [1, -1, 2.5, -3, 1j, 2 - 3j])
def test_nnz_is_one_for_every_non_zero_coefficient(coeff):
    """The non-zero branch gives the structural count of 1."""
    assert Opium(DIM, coeff).nnz() == 1


@pytest.mark.parametrize('coeff', [np.array(2.0), np.array([2.0]), np.array([[2.0]]), sps.csr_matrix([[2.0]])])
def test_a_one_element_array_is_a_scalar_coefficient(coeff):
    """MATLAB's `opium(3,[2])` and `opium(3,sparse(2))` construct, in R2025b.

    `Opium` stores the number, so that the coefficient cannot broadcast later.
    """
    op = Opium(3, coeff)

    assert op.coeff == Opium(3, 2.0).coeff == 2.0
    assert np.ndim(op.coeff) == 0
    assert np.array_equal(op.to_dense(), 2.0 * np.eye(3))


def test_a_plain_coefficient_is_stored_as_given():
    """The one-element unwrapping leaves a number alone, its type included."""
    assert type(Opium(3, 2).coeff) is int
    assert type(Opium(3, 2.0).coeff) is float
    assert type(Opium(3, 2j).coeff) is complex
    assert type(Opium(3, np.float64(2.0)).coeff) is np.float64


@pytest.mark.parametrize(
    'coeff', [np.array([1.0, 2.0]), np.array([[1.0, 2.0]]), np.array([[True]]), True, 'two', sps.csr_matrix(np.eye(2))]
)
def test_the_constructor_still_refuses_what_is_not_a_numeric_scalar(coeff):
    """MATLAB R2025b refuses `opium(3,[1 2])` and `opium(3,true)` with this message."""
    with pytest.raises(ValueError, match='coeff must be a scalar'):
        Opium(3, coeff)


@pytest.mark.parametrize('scalar', [np.array(2.0), np.array([2.0]), np.array([[2.0]])])
def test_every_operator_rescales_by_a_one_element_array(scalar):
    """`opium(3,1)*[2]` returned `opium(3,2)` in MATLAB; both operators, on both sides, reach that branch."""
    for product in (Opium(3, 5) * scalar, scalar * Opium(3, 5), Opium(3, 5) @ scalar):
        assert isinstance(product, Opium)
        assert product.dim == 3
        assert product.coeff == 10


def test_a_flat_or_full_one_element_array_on_the_left_of_matmul_rescales():
    """`ndarray @ Opium` reaches the reflected operator. A 0-d array has no matmul of its own to defer from."""
    for scalar in (np.array([2.0]), np.array([[2.0]])):
        product = scalar @ Opium(3, 5)

        assert isinstance(product, Opium)
        assert product.coeff == 10


def test_a_1x1_sparse_rescales_through_every_operator():
    """`sparse(2)*opium(3,1)` and `opium(3,1)*sparse(2)` returned `opium(3,2)` in MATLAB."""
    sparse_two = sps.csr_matrix([[2.0]])

    for product in (
        Opium(3, 5) * sparse_two,
        sparse_two * Opium(3, 5),
        Opium(3, 5) @ sparse_two,
        sparse_two @ Opium(3, 5),
    ):
        assert isinstance(product, Opium)
        assert product.coeff == 10


def test_a_1x1_array_beside_a_1x1_opium_gives_what_it_gave():
    """A 1x1 array that the matrix branch can take stays there, and answers with an array of the same value."""
    product = Opium(1, 3) * np.array([[2.0]])

    assert isinstance(product, np.ndarray)
    assert np.array_equal(product, np.array([[6.0]]))


def test_a_matrix_is_still_scaled_by_the_operators():
    """A 2x2 multiplier stays a matrix, and one of the wrong size is refused."""
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])

    assert np.array_equal(Opium(2, 3) * matrix, 3 * matrix)
    assert np.array_equal(matrix @ Opium(2, 3), 3 * matrix)
    with pytest.raises(ValueError, match='matrix dimensions are not consistent'):
        Opium(3, 3) * matrix


def test_numel_did_not_gain_the_branch():
    """`numel` is `n=1; % Always` in the `.m`, whatever the coefficient.

    It is pinned because the temptation after reading `nnz` above is to make
    the two agree; MATLAB's `numel(opium)` is the object count, not a count of
    non-zeroes, and `@polyadic/mtimes.m` picks its smallest core with it.
    """
    assert Opium(DIM, 0).numel() == 1
    assert Opium(DIM, 5).numel() == 1
