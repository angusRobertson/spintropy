"""Parity tests for kernel/decouple.py.

Three behaviours are pinned here.

First, `_grumble` validates every numeric ``spins`` argument, an ndarray as
well as a list. Unvalidated, ``np.array([-1])`` would silently decouple the
last spin and a float array such as ``np.array([0.0, 1.0])`` would fall into
the isotope-name branch and decouple nothing. `decouple.m` validates every
numeric ``spins`` argument (`grumble`, the last three checks) and
``dec_mask(spins)=true`` accepts a double vector, which is MATLAB's default
numeric type.

Second, MATLAB passes ``L`` and ``rho`` by value, so the sphten-liouv wipe
(``L(fp_zero_mask,:)=0; L(:,fp_zero_mask)=0;``) never touches the caller's
matrix. `decouple()` must not write into a dense ``L`` or ``rho`` either, and
``tolil()`` returns the very same object for a LIL input. The six protein
sequences keep propagating under ``L`` after taking ``L_dec`` from it.

Third, the masked rows and columns of a sparse ``L`` or ``rho`` are zeroed
without a dense block. With scipy 1.16.1, a LIL assignment of the scalar ``0``
to ``k`` whole rows of an ``n``-column matrix copies a dense ``k x n`` block
of the matrix's dtype, which for seven protein examples of the corpus is 467
GiB to 8.59 TiB (numpy's ``ArrayMemoryError``). `decouple.m`'s masked
assignment stays sparse. `decouple()` zeroes the stored elements of the masked
rows and columns of a CSC copy and drops them (``KEEP: 20e8a42e1ecbe289877ee4``
and ``KEEP: a51a584af6b1f741a9f456`` mark the two sites). The values are
right either way, so what the memory tests assert is the peak allocation
inside `decouple()`, measured with tracemalloc, and the value tests check the
result against a dense reference. One more test makes the failing call
itself, reduced to eight spins, under an address-space ceiling, where the LIL
route meets numpy's ``ArrayMemoryError``.

Ground truth is MATLAB R2026a, with only ``kernel/`` and ``kernel/utilities/``
on the path, on a hand-built object identical to `_three_spin_system` below:
no `create()`, no `basis()`. ``L(i,j)=i+100*j`` and ``rho=(1:64)'``, both
1-based. The transcript::

    A kept rows: [1 2 3 4]                       <- spins [1 2]
    A sum L: 4040  sum rho: 10
    A caller L unchanged: 1  caller rho unchanged: 1
    B name==number L: 1 rho: 1                   <- {'1H','13C'}
    C kept rows: [1 5 9 13 17 21 25 29 33 37 41 45 49 53 57 61]
    C sum L: 801536  sum rho: 496                <- spin 3
    D int32 same as double: L 1 rho 1
    E zero: spin numbers must be real positive integers.
    E minus1: spin numbers must be real positive integers.
    E 1.5: spin numbers must be real positive integers.
    E 4: the spin number specified is greater than the number of spins in the system.
    E column: if spins are specified by number, a row vector of numbers must be used.
    E true: spins parameter must either be a list of numbers or a cell array of strings.
    E logical3: spins parameter must either be a list of numbers or a cell array of strings.
    E complex: spin numbers must be real positive integers.
    E char: spins parameter must either be a list of numbers or a cell array of strings.
    E cell19F: the system does not contain the spins specified.
    E NaN: spin numbers must be real positive integers.
    E Inf: the spin number specified is greater than the number of spins in the system.
    F 1x1x2: isequal 1

and, from a second probe on the same object, one line per empty ``spins``::

    G []: returned, L unchanged 1, rho unchanged 1
    G zeros(1,0): returned, L unchanged 1, rho unchanged 1
    G zeros(3,0): returned, L unchanged 1, rho unchanged 1
    G zeros(0,3): returned, L unchanged 1, rho unchanged 1
    G '': returned, L unchanged 1, rho unchanged 1
    G {}: returned, L unchanged 1, rho unchanged 1

and, from a third probe on the same object, NaN beside a spin number and the
arrays with more than one trailing extent (``&&`` below abbreviates MATLAB's
own message, which begins ``Operands to the short-circuit AND (&&) and OR
(||) operators must be convertible to logical scalars.``)::

    H max([NaN 4]) = 4
    H [NaN 4]: the spin number specified is greater than the number of spins in the system.
    H [4 NaN]: the spin number specified is greater than the number of spins in the system.
    H [NaN 3]: spin numbers must be real positive integers.
    H 1x2x2: &&
    H 1x1x2x2: &&
    H 1x1x1x2: no error, isequal to [1 2] result 1

and, from a fourth probe on the same object, fractions past and below the last
spin and more array shapes (``reshape(...,1,2,2)`` and so on, filled
column-major)::

    K 3.5: the spin number specified is greater than the number of spins in the system.
    K [1.5 3.9]: the spin number specified is greater than the number of spins in the system.
    K 2.5: spin numbers must be real positive integers.
    K 0.5: spin numbers must be real positive integers.
    K 3.0000001: the spin number specified is greater than the number of spins in the system.
    K -Inf: spin numbers must be real positive integers.
    K 1x2x2 [1 5 1 5]: &&
    K 1x2x2 [NaN 1.5 0 2]: &&
    K 1x2x1: no error, isequal to [1 2] result 1
    K 2x1x2: if spins are specified by number, a row vector of numbers must be used.
    K 1x2x2x2: &&

Spin numbers are 0-based in `decouple()`, so MATLAB's ``[1 2]`` is ``[0, 1]`` here
and MATLAB's out-of-range ``0`` is ``-1``.

Coverage: SCOPE31-PARTIAL — this pins the three behaviours above on the
sphten-liouv branch. The zeeman-liouv and zeeman-hilb projectors are not
covered by this module.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, clean_up, decouple, hamiltonian
from spintropy.tests.lib.test_spin_system import test_spin_system

# ndarray + 1j*sparse yields an np.matrix in the code under test, so the matrix subclass is a real input here
pytestmark = pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')

# The rows of a three-spin-1/2 sphten-liouv basis, one spin per column
_ROWS = np.arange(64)
_BASIS = np.column_stack([_ROWS // 16, (_ROWS // 4) % 4, _ROWS % 4])

# MATLAB's L(i,j)=i+100*j and rho=(1:64)', with 1-based i and j
_L = (np.arange(1, 65)[:, None] + 100 * np.arange(1, 65)[None, :]).astype(float)
_RHO = np.arange(1, 65, dtype=float).reshape(64, 1)

# The MATLAB probe's answers
_KEPT_01 = list(range(4))
_KEPT_2 = list(range(0, 64, 4))
_SUM_L_01, _SUM_RHO_01 = 4040.0, 10.0
_SUM_L_2, _SUM_RHO_2 = 801536.0, 496.0

_ROW_MESSAGE = 'if spins are specified by number, a row vector of numbers must be used.'
_RANGE_MESSAGE = 'the spin number specified is greater than the number of spins in the system.'
_INTEGER_MESSAGE = 'spin numbers must be real non-negative integers.'
_TYPE_MESSAGE = 'spins parameter must either be a list of numbers or a list of strings.'
_NAME_MESSAGE = 'the system does not contain the spins specified.'


def _three_spin_system() -> dict[str, Any]:
    """The MATLAB probe's hand-built object: 1H, 13C, 15N in a full sphten-liouv basis."""
    return {
        'sys': {'output': 'hush', 'disable': []},
        'bas': {'formalism': 'sphten-liouv', 'basis': sps.csc_matrix(_BASIS)},
        'comp': {'nspins': 3, 'isotopes': ['1H', '13C', '15N'], 'mults': [2, 2, 2]},
        'tols': {'liouv_zero': 1e-10, 'small_matrix': 200, 'dense_matrix': 0.15},
    }


def _dense(a: Any) -> np.ndarray:
    """A plain ndarray view of a dense, matrix or sparse result."""
    return a.toarray() if sps.issparse(a) else np.asarray(a)


def _kept_rows(a: Any) -> list[int]:
    """Rows of a result that still carry a non-zero entry."""
    return [int(n) for n in np.flatnonzero(np.any(_dense(a) != 0, axis=1))]


@pytest.mark.parametrize(
    'spins',
    [
        [0, 1],
        [0.0, 1.0],
        np.array([0, 1]),
        np.array([0.0, 1.0]),
        np.array([0, 1], dtype=np.int32),
        np.array([[0, 1]]),
        np.array([[[0, 1]]]),
        np.reshape([0, 1], (1, 1, 1, 2)),
        np.reshape([0, 1], (1, 2, 1)),
        ['1H', '13C'],
        np.array(['1H', '13C']),
    ],
    ids=[
        'int-list',
        'float-list',
        'int-array',
        'float-array',
        'int32-array',
        'row-matrix',
        '1x1x2-array',
        '1x1x1x2-array',
        '1x2x1-array',
        'names',
        'name-array',
    ],
)
def test_spins_one_and_two_decouple_as_matlab_does(spins):
    """MATLAB `decouple(ss,L,rho,[1 2])`: rows and columns 1-4 survive, sum(L)=4040, sum(rho)=10.

    The float array is MATLAB's own default type, and the `.m` treats it as
    spin numbers; taken for isotope names, it would return L and rho
    untouched.

    A row with exactly one non-singleton extent is accepted wherever that
    extent sits: probe lines `F 1x1x2`, `H 1x1x1x2` and `K 1x2x1`.
    """
    L_dec, rho_dec = decouple(_three_spin_system(), _L.copy(), _RHO.copy(), spins)
    assert _kept_rows(L_dec) == _KEPT_01
    assert _kept_rows(_dense(L_dec).T) == _KEPT_01
    assert _kept_rows(rho_dec) == _KEPT_01
    np.testing.assert_allclose(_dense(L_dec).sum(), _SUM_L_01, rtol=1e-12, atol=0)
    np.testing.assert_allclose(_dense(rho_dec).sum(), _SUM_RHO_01, rtol=1e-12, atol=0)


@pytest.mark.parametrize('spins', [[2], np.array([2.0]), ['15N']], ids=['int-list', 'float-array', 'name'])
def test_spin_three_decouples_as_matlab_does(spins):
    """MATLAB `decouple(ss,L,rho,3)`: every fourth row survives, sum(L)=801536, sum(rho)=496."""
    L_dec, rho_dec = decouple(_three_spin_system(), _L.copy(), _RHO.copy(), spins)
    assert _kept_rows(L_dec) == _KEPT_2
    assert _kept_rows(rho_dec) == _KEPT_2
    np.testing.assert_allclose(_dense(L_dec).sum(), _SUM_L_2, rtol=1e-12, atol=0)
    np.testing.assert_allclose(_dense(rho_dec).sum(), _SUM_RHO_2, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    ('spins', 'message'),
    [
        (np.array([-1]), _INTEGER_MESSAGE),
        ([-1], _INTEGER_MESSAGE),
        (np.array([0.5]), _INTEGER_MESSAGE),
        ([1.5], _INTEGER_MESSAGE),
        (np.array([1j]), _INTEGER_MESSAGE),
        ([1j], _INTEGER_MESSAGE),
        (np.array([np.nan]), _INTEGER_MESSAGE),
        (np.array([np.nan, 3.0]), _RANGE_MESSAGE),
        (np.array([3.0, np.nan]), _RANGE_MESSAGE),
        (np.array([np.nan, 2.0]), _INTEGER_MESSAGE),
        (np.array([3]), _RANGE_MESSAGE),
        ([3], _RANGE_MESSAGE),
        (np.array([np.inf]), _RANGE_MESSAGE),
        (np.array([-np.inf]), _INTEGER_MESSAGE),
        (np.array([2.5]), _RANGE_MESSAGE),
        ([2.5], _RANGE_MESSAGE),
        (np.array([0.5, 2.9]), _RANGE_MESSAGE),
        (np.array([2.0000001]), _RANGE_MESSAGE),
        (np.array([1.5]), _INTEGER_MESSAGE),
        (np.array([[0], [1]]), _ROW_MESSAGE),
        ([True], _TYPE_MESSAGE),
        (np.array([True, False, True]), _TYPE_MESSAGE),
        ('13C', _TYPE_MESSAGE),
        (['19F'], _NAME_MESSAGE),
    ],
    ids=[
        'negative-array',
        'negative-list',
        'fraction-array',
        'fraction-list',
        'complex-array',
        'complex-list',
        'nan-array',
        'nan-then-too-large',
        'too-large-then-nan',
        'nan-then-valid',
        'too-large-array',
        'too-large-list',
        'inf-array',
        'minus-inf-array',
        'fraction-past-last-array',
        'fraction-past-last-list',
        'fraction-then-fraction-past-last',
        'just-past-last',
        'fraction-below-last',
        'column',
        'logical-list',
        'logical-array',
        'char',
        'absent-isotope',
    ],
)
def test_invalid_spins_are_refused_as_matlab_refuses_them(spins, message):
    """Each row is one MATLAB `E`, `H` or `K` line of the probes, rebased to 0-based spin numbers.

    Unvalidated, `np.array([-1])` would silently decouple the last spin (index 2),
    the logical list `[True]` every spin, and every float or logical array
    nothing.

    MATLAB's `max` omits NaN, so `[NaN 4]` and `[4 NaN]` fail the range check
    and `[NaN 3]` passes it to fail the integer check; `np.max` propagates NaN
    and would send the first two to the integer check instead.

    The range check runs before the integer check, so a fraction past the last
    spin gets the range message: MATLAB's `3.5`, `[1.5 3.9]` and `3.0000001`
    (lines `K`) are `2.5`, `[0.5, 2.9]` and `2.0000001` here. A fraction
    below the last spin, MATLAB's `2.5`, is `1.5` here and gets the
    integer message.
    """
    with pytest.raises(ValueError, match=message):
        decouple(_three_spin_system(), _L.copy(), _RHO.copy(), spins)


@pytest.mark.parametrize(
    'spins',
    [
        np.reshape([0, 1, 0, 1], (1, 2, 2), order='F'),
        np.reshape([0, 1, 0, 1], (1, 1, 2, 2), order='F'),
        np.reshape([0, 1, 0, 1, 0, 1, 0, 1], (1, 2, 2, 2), order='F'),
        np.reshape([0, 4, 0, 4], (1, 2, 2), order='F'),
        np.reshape([np.nan, 0.5, -1.0, 1.0], (1, 2, 2), order='F'),
        np.reshape([0, 1, 0, 1], (2, 1, 2), order='F'),
    ],
    ids=['1x2x2', '1x1x2x2', '1x2x2x2', '1x2x2-too-large', '1x2x2-nan-fraction-negative', '2x1x2'],
)
def test_a_row_with_more_than_one_non_singleton_extent_is_refused_as_matlab_refuses_it(spins):
    """MATLAB accepts a numeric `spins` only when `size(spins,1)==1` and `max(spins)` is a scalar.

    For a row with two or more non-singleton extents `size(spins,1)~=1` does
    not fire, `max(spins)` reduces only the first non-singleton dimension and
    leaves an array, and `&&` refuses it with MATLAB's own language error,
    whatever the values: probe lines `H 1x2x2`, `H 1x1x2x2`, `K 1x2x2x2`,
    `K 1x2x2 [1 5 1 5]` and `K 1x2x2 [NaN 1.5 0 2]`. `decouple()` refuses the same
    shapes, before the range and integer checks, with the `.m`'s row-vector
    message. `K 2x1x2` is the `.m`'s own row-vector refusal.
    """
    with pytest.raises(ValueError, match=_ROW_MESSAGE):
        decouple(_three_spin_system(), _L.copy(), _RHO.copy(), spins)


@pytest.mark.parametrize(
    'spins',
    [None, [], np.array([]), np.zeros((1, 0)), np.zeros((3, 0)), np.zeros((0, 3)), ''],
    ids=['none', 'empty-list', 'empty-array', 'zeros-1x0', 'zeros-3x0', 'zeros-0x3', 'empty-char'],
)
def test_empty_spins_of_any_shape_return_early(spins):
    """MATLAB `isempty(spins)` counts elements, so every shape here returns L and rho unchanged.

    Measured on the same object: `[]`, `zeros(1,0)`, `zeros(3,0)`, `zeros(0,3)`,
    `''` and `{}` all return with `L unchanged 1, rho unchanged 1`. The two
    shapes with a zero trailing extent have a non-zero `len`, so the empty test
    must count elements.
    """
    L_out, rho_out = decouple(_three_spin_system(), _L.copy(), _RHO.copy(), spins)
    np.testing.assert_array_equal(_dense(L_out), _L)
    np.testing.assert_array_equal(_dense(rho_out), _RHO)


@pytest.mark.parametrize(
    'make',
    [np.array, np.asmatrix, sps.lil_matrix, sps.csc_matrix],
    ids=['ndarray', 'np-matrix', 'lil', 'csc'],
)
def test_the_callers_liouvillian_is_left_untouched(make):
    """MATLAB passes L by value: `A caller L unchanged: 1`, and the result is still the decoupled one."""
    L = make(_L.copy())
    L_dec, _ = decouple(_three_spin_system(), L, None, [0, 1])
    np.testing.assert_array_equal(_dense(L), _L)
    assert _kept_rows(L_dec) == _KEPT_01
    np.testing.assert_allclose(_dense(L_dec).sum(), _SUM_L_01, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    'make',
    [np.array, np.asmatrix, sps.lil_matrix, sps.csc_matrix],
    ids=['ndarray', 'np-matrix', 'lil', 'csc'],
)
def test_the_callers_state_vector_is_left_untouched(make):
    """MATLAB passes rho by value: `caller rho unchanged: 1`, and the result is still the decoupled one."""
    rho = make(_RHO.copy())
    _, rho_dec = decouple(_three_spin_system(), None, rho, [0, 1])
    np.testing.assert_array_equal(_dense(rho), _RHO)
    assert _kept_rows(rho_dec) == _KEPT_01
    np.testing.assert_allclose(_dense(rho_dec).sum(), _SUM_RHO_01, rtol=1e-12, atol=0)


def test_a_dense_hamiltonian_from_hamiltonian_survives_decoupling():
    """The reachable path: at dimension 64 `hamiltonian()` returns a dense H, which decouple must not zero.

    This is the shape of every protein sequence that takes `L_dec` and then
    propagates under `L`, on a system small enough for `clean_up` to densify.
    """
    sys = {'magnet': 14.1, 'isotopes': ['1H', '13C', '15N']}
    inter: dict[str, Any] = {
        'zeeman': {'scalar': [1.0, 2.0, 3.0]},
        'coupling': {'scalar': [[None] * 3 for _ in range(3)]},
    }
    inter['coupling']['scalar'][0][1] = 140.0
    inter['coupling']['scalar'][1][2] = 11.0
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = assume(test_spin_system(sys, inter, bas), 'nmr')
    H, _ = hamiltonian(spin_system)
    assert not sps.issparse(H), 'precondition: this test is about the dense branch'
    H_before = np.array(H, copy=True)

    H_dec, _ = decouple(spin_system, H, None, ['13C'])

    np.testing.assert_array_equal(np.asarray(H), H_before)
    assert np.abs(_dense(H_dec) - H_before).max() > 0


# ---------------------------------------------------------------------------
# The sparse wipe stays sparse
#
# A five-spin-1/2 sphten-liouv object has 4**5 = 1024 states, both dimensions
# above tols.small_matrix, so clean_up keeps a sparse result sparse. Decoupling
# spin 0 wipes the 768 states in which it carries a non-zero tensor index.
# ---------------------------------------------------------------------------

# The rows of a five-spin-1/2 sphten-liouv basis, one spin per column
_FIVE_ROWS = np.arange(4**5)
_FIVE_BASIS = np.column_stack([(_FIVE_ROWS // 4 ** (4 - n)) % 4 for n in range(5)])

# The states that decoupling spin 0 wipes
_FIVE_WIPED = _FIVE_BASIS[:, 0] != 0


def _five_spin_system(disable: list[str]) -> dict[str, Any]:
    """A hand-built five-spin-1/2 object in a full sphten-liouv basis of 1024 states."""
    return {
        'sys': {'output': 'hush', 'disable': disable},
        'bas': {'formalism': 'sphten-liouv', 'basis': sps.csc_matrix(_FIVE_BASIS)},
        'comp': {'nspins': 5, 'isotopes': ['1H', '13C', '15N', '13C', '1H'], 'mults': [2, 2, 2, 2, 2]},
        'tols': {'liouv_zero': 1e-10, 'small_matrix': 200, 'dense_matrix': 0.15},
    }


def _sparse_stack(columns: int, per_column: int, seed: int) -> sps.csc_matrix:
    """A 1024-row complex CSC matrix with per_column stored elements in each column on average, none of them zero."""
    rng = np.random.default_rng(seed)
    rows = _FIVE_ROWS.size
    positions = rng.choice(rows * columns, size=columns * per_column, replace=False)
    row_idx, col_idx = np.divmod(positions, columns)
    values = rng.standard_normal(positions.size) + 1j * rng.standard_normal(positions.size)
    return sps.csc_matrix((values, (row_idx, col_idx)), shape=(rows, columns))


@pytest.mark.parametrize('argument', ['L', 'rho'])
def test_the_sparse_wipe_never_builds_a_dense_block(argument):
    """decouple.m's L(fp_zero_mask,:)=0 and rho(fp_zero_mask,:)=0 stay sparse, so decouple()'s wipe costs O(nnz).

    Through LIL, scipy 1.16.1 copies a dense k x n block for each masked
    assignment: 12,582,912 B here, for k = 768 wiped rows of n = 1024 columns.
    The bound is a sixteenth of that block, several times what a wipe of the
    5120 stored elements needs. The values are right either way, so the peak
    allocation inside decouple() is what is asserted.
    """

    import tracemalloc

    spin_system = _five_spin_system([])
    matrix = _sparse_stack(1024, 5, seed=20261027)
    wiped_rows = int(np.count_nonzero(_FIVE_WIPED))
    assert wiped_rows == 768
    dense_block = wiped_rows * matrix.shape[1] * 16
    L, rho = (matrix, None) if argument == 'L' else (None, matrix)

    tracemalloc.start()
    try:
        decouple(spin_system, L, rho, [0])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < dense_block / 16, f'peak {peak} B inside decouple() -- a dense {wiped_rows} x 1024 block was built'


@pytest.mark.parametrize(
    ('make', 'expected_type'),
    [
        (sps.csc_matrix, sps.csc_matrix),
        (sps.csr_matrix, sps.csc_matrix),
        (sps.coo_matrix, sps.csc_matrix),
        (sps.lil_matrix, sps.csc_matrix),
        (sps.csc_array, sps.csc_array),
        (sps.csr_array, sps.csc_array),
    ],
    ids=['csc', 'csr', 'coo', 'lil', 'csc-array', 'csr-array'],
)
def test_the_sparse_wipe_equals_the_dense_reference(make, expected_type):
    """The rows and columns MATLAB zeroes, and nothing else: values, stored pattern and CSC storage.

    The reference is the dense matrix with the masked rows and columns assigned
    zero, as decouple.m assigns them, and the Liouvillian's reference then goes
    through the same clean_up. The stored pattern is the reference's non-zero
    pattern, so no explicit zero is left behind. A sparse input of either kind
    comes back as CSC of the same kind, as it did through LIL.
    """
    spin_system = _five_spin_system([])
    L = _sparse_stack(1024, 5, seed=20261027)
    rho = _sparse_stack(64, 2, seed=1027)

    L_dec, rho_dec = decouple(spin_system, make(L), make(rho), [0])

    L_reference = L.toarray()
    L_reference[_FIVE_WIPED, :] = 0
    L_reference[:, _FIVE_WIPED] = 0
    L_reference = clean_up(spin_system, L_reference, spin_system['tols']['liouv_zero'])
    rho_reference = rho.toarray()
    rho_reference[_FIVE_WIPED, :] = 0

    assert sps.issparse(L_reference), 'precondition: clean_up keeps the reference sparse'
    assert type(L_dec) is expected_type
    assert type(rho_dec) is expected_type
    np.testing.assert_array_equal(L_dec.toarray(), L_reference.toarray())
    np.testing.assert_array_equal(rho_dec.toarray(), rho_reference)
    assert L_dec.nnz == np.count_nonzero(L_reference.toarray())
    assert rho_dec.nnz == np.count_nonzero(rho_reference)


def test_the_sparse_wipe_keeps_every_other_stored_value_bit_for_bit():
    """With clean-up disabled the wipe alone shapes L: an Inf or NaN outside the mask survives, one inside is gone.

    decouple.m's masked assignment writes zeros and nothing else. A wipe by
    multiplication with a 0/1 diagonal would turn a kept complex Inf into
    Inf + NaN*1i, and a wipe that left explicit zeros would store more elements
    than MATLAB does.
    """
    spin_system = _five_spin_system(['clean-up'])
    kept = np.flatnonzero(~_FIVE_WIPED)
    wiped = np.flatnonzero(_FIVE_WIPED)
    L = _sparse_stack(1024, 5, seed=20261027).tolil()
    L[kept[0], kept[1]] = np.inf
    L[kept[2], kept[3]] = np.nan
    L[wiped[0], kept[4]] = np.inf
    L[kept[5], wiped[1]] = np.nan
    L = L.tocsc()

    L_dec, _ = decouple(spin_system, L, None, [0])

    reference = L.toarray()
    reference[_FIVE_WIPED, :] = 0
    reference[:, _FIVE_WIPED] = 0
    assert L_dec.format == 'csc'
    np.testing.assert_array_equal(L_dec.toarray(), reference)
    assert L_dec.nnz == np.count_nonzero(reference)


def _rows_stored_once_in_order(matrix: Any) -> bool:
    """Whether every column of a CSC matrix stores each of its rows once, in increasing order."""
    return all(
        bool(np.all(np.diff(matrix.indices[matrix.indptr[n] : matrix.indptr[n + 1]]) > 0))
        for n in range(matrix.shape[1])
    )


@pytest.mark.parametrize('argument', ['L', 'rho'])
def test_the_sparse_wipe_sums_duplicate_elements_as_matlab_storage_does(argument):
    """MATLAB stores one element per position, so an input that stores a position twice comes back summed and sorted.

    scipy keeps duplicate elements until something sums them. The LIL route
    summed them on the way into LIL, and the CSC route sums them after its
    copy. With clean-up disabled nothing else does, and every kept position
    stored twice would reach the caller as two elements.
    """
    spin_system = _five_spin_system(['clean-up'])
    single = _sparse_stack(1024, 5, seed=20261027) if argument == 'L' else _sparse_stack(64, 2, seed=1027)

    # Every position stored twice, at half its value, with each column's rows in decreasing order
    columns = np.repeat(np.arange(single.shape[1]), np.diff(single.indptr))
    order = np.lexsort((-single.indices, columns))
    doubled = sps.csc_matrix(
        (np.repeat(single.data[order] / 2, 2), np.repeat(single.indices[order], 2), 2 * single.indptr),
        shape=single.shape,
    )
    assert doubled.nnz == 2 * single.nnz
    assert not _rows_stored_once_in_order(doubled)

    L, rho = (doubled, None) if argument == 'L' else (None, doubled)
    L_dec, rho_dec = decouple(spin_system, L, rho, [0])
    result = L_dec if argument == 'L' else rho_dec

    reference = single.toarray()
    reference[_FIVE_WIPED, :] = 0
    if argument == 'L':
        reference[:, _FIVE_WIPED] = 0
    assert result.format == 'csc'
    np.testing.assert_array_equal(result.toarray(), reference)
    assert result.nnz == np.count_nonzero(reference)
    assert _rows_stored_once_in_order(result)


# ---------------------------------------------------------------------------
# The corpus's failing call, reduced
#
# nmr_proteins/hcch_cosy_gb1 calls decouple(spin_system, L, None, ['13C']), where a dense
# block of its 13C states would be 467 GiB. An eight-spin object makes the call at unit-test
# size, under an address-space ceiling that makes numpy refuse a dense block the same way.
# ---------------------------------------------------------------------------

# The isotopes of the eight-spin object; decoupling '13C' wipes spins 0 and 1
_EIGHT_ISOTOPES = ['13C', '13C', '1H', '1H', '1H', '1H', '15N', '1H']

# The address space the decouple call is given above what the process already holds
_CEILING_MARGIN = 512 * 2**20


def _eight_spin_system() -> dict[str, Any]:
    """A hand-built eight-spin-1/2 object in a full sphten-liouv basis of 4**8 = 65,536 states."""
    rows = np.arange(4**8)
    basis = np.column_stack([(rows // 4 ** (7 - n)) % 4 for n in range(8)])
    return {
        'sys': {'output': 'hush', 'disable': []},
        'bas': {'formalism': 'sphten-liouv', 'basis': sps.csc_matrix(basis)},
        'comp': {'nspins': 8, 'isotopes': list(_EIGHT_ISOTOPES), 'mults': [2] * 8},
        'tols': {'liouv_zero': 1e-10, 'small_matrix': 200, 'dense_matrix': 0.15},
    }


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='the ceiling is read from procfs and set by setrlimit')
def test_the_failing_protein_call_completes_far_below_its_dense_block():
    """decouple(spin_system, L, rho, ['13C']) completes in 512 MiB more address space and wipes what MATLAB wipes.

    As in the corpus call, most states involve a 13C: 61,440 of 65,536 here,
    173,994 of 180,232 there. The LIL route's dense blocks are 61,440 x 65,536
    complex for L, 60 GiB, and 61,440 x 4,096 for the state stack, 3.75 GiB.
    Under a ceiling 512 MiB above the process's footprint numpy refuses either
    one with an ArrayMemoryError. The sparse inputs hold about 5.6 MB, and the
    call's tracemalloc peak is about 7.0 MB, so a wipe that costs what MATLAB's
    sparse assignment costs fits many times over.

    The expected result is built from the stored elements alone: every one
    whose row or column is a wiped state is gone, every other one is kept
    with its value, and nothing else is stored, as decouple.m's
    L(fp_zero_mask,:)=0; L(:,fp_zero_mask)=0; and rho(fp_zero_mask,:)=0
    leave them. The caller's L and rho are left as they were.
    """

    import resource

    spin_system = _eight_spin_system()
    n = 4**8

    # The states decouple.m wipes, sum(basis(:,dec_mask),2)~=0 with spins 0 and 1 the 13C
    basis = spin_system['bas']['basis'].toarray()
    wiped = basis[:, [0, 1]].sum(axis=1) != 0
    assert int(np.count_nonzero(wiped)) == 61440

    # A Liouvillian with four stored elements in each column, two of them reaching across the wiped boundary
    columns_L = np.repeat(np.arange(n), 4)
    rows_L = (columns_L + np.tile([0, 1, 4097, n - 5], n)) % n
    values_L = (1 + columns_L % 7) + 1j * (1 + rows_L % 5)
    L = sps.csc_matrix((values_L, (rows_L, columns_L)), shape=(n, n))
    L_data_before = L.data.copy()

    # A stack of 4096 state vectors with one stored element each
    columns_rho = np.arange(4096)
    rows_rho = (17 * columns_rho) % n
    values_rho = (1 + columns_rho % 3) - 1j * (1 + columns_rho % 2)
    rho = sps.csc_matrix((values_rho, (rows_rho, columns_rho)), shape=(n, 4096))
    rho_data_before = rho.data.copy()

    # The answer from the stored elements: those in a wiped row or column go, the others stay
    kept_L = ~wiped[rows_L] & ~wiped[columns_L]
    kept_rho = ~wiped[rows_rho]
    expected_L = sps.csc_matrix((values_L[kept_L], (rows_L[kept_L], columns_L[kept_L])), shape=(n, n))
    expected_rho = sps.csc_matrix((values_rho[kept_rho], (rows_rho[kept_rho], columns_rho[kept_rho])), shape=(n, 4096))
    assert 0 < expected_L.nnz < L.nnz
    assert 0 < expected_rho.nnz < rho.nnz

    # The ceiling: the process's address space now, read from procfs, plus the margin
    with open('/proc/self/status') as status:
        footprint = next(int(line.split()[1]) * 1024 for line in status if line.startswith('VmSize:'))
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_AS)
    ceiling = footprint + _CEILING_MARGIN
    for limit in (soft_limit, hard_limit):
        if limit != resource.RLIM_INFINITY:
            ceiling = min(ceiling, limit)

    # The decouple call under the ceiling, which is checked first and always lifted afterwards
    enforced = False
    refusal = None
    resource.setrlimit(resource.RLIMIT_AS, (ceiling, hard_limit))
    try:
        try:
            np.empty(2 * _CEILING_MARGIN, dtype=np.uint8)
        except MemoryError:
            enforced = True
        if enforced:
            try:
                L_dec, rho_dec = decouple(spin_system, L, rho, ['13C'])
            except MemoryError as error:
                refusal = str(error)
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (soft_limit, hard_limit))

    if not enforced:
        pytest.skip('this host does not enforce an address-space ceiling')
    assert refusal is None, f'decouple() was refused memory {_CEILING_MARGIN} B above the process: {refusal}'

    # What MATLAB leaves: no stored element in a wiped row of either, or in a wiped column of L
    assert type(L_dec) is sps.csc_matrix
    assert type(rho_dec) is sps.csc_matrix
    stored_L = L_dec.tocoo()
    stored_rho = rho_dec.tocoo()
    assert not np.any(wiped[stored_L.row] | wiped[stored_L.col])
    assert not np.any(wiped[stored_rho.row])

    # Every other stored element is kept with its value, and nothing else is stored
    for result, expected in ((L_dec, expected_L), (rho_dec, expected_rho)):
        assert result.nnz == expected.nnz
        assert abs(result - expected).max() <= 1e-12

    # MATLAB passes L and rho by value
    np.testing.assert_array_equal(L.data, L_data_before)
    np.testing.assert_array_equal(rho.data, rho_data_before)


# ---------------------------------------------------- a polyadic Liouvillian --
# A polyadic generator is never opened: the wipe is a diagonal projector applied from both sides, and the answer
# is still a polyadic. The reference is the same wipe on the matrix the polyadic stands for.


def _fokker_planck_polyadic(spc_dim: int, spn_dim: int, implicit: bool):
    """A rotor-like generator over spc_dim points: block-diagonal spin parts plus a spatial derivative.

    Returns the polyadic and the dense matrix it stands for. With implicit set, the derivative is applied by FFT
    and the polyadic has no matrix of its own.
    """
    from spintropy import Opium, Polyadic, fourdif

    rng = np.random.default_rng(20261126)
    spin_part = rng.normal(size=(spn_dim, spn_dim)) + 1j * rng.normal(size=(spn_dim, spn_dim))
    weights = np.diag(np.cos(np.arange(1, spc_dim + 1)))
    _, derivative_matrix = fourdif({'sys': {'enable': []}}, spc_dim, 1)
    _, derivative = fourdif({'sys': {'enable': ['polyadic'] if implicit else []}}, spc_dim, 1)
    polyadic = Polyadic([[sps.csc_matrix(weights), sps.csc_matrix(spin_part)]]) + 1j * Polyadic(
        [[derivative, Opium(spn_dim, 1)]]
    )
    dense = np.kron(weights, spin_part) + 1j * np.kron(derivative_matrix, np.eye(spn_dim))
    return polyadic, dense


def _three_spin_system_without_clean_up() -> dict[str, Any]:
    """The three-spin object with clean-up off, so that rounding each core is not rounding their product."""
    spin_system = _three_spin_system()
    spin_system['sys']['disable'] = ['clean-up']
    return spin_system


def _two_spin_zeeman_system() -> dict[str, Any]:
    """A hand-built proton and carbon in zeeman-liouv: sixteen states, two by two, clean-up off."""
    return {
        'sys': {'output': 'hush', 'disable': ['clean-up']},
        'bas': {'formalism': 'zeeman-liouv', 'basis': sps.eye(16, format='csc')},
        'comp': {'nspins': 2, 'isotopes': ['1H', '13C'], 'mults': [2, 2]},
        'tols': {'liouv_zero': 1e-10, 'small_matrix': 200, 'dense_matrix': 0.15},
    }


def _complex_columns(dimension: int) -> np.ndarray:
    ramp = np.arange(1, 2 * dimension + 1)
    return (np.sin(ramp) + 1j * np.cos(ramp)).reshape(dimension, 2, order='F')


@pytest.mark.parametrize('implicit', [False, True], ids=['numeric-cores', 'action-only'])
@pytest.mark.parametrize('spins', [['13C'], ['1H', '15N'], [2]])
def test_a_polyadic_liouvillian_is_wiped_without_being_opened(implicit, spins):
    """sphten-liouv: the decoupled polyadic acts as the decoupled matrix, and stays a polyadic."""
    from spintropy import Polyadic

    spin_system = _three_spin_system_without_clean_up()
    polyadic, dense = _fokker_planck_polyadic(5, 64, implicit)
    rho = np.tile(_RHO, (5, 1))

    L_dec, rho_dec = decouple(spin_system, polyadic, rho, spins)
    L_ref, rho_ref = decouple(spin_system, dense, rho, spins)

    assert isinstance(L_dec, Polyadic)
    assert L_dec.shape == (320, 320)
    columns = _complex_columns(320)
    reference = _dense(L_ref) @ columns
    np.testing.assert_allclose(L_dec @ columns, reference, rtol=0, atol=1e-12 * np.abs(reference).max())
    np.testing.assert_array_equal(_dense(rho_dec), _dense(rho_ref))

    # The wiped rows and columns carry nothing
    isotopes = spin_system['comp']['isotopes']
    spin_numbers = [isotopes.index(spin) if isinstance(spin, str) else spin for spin in spins]
    wiped = np.tile(np.any(_BASIS[:, spin_numbers] != 0, axis=1), 5)
    assert np.abs((L_dec @ columns)[wiped, :]).max() == 0.0
    unit_columns = np.eye(320)[:, np.flatnonzero(wiped)[:3]]
    assert np.abs(L_dec @ unit_columns).max() == 0.0


def test_an_action_only_liouvillian_still_cannot_be_opened_after_decoupling():
    """Nothing in the wipe materialises the generator: the answer keeps its function handle core."""
    polyadic, _ = _fokker_planck_polyadic(5, 64, implicit=True)
    L_dec, _ = decouple(_three_spin_system(), polyadic, None, ['13C'])
    with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
        L_dec.inflate()


def test_the_callers_polyadic_is_left_untouched():
    """MATLAB passes the polyadic by value: the caller's object acts after the call as it did before."""
    polyadic, dense = _fokker_planck_polyadic(5, 64, implicit=True)
    columns = _complex_columns(320)
    before = polyadic @ columns
    decouple(_three_spin_system(), polyadic, None, ['13C'])
    np.testing.assert_array_equal(polyadic @ columns, before)
    assert not polyadic.prefix and not polyadic.suffix


@pytest.mark.parametrize('implicit', [False, True], ids=['numeric-cores', 'action-only'])
def test_a_polyadic_liouvillian_is_projected_in_the_zeeman_basis(implicit):
    """zeeman-liouv: the projector is applied from both sides of the polyadic, as it is to a matrix."""
    from spintropy import Polyadic

    spin_system = _two_spin_zeeman_system()
    polyadic, dense = _fokker_planck_polyadic(3, 16, implicit)

    L_dec, _ = decouple(spin_system, polyadic, None, ['13C'])
    L_ref, _ = decouple(spin_system, sps.csc_matrix(dense), None, ['13C'])

    assert isinstance(L_dec, Polyadic)
    columns = _complex_columns(48)
    reference = _dense(L_ref) @ columns
    np.testing.assert_allclose(L_dec @ columns, reference, rtol=0, atol=1e-12 * np.abs(reference).max())
