"""Tests for kernel/overloads/polyadic/simplify.py.

Target: src/spintropy/kernel/overloads/polyadic/simplify.py

The file under test is the four-branch affix sweep of `@polyadic/simplify.m`:
per affix, recurse into a nested polyadic, flush a zero, **drop a unit**,
absorb an opium, absorb a scalar -- in that order, and the order is the whole
point.

**`iseye` is a dispatched name.** `@opium/opium.m` defines `iseye(op)` in the
class's own methods block, returning `op.coeff==1`, so MATLAB's
`iseye(p.prefix{n})` on an opium never reaches `kernel/utilities/iseye.m`. The
flat `spintropy.iseye` raises `ValueError: M must be numeric.` for an `Opium`,
and a `_check_iseye` that called it and turned the error into `False` would
send a unit opium past the drop-unit branch into absorb-opium, which **returns
immediately**.

**The returned value is the same either way.** `mtimes(1, p)` re-enters
`simplify`, and so does MATLAB's -- the scalar branch of `@polyadic/mtimes.m`
ends `C=simplify(B); return`. The absorbed coefficient is 1, so the longer
route converges on the same answer, and a value-based test would be vacuous.

So the test below pins the branch rather than the value: under the `.m`'s
order a unit opium affix is dropped in place and must never reach `mtimes`.

That test of the drop-unit order was not compared against MATLAB. The tests that
quote a MATLAB answer say so in their docstrings.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.simplify import simplify
from spintropy.kernel.overloads.polyadic.mtimes import mtimes

CORE = np.array([[1.0, 2.0], [3.0, 4.0]])


def _polyadic(prefix=None, suffix=None):
    """A one-core polyadic carrying the requested affixes."""

    p = Polyadic([[CORE]])
    p.prefix = list(prefix or [])
    p.suffix = list(suffix or [])
    return p


def _dense(obj):
    """Whatever simplify returned, as a dense array."""

    return obj.toarray() if sps.issparse(obj) else np.asarray(obj)


# --------------------------------------------------------------------------
# Drop unit affixes, and the opium dispatch
# --------------------------------------------------------------------------


def _mtimes_calls(monkeypatch):
    """Count entries into mtimes, which is the branch the .m must not take."""
    import spintropy.kernel.overloads.polyadic.mtimes as mtimes_mod

    calls = []
    original = mtimes_mod.mtimes

    def counting(a, b):
        calls.append((type(a).__name__, type(b).__name__))
        return original(a, b)

    monkeypatch.setattr(mtimes_mod, 'mtimes', counting)
    return calls


def test_a_unit_opium_prefix_is_dropped_rather_than_absorbed(monkeypatch):
    """The branch-order test: drop-unit must win over absorb-opium.

    The value coincides under both orders because absorb-opium re-simplifies,
    so what is asserted is the route: `iseye` is true for coeff 1, the slot is
    nulled in place, and `mtimes` is never reached.
    """

    calls = _mtimes_calls(monkeypatch)
    out = simplify(_polyadic(prefix=[Opium(2, 1), np.eye(2)]))

    assert calls == []
    assert not isinstance(out, Polyadic)
    assert np.allclose(_dense(out), CORE)


def test_a_unit_opium_suffix_is_dropped_rather_than_absorbed(monkeypatch):
    calls = _mtimes_calls(monkeypatch)
    out = simplify(_polyadic(suffix=[Opium(2, 1), np.eye(2)]))

    assert calls == []
    assert not isinstance(out, Polyadic)
    assert np.allclose(_dense(out), CORE)


def test_a_non_unit_opium_prefix_is_still_absorbed(monkeypatch):
    """`iseye` is false for coeff != 1, so absorb-opium is reached."""

    calls = _mtimes_calls(monkeypatch)
    out = simplify(_polyadic(prefix=[Opium(2, 3)]))

    assert calls != []
    assert np.allclose(_dense(out), 3.0 * CORE)


def test_a_plain_identity_prefix_is_dropped():
    """A plain identity matrix takes the flat `iseye` path and is dropped."""

    out = simplify(_polyadic(prefix=[np.eye(2)]))
    assert np.allclose(_dense(out), CORE)


# --------------------------------------------------------------------------
# A zero affix flushes the whole polyadic
# --------------------------------------------------------------------------


def test_a_zero_prefix_flushes_to_an_all_zero_sparse_matrix():
    out = simplify(_polyadic(prefix=[np.zeros((2, 2))]))

    assert sps.issparse(out)
    assert out.nnz == 0
    assert out.shape == (2, 2)


def test_a_zero_opium_prefix_flushes_too():
    """`nnz(opium)` is checked before `iseye`, so coeff 0 flushes."""

    out = simplify(_polyadic(prefix=[Opium(2, 0)]))

    assert sps.issparse(out)
    assert out.nnz == 0


# --------------------------------------------------------------------------
# Absorb scalar affixes
# --------------------------------------------------------------------------


def test_a_scalar_prefix_is_absorbed_into_the_coefficient():
    out = simplify(_polyadic(prefix=[2.0]))
    assert np.allclose(_dense(out), 2.0 * CORE)


# --------------------------------------------------------------------------
# Unit cores become opia, and adjacent opia kron up
# --------------------------------------------------------------------------


def test_a_unit_core_becomes_an_opium_and_adjacent_opia_merge():
    """`~isa(...,'opium')&&iseye(...)` guards against an endless rewrite."""

    p = Polyadic([[np.eye(2), np.eye(3), CORE]])
    out = simplify(p)

    assert isinstance(out, Polyadic)
    cores = out.cores[0]
    assert len(cores) == 2
    assert isinstance(cores[0], Opium)
    assert cores[0].dim == 6
    assert cores[0].coeff == 1


@pytest.mark.parametrize(
    'unit',
    [1, 1.0, 1 + 0j, np.array([[1.0]])],
    ids=['int', 'float', 'complex', 'one by one'],
)
def test_a_unit_scalar_core_merges_into_the_opium_beside_it(unit):
    """MATLAB's iseye takes a scalar: simplify(polyadic({{1,eye(2)}})) returned opium(2,1) in R2025b."""

    out = simplify(Polyadic([[unit, np.eye(2)]]))

    assert isinstance(out, Opium)
    assert out.dim == 2
    assert out.coeff == 1


@pytest.mark.parametrize(
    'unit',
    [np.float64(1.0), np.int64(1), np.array(1.0)],
    ids=['numpy float', 'numpy int', 'zero-dimensional'],
)
def test_a_numpy_unit_scalar_in_a_later_term_becomes_an_opium(unit):
    """The size comes from the first term, so a scalar with no extent can sit in a later one, as plus puts it there."""

    p = Polyadic([[CORE]])
    p.cores.append([unit])
    out = simplify(p)

    assert isinstance(out.cores[1][0], Opium)
    assert out.cores[1][0].dim == 1
    assert out.cores[1][0].coeff == 1


def test_a_logical_scalar_is_not_taken_for_a_unit():
    """iseye's grumble asks isnumeric, and true is logical, so a numpy bool stays the core it was."""

    p = Polyadic([[CORE]])
    p.cores.append([np.True_])
    out = simplify(p)

    assert out.cores[1][0] == np.True_


def test_a_scalar_core_that_is_not_unit_stays_a_core():
    """iseye(2) is false, so only the unit scalar takes the branch."""

    out = simplify(Polyadic([[2.0, CORE]]))

    assert isinstance(out, Polyadic)
    assert out.cores[0][0] == 2.0


@pytest.mark.parametrize(
    'unit',
    [1.0, np.float64(1.0), np.int64(1), np.array(1.0)],
    ids=['float', 'numpy float', 'numpy int', 'zero-dimensional'],
)
def test_a_unit_scalar_prefix_is_dropped_in_place(monkeypatch, unit):
    """iseye comes before the scalar absorption, so the prefix never reaches mtimes."""

    calls = _mtimes_calls(monkeypatch)
    out = simplify(_polyadic(prefix=[np.eye(2), unit]))

    assert calls == []
    assert np.allclose(_dense(out), CORE)


def test_a_zero_opium_core_kills_its_term():
    """R2025b: simplify(polyadic({{opium(2,0),[1 2;3 4]}})) is a 4x4 all-zero sparse matrix."""

    out = simplify(Polyadic([[Opium(2, 0), CORE]]))

    assert sps.issparse(out)
    assert out.shape == (4, 4)
    assert out.nnz == 0


def test_a_lone_zero_opium_core_is_a_sparse_zero():
    """R2025b: simplify(polyadic({{opium(3,0)}})) is a 3x3 all-zero sparse matrix, not the opium."""

    out = simplify(Polyadic([[Opium(3, 0)]]))

    assert sps.issparse(out)
    assert out.shape == (3, 3)
    assert out.nnz == 0


def test_a_zero_opium_core_leaves_the_other_term():
    """Only the term that holds it dies."""

    out = simplify(Polyadic([[Opium(2, 0), CORE], [np.eye(2), CORE]]))

    assert isinstance(out, Polyadic)
    assert len(out.cores) == 1
    assert np.allclose(out.full(), np.kron(np.eye(2), CORE))


@pytest.mark.parametrize('affix', ['prefix', 'suffix'])
def test_a_zero_opium_affix_flushes_without_reaching_mtimes(monkeypatch, affix):
    """nnz(opium) is the class method, so a zero coefficient flushes before absorption is tried."""

    calls = _mtimes_calls(monkeypatch)
    out = simplify(_polyadic(**{affix: [Opium(2, 0)]}))

    assert calls == []
    assert sps.issparse(out)
    assert out.nnz == 0


def test_an_opium_with_a_nonzero_coefficient_stays_counted():
    """A scaled unit core keeps its coefficient, and the polyadic stays a polyadic."""

    out = simplify(Polyadic([[Opium(2, 3.0), CORE]]))

    assert isinstance(out, Polyadic)
    assert np.allclose(out.full(), 3.0 * np.kron(np.eye(2), CORE))


def test_a_unit_scalar_between_two_opia_lets_them_merge():
    """By the .m: 1 becomes opium(1,1), and kron(opium(2,3),opium(1,1),opium(3,1)) is opium(6,3), which is 3 I6."""

    out = simplify(Polyadic([[Opium(2, 3.0), 1, Opium(3, 1)]]))

    assert isinstance(out, Opium)
    assert out.dim == 6
    assert out.coeff == 3.0


def test_a_term_with_a_zero_opium_leaves_only_the_other_terms_opium():
    """By the .m: the zero core kills its term, and the one core left is matricised."""

    out = simplify(Polyadic([[Opium(2, 0)], [Opium(2, 2.0)]]))

    assert isinstance(out, Opium)
    assert out.dim == 2
    assert out.coeff == 2.0


@pytest.mark.parametrize(
    ('cores', 'dense'),
    [
        ([[1, CORE]], CORE),
        ([[CORE, 1.0, CORE]], np.kron(CORE, CORE)),
        ([[Opium(2, 0), CORE], [CORE, Opium(2, 2.0)]], np.kron(CORE, 2.0 * np.eye(2))),
        ([[Opium(2, 0), CORE], [Opium(2, 0), np.eye(2)]], np.zeros((4, 4))),
    ],
    ids=['unit first', 'unit between', 'one term dies', 'all terms die'],
)
def test_the_matrix_represented_does_not_change(cores, dense):
    """Whatever form simplify takes, the sum of Kronecker products it stands for is what went in."""

    out = simplify(Polyadic(cores))
    represented = out.full() if isinstance(out, (Polyadic, Opium)) else _dense(out)
    np.testing.assert_allclose(_dense(represented), dense, rtol=1e-14, atol=1e-14)


def test_a_sparse_core_scaled_to_zero_kills_its_term():
    """`simplify(polyadic({{sparse(A1)*0,reshape(1:9,3,3)}}))`, MATLAB R2025b: a 6x6 sparse zero of class double.

    MATLAB's sparse matrices store no zeros, and SciPy keeps the entries a zero scales, so a core is zero when it
    has no non-zero element, whatever it stores.
    """
    zeroed = sps.csc_matrix(CORE) * 0

    out = simplify(Polyadic([[zeroed, np.arange(1.0, 10.0).reshape(3, 3, order='F')]]))

    assert zeroed.nnz == 4
    assert sps.issparse(out)
    assert out.shape == (6, 6) and out.dtype == np.float64
    assert out.count_nonzero() == 0


@pytest.mark.parametrize('affix', ['prefix', 'suffix'])
def test_a_sparse_affix_scaled_to_zero_flushes_the_polyadic(affix):
    """`simplify(prefix(sparse(eye(4))*0,polyadic({{A1,A1}})))`, MATLAB R2025b: a 4x4 sparse zero. The suffix sweep
    of `simplify.m` makes the same test, `nnz(p.suffix{n})==0`; MATLAB was run on the prefix."""
    p = Polyadic([[CORE, CORE]])
    setattr(p, affix, [sps.csr_matrix(np.eye(4)) * 0])

    out = simplify(p)

    assert sps.issparse(out)
    assert out.shape == (4, 4)
    assert out.count_nonzero() == 0


@pytest.mark.parametrize('form', ['csr', 'csc', 'coo', 'bsr', 'dia', 'lil'])
def test_a_zero_valued_sparse_core_of_any_format_kills_its_term(form):
    """`simplify(polyadic({{sparse(A1)*0,reshape(1:9,3,3)}}))` is a 6x6 sparse zero in MATLAB R2025b. Every SciPy
    format of `A1*0` stores entries that hold zero, and the core is zero all the same: it has no non-zero element,
    as `nnz(full(X))` counts them."""
    zeroed = getattr(sps, f'{form}_matrix')(sps.csr_matrix(CORE) * 0)
    other_core = np.arange(1.0, 10.0).reshape(3, 3, order='F')

    out = simplify(Polyadic([[zeroed, other_core]]))

    assert zeroed.nnz > 0 and np.count_nonzero(zeroed.toarray()) == 0
    assert sps.issparse(out)
    assert out.shape == (6, 6) and out.dtype == np.float64
    assert out.count_nonzero() == 0


# --------------------------------------------------------------------------
# Single precision through an absorbed number and a merged opium
# --------------------------------------------------------------------------

COMPLEX_CORE = np.array([[0.0, 1.0j], [-1.0j, 2.0]])
BLOCK = np.arange(1.0, 9.0).reshape(4, 2, order='F')
COLUMN_CORES = [np.array([[1.0], [2.0]]), np.array([[3.0], [4.0]])]

# The product with reshape(1:8,4,2) of simplify(p) for p=polyadic({{A1,A2}}) and p.prefix={single(2i)}, MATLAB R2025b:
# the real and the imaginary parts of its y(:), in MATLAB's column order
MATLAB_COMPLEX_PREFIX_REAL = np.array([-20, 14, -44, 30, -44, 38, -100, 86])
MATLAB_COMPLEX_PREFIX_IMAG = np.array([0, 40, 0, 88, 0, 88, 0, 200])
MATLAB_COMPLEX_PREFIX_PRODUCT = (MATLAB_COMPLEX_PREFIX_REAL + 1j * MATLAB_COMPLEX_PREFIX_IMAG).reshape(4, 2, order='F')

# The first element of the scaled core, MATLAB R2025b: 0.1*single(1+2^-23) computed in double and rounded once
MATLAB_SCALED_ELEMENT = np.float32(0.10000000894069672)


@pytest.mark.parametrize(
    ('number', 'times_one'),
    [(np.float32(2.0), [6.0, 8.0, 12.0, 16.0]), (np.complex64(2.0j), [6.0j, 8.0j, 12.0j, 16.0j])],
    ids=['real', 'complex'],
)
def test_a_single_number_from_a_chained_polyadic_lands_in_a_single_core(number, times_one):
    """`polyadic({{[1;2],[3;4]}})*polyadic({{single(2)}})`, and with `single(2i)`, MATLAB R2025b: a polyadic with no
    affix whose cores are single and double, the first complex with the complex number, and whose product with 1 is
    single, `[6;8;12;16]` and `[6i;8i;12i;16i]`.

    The two polyadics cannot merge, so the second becomes a suffix of the first. `simplify` turns that suffix into its
    one 1x1 single core and absorbs it as a number, which keeps the core it lands in single."""
    one_by_one = Polyadic([[np.array([[number]])]])

    chained = mtimes(Polyadic([list(COLUMN_CORES)]), one_by_one)
    by_one = mtimes(chained, 1)

    assert isinstance(chained, Polyadic) and len(chained.prefix) == 0 and len(chained.suffix) == 0
    assert [core.dtype for core in chained.cores[0]] == [np.asarray(number).dtype, np.float64]
    assert by_one.dtype == np.asarray(number).dtype
    np.testing.assert_array_equal(by_one.ravel(order='F'), times_one)


@pytest.mark.parametrize('affix', ['prefix', 'suffix'])
@pytest.mark.parametrize(
    'number',
    [np.array([[2.0]], dtype=np.float32), np.array(2.0, dtype=np.float32), np.float32(2.0)],
    ids=['one by one', 'zero-dimensional', 'numpy number'],
)
def test_a_single_number_affix_is_absorbed_into_a_single_core(affix, number):
    """`p=polyadic({{A1,A2}}); p.prefix={single(2)}; simplify(p)`, and the same with `p.suffix`, MATLAB R2025b: a
    polyadic with no affix whose cores are single and double, and whose product with a double block is single.

    MATLAB's `single(2)` is one object; the port holds it as a 1x1 array, a zero-dimensional array or a NumPy number,
    and each is a scalar that `simplify` absorbs in its own precision."""
    polyadic = Polyadic([[CORE, COMPLEX_CORE]])
    setattr(polyadic, affix, [number])

    absorbed = simplify(polyadic)

    assert isinstance(absorbed, Polyadic) and len(absorbed.prefix) == 0 and len(absorbed.suffix) == 0
    assert [core.dtype for core in absorbed.cores[0]] == [np.float32, np.complex128]
    product = mtimes(absorbed, BLOCK)
    assert product.dtype == np.complex64
    np.testing.assert_array_equal(product, 2.0 * np.kron(CORE, COMPLEX_CORE) @ BLOCK)


def test_a_complex_single_prefix_is_absorbed_into_a_complex_single_core():
    """`p=polyadic({{A1,A2}}); p.prefix={single(2i)}; simplify(p)`, MATLAB R2025b: cores single and double, both
    complex, and a complex single product with `reshape(1:8,4,2)`, `MATLAB_COMPLEX_PREFIX_PRODUCT`."""
    polyadic = Polyadic([[CORE, COMPLEX_CORE]])
    polyadic.prefix = [np.array([[2.0j]], dtype=np.complex64)]

    absorbed = simplify(polyadic)
    product = mtimes(absorbed, BLOCK)

    assert [core.dtype for core in absorbed.cores[0]] == [np.complex64, np.complex128]
    assert product.dtype == np.complex64
    np.testing.assert_array_equal(product, MATLAB_COMPLEX_PREFIX_PRODUCT)
    np.testing.assert_array_equal(MATLAB_COMPLEX_PREFIX_PRODUCT, 2.0j * np.kron(CORE, COMPLEX_CORE) @ BLOCK)


@pytest.mark.parametrize('affix', ['prefix', 'suffix'])
@pytest.mark.parametrize(
    ('number', 'first_core'),
    [
        (np.array([[0.1]]), np.array([[1.0 + 2.0**-23, 0.0], [0.0, 1.0]], dtype=np.float32)),
        (np.array([[1.0 + 2.0**-23]], dtype=np.float32), np.array([[0.1, 0.0], [0.0, 1.0]])),
    ],
    ids=['double number, single core', 'single number, double core'],
)
def test_an_absorbed_number_scales_its_core_as_matlab_rounds_a_double_times_a_single(affix, number, first_core):
    """`p=polyadic({{single([1+2^-23 0;0 1]),A2}}); p.prefix={0.1}; simplify(p)`, and with `p.prefix={single(1+2^-23)}`
    on `polyadic({{[0.1 0;0 1],A2}})`, MATLAB R2025b: the first core is single both times, and its first element is
    `MATLAB_SCALED_ELEMENT`, the double product rounded once to single. MATLAB's `0.1*x` for `x=single(1+2^-23)` is
    the same number, and `single(0.1)*x`, the product of the two in single, is not. MATLAB was run on the prefix; the
    suffix sweep of `simplify.m` absorbs a scalar suffix the same way."""
    polyadic = Polyadic([[first_core, COMPLEX_CORE]])
    setattr(polyadic, affix, [number])

    absorbed = simplify(polyadic)

    assert [core.dtype for core in absorbed.cores[0]] == [np.float32, np.complex128]
    assert absorbed.cores[0][0][0, 0] == MATLAB_SCALED_ELEMENT
    assert np.float32(np.float32(0.1) * np.float32(1.0 + 2.0**-23)) != MATLAB_SCALED_ELEMENT


@pytest.mark.parametrize('side', ['left', 'right'])
def test_a_double_number_beside_a_single_opium_leaves_the_merged_opium_single(side):
    """`2*polyadic({{opium(2,1),opium(2,single(1))}})` and `polyadic({{opium(2,1),opium(2,single(1))}})*2`, MATLAB
    R2025b: `opium(4,single(2))`. The number lands in the first opium, and `simplify` merges the two by `kron`, whose
    coefficient is the product of theirs, a double times a single, which is single."""
    polyadic = Polyadic([[Opium(2, 1), Opium(2, np.float32(1.0))]])
    number = np.float64(2.0)

    merged = mtimes(number, polyadic) if side == 'left' else mtimes(polyadic, number)

    assert isinstance(merged, Opium)
    assert merged.dim == 4
    assert np.asarray(merged.coeff).dtype == np.float32 and merged.coeff == 2.0


@pytest.mark.parametrize(
    ('first', 'second', 'dtype', 'coefficient'),
    [
        (Opium(2, np.float64(2.0)), Opium(3, np.float32(3.0)), np.float32, 6.0),
        (Opium(2, np.complex128(2.0j)), Opium(3, np.float32(3.0)), np.complex64, 6.0j),
        (Opium(3, np.float32(3.0)), Opium(2, np.float64(2.0)), np.float32, 6.0),
        (Opium(2, np.float64(2.0)), Opium(3, np.float64(3.0)), np.float64, 6.0),
    ],
    ids=['double then single', 'complex double then single', 'single then double', 'double then double'],
)
def test_two_adjacent_opia_merge_in_single_precision_when_either_is_single(first, second, dtype, coefficient):
    """`simplify(polyadic({{opium(2,2),opium(3,single(3)),A1}}))`, MATLAB R2025b: cores `opium(6,single(6))` and `A1`.
    With `opium(2,2i)` the merged coefficient is complex single, `6i`; with the two opia the other way round, single;
    with `opium(3,3)`, double."""
    merged = simplify(Polyadic([[first, second, CORE]]))

    assert isinstance(merged, Polyadic) and isinstance(merged.cores[0][0], Opium)
    assert merged.cores[0][0].dim == 6
    assert np.asarray(merged.cores[0][0].coeff).dtype == dtype
    assert merged.cores[0][0].coeff == coefficient


def test_a_non_polyadic_is_refused():
    with pytest.raises(ValueError, match='p must be a Polyadic'):
        simplify(CORE)


A23 = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def _implicit(matrix=A23):
    """An implicit core description that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def _aligned(p):
    """One stored dimension entry and one stored adjoint entry per core, set exactly where the core is callable."""
    assert len(p.core_dims) == len(p.cores) and len(p.core_adj) == len(p.cores)
    for n in range(len(p.cores)):
        assert len(p.core_dims[n]) == len(p.cores[n]) and len(p.core_adj[n]) == len(p.cores[n])
        for k in range(len(p.cores[n])):
            assert (p.core_dims[n][k] is not None) == callable(p.cores[n][k])
            assert (p.core_adj[n][k] is not None) == callable(p.cores[n][k])


def test_a_single_implicit_core_stays_a_polyadic():
    """`simplify(polyadic({{core}}))` is a polyadic in MATLAB: a callable is not a matrix to hand back."""
    result = simplify(Polyadic([[_implicit()]]))

    assert isinstance(result, Polyadic)
    assert callable(result.cores[0][0])
    assert result.core_dims == [[[2, 3]]]


def test_a_single_matrix_core_is_still_handed_back():
    """The matricising branch itself is unchanged."""
    assert simplify(Polyadic([[CORE]])) is CORE


def test_a_nested_single_term_polyadic_is_elevated_with_its_metadata():
    """`simplify(polyadic({{eye(2),small}}))`: MATLAB's cores are an opium and a function handle, and the
    stored dimensions follow the handle to its new place."""
    result = simplify(Polyadic([[np.eye(2), Polyadic([[_implicit()]])]]))

    assert isinstance(result.cores[0][0], Opium) and callable(result.cores[0][1])
    assert result.core_dims == [[None, [2, 3]]]
    _aligned(result)
    rhs = np.arange(1.0, 13).reshape(6, 2, order='F')
    np.testing.assert_allclose(mtimes(result, rhs), np.kron(np.eye(2), A23) @ rhs, rtol=1e-14, atol=0)


def test_an_elevated_core_in_the_middle_keeps_its_neighbours_aligned():
    """A nested two-core term between two matrices: four cores, the metadata in the handle's place only."""
    result = simplify(Polyadic([[CORE, Polyadic([[_implicit(), CORE]]), CORE]]))

    assert [callable(core) for core in result.cores[0]] == [False, True, False, False]
    assert result.core_dims == [[None, [2, 3], None, None]]
    _aligned(result)
    rhs = np.arange(1.0, 49).reshape(24, 2, order='F')
    reference = np.kron(np.kron(CORE, A23), np.kron(CORE, CORE))
    np.testing.assert_allclose(mtimes(result, rhs), reference @ rhs, rtol=1e-13, atol=0)


def test_adjacent_opia_merge_and_the_metadata_follows():
    """`simplify(polyadic({{eye(2),eye(3),core}}))` is an opium of dimension 6 and the handle in MATLAB, and
    `polyadic({{core,eye(2),eye(3)}})` the handle and an opium."""
    before = simplify(Polyadic([[np.eye(2), np.eye(3), _implicit()]]))
    after = simplify(Polyadic([[_implicit(), np.eye(2), np.eye(3)]]))

    assert isinstance(before.cores[0][0], Opium) and before.cores[0][0].dim == 6
    assert before.core_dims == [[None, [2, 3]]]
    assert after.core_dims == [[[2, 3], None]]
    _aligned(before)
    _aligned(after)
    rhs = np.arange(1.0, 37).reshape(18, 2, order='F')
    np.testing.assert_allclose(mtimes(before, rhs), np.kron(np.eye(6), A23) @ rhs, rtol=1e-14, atol=0)
    np.testing.assert_allclose(mtimes(after, rhs), np.kron(A23, np.eye(6)) @ rhs, rtol=1e-14, atol=0)


def test_a_killed_term_takes_its_metadata_with_it():
    """Three terms, the middle one with a zero core: MATLAB keeps two, [opium, handle, opium] and
    [matrix, handle, opium], with three metadata entries each."""
    result = simplify(
        Polyadic(
            [
                [np.eye(2), _implicit(), np.eye(2), np.eye(2)],
                [np.zeros((2, 2)), _implicit(), np.eye(2), np.eye(2)],
                [CORE, _implicit(), np.eye(4)],
            ]
        )
    )

    assert len(result.cores) == 2
    assert [type(core).__name__ if not callable(core) else 'handle' for core in result.cores[0]] == [
        'Opium',
        'handle',
        'Opium',
    ]
    assert [type(core).__name__ if not callable(core) else 'handle' for core in result.cores[1]] == [
        'ndarray',
        'handle',
        'Opium',
    ]
    assert result.core_dims == [[None, [2, 3], None], [None, [2, 3], None]]
    _aligned(result)
    rhs = np.arange(1.0, 49).reshape(24, 2, order='F')
    reference = np.kron(np.kron(np.eye(2) + CORE, A23), np.eye(4))
    np.testing.assert_allclose(mtimes(result, rhs), reference @ rhs, rtol=1e-13, atol=0)


def test_a_zero_core_beside_an_implicit_one_gives_a_zero_of_the_stored_size():
    """`0*small`: the scalar lands in a core of its own, which kills the term; MATLAB's answer is a 2x3 sparse zero."""
    polyadic = Polyadic([[_implicit(), np.array([[0.0]])]])

    result = simplify(polyadic)

    assert sps.issparse(result) and result.shape == (2, 3) and result.nnz == 0


def test_an_implicit_core_is_not_tested_for_zero_or_identity():
    """An identity action stays a callable: nothing reads the values of an action."""
    identity = {'action': lambda x: x, 'adjoint': lambda x: x, 'dims': [2, 2]}

    result = simplify(Polyadic([[identity, CORE]]))

    assert callable(result.cores[0][0])
    assert result.core_dims == [[[2, 2], None]]


def test_an_action_is_never_handed_to_the_zero_or_identity_tests(monkeypatch):
    """The sweep over the cores steps past a callable before it counts non-zeros or looks for a unit matrix."""
    import spintropy.kernel.overloads.polyadic.simplify as simplify_module

    counted, compared = [], []
    count_nonzeros, check_iseye = simplify_module._nnz_element, simplify_module._check_iseye

    def recording_count(obj):
        counted.append(obj)
        return count_nonzeros(obj)

    def recording_check(obj):
        compared.append(obj)
        return check_iseye(obj)

    monkeypatch.setattr(simplify_module, '_nnz_element', recording_count)
    monkeypatch.setattr(simplify_module, '_check_iseye', recording_check)

    simplify(Polyadic([[_implicit(), CORE], [CORE, _implicit()]]))

    assert len(counted) > 0 and len(compared) > 0
    assert not any(callable(obj) for obj in counted)
    assert not any(callable(obj) for obj in compared)
