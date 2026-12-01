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

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.simplify import simplify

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


def test_a_non_polyadic_is_refused():
    with pytest.raises(ValueError, match='p must be a Polyadic'):
        simplify(CORE)
