"""Tests for kernel/overloads/ttclass/ttort.py and its `compute_lognrm` flag.

`ttort.m` gates its second output on `nargout>1` in five places, and `ttort`
carries every one of those gates behind `compute_lognrm`, returning
`tuple[TtClass, np.ndarray | None]`.

The one way to get this wrong is to think the flag is additive. It is not.
The first of them is

    if (nargout>1), lognrm=log(tt.coeff); tt.coeff=ones(1,N); end

and each of the four in-loop gates routes an accumulated norm into `lognrm`
**or** into `tt.coeff`. Asking for the second output therefore changes the
first one. `test_default_leaves_the_norms_in_the_coefficient` pins that
relation from both sides, and `test_the_default_is_false` pins the default that
leaves every caller's tensor train as it is.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.full import full as tt_full
from spintropy.kernel.overloads.ttclass.pack import pack
from spintropy.kernel.overloads.ttclass.ttort import ttort

# Two deterministic 2x2 blocks, the same ones the mirrored ttclass suite uses
# fmt: off
A = np.array([[1.0, 2.0],
              [3.0, 4.0]])
B = np.array([[0.0, 5.0],
              [6.0, 1.0]])
C = np.array([[2.0, -1.0],
              [0.5, 3.0]])
D = np.array([[1.0, 1.0],
              [-2.0, 4.0]])
# fmt: on


def _rank_one_train() -> tuple[TtClass, np.ndarray]:
    """A two-core train of bond rank one, and the matrix it represents."""
    return TtClass([2.0], [[A], [B]], [0.0]), 2 * np.kron(A, B)


def _rank_two_train() -> tuple[TtClass, np.ndarray]:
    """A two-core train of bond rank two, and the matrix it represents."""
    train = pack(TtClass([2.0], [[A], [B]], [0.0]) + TtClass([-1.0], [[C], [D]], [0.0]))
    return train, 2 * np.kron(A, B) - np.kron(C, D)


@pytest.mark.parametrize('direct', [+1, -1])
def test_arity_is_fixed_on_both_paths(direct: int) -> None:
    """Both settings of the flag return two values; the declined one is None."""
    train, _ = _rank_one_train()

    lazy = ttort(train, direct)
    assert isinstance(lazy, tuple) and len(lazy) == 2
    assert lazy[1] is None

    eager = ttort(train, direct, compute_lognrm=True)
    assert isinstance(eager, tuple) and len(eager) == 2
    assert isinstance(eager[1], np.ndarray)


def test_the_default_is_false() -> None:
    """The flag mutates tt itself, so the lazy default is load-bearing.

    Call-site census over `src/spintropy/` with
    `src/spintropy/tests/` voting: 3 of 7 call sites ask for the log-norms,
    which is 43% and below the 66% threshold. Flipping this default would
    silently move the accumulated norms out of every other caller's train.
    """
    assert inspect.signature(ttort).parameters['compute_lognrm'].default is False


@pytest.mark.parametrize('direct', [+1, -1])
def test_default_leaves_the_norms_in_the_coefficient(direct: int) -> None:
    """compute_lognrm=False keeps the norms in tt.coeff; True moves them out.

    This is the whole content of "the flag is not additive". The cores come
    out identical either way, and the accumulated norms land in exactly one of
    the two places: `tt.coeff` when the flag is False, `lognrm` when it is
    True, with `tt.coeff` reset to ones. So `coeff` from the lazy call and
    `exp(lognrm)` from the eager one are the same number.
    """
    train, _ = _rank_two_train()
    coeff_before = train.coeff.copy()

    lazy, none_out = ttort(train, direct)
    eager, lognrm = ttort(train, direct, compute_lognrm=True)

    assert none_out is None

    # The norms accumulated into the coefficient, and are not the input's
    assert not np.allclose(lazy.coeff, coeff_before)
    assert np.allclose(lazy.coeff, np.exp(lognrm))

    # The eager path emptied the coefficient instead
    assert np.allclose(eager.coeff, np.ones_like(eager.coeff))

    # The cores are what the flag does NOT touch
    for k in range(train.ncores):
        assert np.allclose(lazy.cores[k][0], eager.cores[k][0])

    # The input is not mutated by either call
    assert np.allclose(train.coeff, coeff_before)


@pytest.mark.parametrize('direct', [+1, -1])
@pytest.mark.parametrize('builder', [_rank_one_train, _rank_two_train])
def test_the_represented_matrix_survives(direct: int, builder) -> None:
    """Orthogonalisation is a change of representation, not of value."""
    train, reference = builder()

    lazy, _ = ttort(train, direct)
    assert np.allclose(tt_full(lazy), reference)

    # The eager path holds the same value once the log-norm is put back
    eager, lognrm = ttort(train, direct, compute_lognrm=True)
    assert np.allclose(np.exp(lognrm[0]) * tt_full(eager), reference)
    assert np.all(np.isfinite(lognrm))


def test_direction_selects_which_side_is_orthogonal() -> None:
    """direct=+1 orthogonalises left-to-right, direct=-1 right-to-left."""
    train, _ = _rank_two_train()

    left, _ = ttort(train, +1)
    core = left.cores[0][0]
    r0, m, n, r1 = core.shape
    unfolded = core.reshape(r0 * m * n, r1, order='F')
    assert np.allclose(unfolded.conj().T @ unfolded, np.eye(r1))

    right, _ = ttort(train, -1)
    core = right.cores[1][0]
    r0, m, n, r1 = core.shape
    unfolded = core.reshape(r0, m * n * r1, order='F')
    assert np.allclose(unfolded @ unfolded.conj().T, np.eye(r0))


def test_unrecognised_direction_is_refused() -> None:
    """`ttort.m`'s `otherwise` branch errors on anything but +1 and -1, and so does ttort()."""
    train, _ = _rank_one_train()
    with pytest.raises(ValueError, match='unrecognized direction'):
        ttort(train, 0)


@pytest.mark.parametrize('builder', [_rank_one_train, _rank_two_train])
def test_a_missing_direction_sweeps_left_to_right(builder) -> None:
    """ttort()'s own default: MATLAB R2025b refuses ttort(T) with 'Not enough input arguments.'."""
    default_sweep, _ = ttort(builder()[0])
    forward_sweep, _ = ttort(builder()[0], +1)
    backward_sweep, _ = ttort(builder()[0], -1)
    default_cores = [core for row in default_sweep.cores for core in row]
    forward_cores = [core for row in forward_sweep.cores for core in row]
    backward_cores = [core for row in backward_sweep.cores for core in row]
    assert all(np.array_equal(a, b) for a, b in zip(default_cores, forward_cores))
    assert not all(np.array_equal(a, b) for a, b in zip(default_cores, backward_cores))
