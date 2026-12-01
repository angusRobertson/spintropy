"""Tests for kernel/utilities/corrfun.py, and for its `extract_states` gate.

`corrfun.m` contains ZERO `nargout`: upstream indexes the per-species basis-state
membership masks on every call, whether or not the caller wants them. Six of the
ten Python call sites discard the third output, so `corrfun()` puts the
extraction behind `extract_states`, defaulting `False` because the default
follows the callers (4 of 10 sites use it). That makes `corrfun()` faster than
upstream at those six sites -- a deliberate divergence; see
`DIV: b6b08f67e970afe0a12f91`.

The gate is the thing most likely to break silently, so this file pins it from
three directions:

  * `states` is `None` by default and the arity is 3 on every path, so a call
    site that unpacks three names keeps working and one that indexes the mask
    fails loudly instead of quietly reading a stale array;
  * with `extract_states=True` the masks equal the `.m`'s, recomputed here
    from its own one-liner
    `states{s}=(sum(spin_system.bas.basis(:,spin_system.chem.parts{s}),2)>0)`
    and cross-checked against masks written out by hand;
  * the work lives in `_extract_states`, a module-private helper named for
    the same verb as the flag, and it is tested directly as well as through
    `corrfun` -- it is the thing the flag gates, so the flag's contract and the
    helper's contract are not the same claim;
  * `weights` and `rates` are bit-identical with the flag on and off, in all
    three rotational-diffusion branches -- the flag must buy time and change
    nothing else.

The three branches (`numel(tau_c{s})` of 1, 2 and 3 in the `.m`'s switch) are
each exercised against the closed-form expressions in the source, not against a
recorded number, so the branch checks stand on their own rather than on a
regression baseline.

Ground truth is MATLAB Spinach's `kernel/utilities/corrfun.m`. No MATLAB run is
needed for any assertion here: every expected value is an analytic expression
transcribed from that file.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import corrfun
from spintropy.kernel.utilities.corrfun import _extract_states

# Two chemical species over four spins. The two masks below differ, so a bug
# that indexed one species and reused it for the other would show up.
# fmt: off
BASIS = np.array([[0, 0, 0, 0],
                  [1, 0, 0, 0],
                  [0, 2, 0, 0],
                  [0, 0, 1, 0],
                  [0, 0, 0, 3],
                  [1, 0, 2, 0]])
# fmt: on

PARTS = [[0, 1], [2, 3]]

# Worked by hand from BASIS and PARTS: a row belongs to a species when any of
# that species' spins carries a non-zero spherical-tensor rank on that row.
EXPECTED_MASKS = [
    np.array([False, True, True, False, False, True]),
    np.array([False, False, False, True, True, True]),
]


# corrfun.m's one-liner from its "Index basis states for different chemical species" loop. It is
# the same expression as `_extract_states`, so EXPECTED_MASKS, worked by hand above, is the
# independent oracle; this one pins the code to the .m's formula rather than to itself.
def _reference_masks(spin_system):
    """The .m's masks, computed unconditionally."""
    return [
        np.asarray(np.sum(spin_system['bas']['basis'][:, part], axis=1) > 0).ravel()
        for part in spin_system['chem']['parts']
    ]


def _corr_system(tau_c):
    """A minimal sphten-liouv spin_system carrying the given per-species tau_c."""
    return {
        'bas': {'formalism': 'sphten-liouv', 'basis': BASIS},
        'chem': {'parts': PARTS},
        'rlx': {'tau_c': tau_c},
    }


# The three branches of the .m's switch on numel(tau_c{s}), one entry per species
ISOTROPIC = [1e-9, 2e-9]
AXIAL = [np.array([2e-9, 5e-9]), np.array([1e-9, 4e-9])]
RHOMBIC = [np.array([1e-9, 2e-9, 3e-9]), np.array([1e-9, 2e-9, 3e-9])]

ALL_BRANCHES = [('isotropic', ISOTROPIC), ('axial', AXIAL), ('rhombic', RHOMBIC)]


# ---------------------------------------------------------------------------
# The gate itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('name,tau_c', ALL_BRANCHES, ids=[n for n, _ in ALL_BRANCHES])
def test_default_returns_none_in_the_third_slot(name, tau_c):
    """extract_states defaults False, so states is None -- in every branch."""
    weights, rates, states = corrfun(_corr_system(tau_c), 2, 3, 3, 3, 3)
    assert states is None
    assert len(weights) == 2
    assert len(rates) == 2


@pytest.mark.parametrize('name,tau_c', ALL_BRANCHES, ids=[n for n, _ in ALL_BRANCHES])
def test_arity_is_three_on_every_path(name, tau_c):
    """Fixed arity: the shape of the return never depends on the arguments."""
    off = corrfun(_corr_system(tau_c), 2, 3, 3, 3, 3)
    on = corrfun(_corr_system(tau_c), 2, 3, 3, 3, 3, extract_states=True)
    assert isinstance(off, tuple) and len(off) == 3
    assert isinstance(on, tuple) and len(on) == 3


@pytest.mark.parametrize('name,tau_c', ALL_BRANCHES, ids=[n for n, _ in ALL_BRANCHES])
def test_extract_states_true_reproduces_the_ungated_masks(name, tau_c):
    """With the flag on, states is exactly the ungated masks: the .m's one-liner and the hand-written table."""
    spin_system = _corr_system(tau_c)
    _, _, states = corrfun(spin_system, 2, 3, 3, 3, 3, extract_states=True)
    reference = _reference_masks(spin_system)

    assert states is not None
    assert len(states) == len(spin_system['chem']['parts'])
    for mask, ref, expected in zip(states, reference, EXPECTED_MASKS):
        assert mask.dtype == np.bool_
        assert mask.shape == (BASIS.shape[0],)
        assert np.array_equal(mask, ref)
        assert np.array_equal(mask, expected)


@pytest.mark.parametrize('name,tau_c', ALL_BRANCHES, ids=[n for n, _ in ALL_BRANCHES])
def test_the_flag_changes_nothing_but_the_third_slot(name, tau_c):
    """weights and rates are bit-identical with the gate open and closed."""
    w_off, r_off, _ = corrfun(_corr_system(tau_c), 2, 3, 3, 3, 3)
    w_on, r_on, _ = corrfun(_corr_system(tau_c), 2, 3, 3, 3, 3, extract_states=True)
    for a, b in zip(w_off, w_on):
        assert np.array_equal(a, b)
    for a, b in zip(r_off, r_on):
        assert np.array_equal(a, b)


def test_extract_states_is_keyword_addressable_and_positional():
    """The flag is the seventh positional parameter, as the header states."""
    positional = corrfun(_corr_system(ISOTROPIC), 2, 3, 3, 3, 3, True)
    keyword = corrfun(_corr_system(ISOTROPIC), 2, 3, 3, 3, 3, extract_states=True)
    assert positional[2] is not None
    assert np.array_equal(positional[2][0], keyword[2][0])


# ---------------------------------------------------------------------------
# _extract_states, the helper the flag gates
# ---------------------------------------------------------------------------


def test_extract_states_matches_the_hand_worked_masks():
    """The helper's own contract, against masks written out by hand."""
    states = _extract_states(_corr_system(ISOTROPIC))

    assert len(states) == len(PARTS)
    for mask, expected in zip(states, EXPECTED_MASKS):
        assert mask.dtype == np.bool_
        assert mask.shape == (BASIS.shape[0],)
        assert np.array_equal(mask, expected)


@pytest.mark.parametrize('name,tau_c', ALL_BRANCHES, ids=[n for n, _ in ALL_BRANCHES])
def test_the_flag_returns_exactly_what_the_helper_returns(name, tau_c):
    """corrfun's third output is the helper's output, not a second transcription."""
    spin_system = _corr_system(tau_c)
    _, _, states = corrfun(spin_system, 2, 3, 3, 3, 3, extract_states=True)

    assert states is not None
    for mask, direct in zip(states, _extract_states(spin_system)):
        assert np.array_equal(mask, direct)


def test_extract_states_reads_only_the_basis_and_the_parts():
    """The loop-invariance claim, as a test: nothing else in spin_system reaches it.

    This is what `KEEP: 78b60b16012871f3abb803` rests on -- the masks cannot
    depend on a correlation time or a Wigner index, so rebuilding them inside
    the Redfield loop nest can only ever return the same answer.
    """
    reference = _extract_states(_corr_system(ISOTROPIC))

    for mutated in (_corr_system(AXIAL), _corr_system(RHOMBIC)):
        mutated['bas']['formalism'] = 'zeeman-hilb'
        mutated['rlx']['tau_c'] = [np.array([7.0]), np.array([11.0])]
        mutated['sys'] = {'anything': 'at all'}
        for mask, ref in zip(_extract_states(mutated), reference):
            assert np.array_equal(mask, ref)


def test_extract_states_returns_a_fresh_list_every_call():
    """No shared mutable state between calls.

    `redfield_integral_serial` binds `mask = states[s]` inside its loop nest.
    If two calls handed back the same arrays, a caller that wrote through one
    would corrupt every later iteration.
    """
    spin_system = _corr_system(ISOTROPIC)
    first = _extract_states(spin_system)
    second = _extract_states(spin_system)

    assert first is not second
    for a, b in zip(first, second):
        assert a is not b
        assert np.array_equal(a, b)

    first[0][:] = False
    assert np.array_equal(_extract_states(spin_system)[0], EXPECTED_MASKS[0])


def test_extract_states_preserves_species_order():
    """states[s] belongs to parts[s]: the includes index both by the same s."""
    spin_system = _corr_system(ISOTROPIC)
    spin_system['chem']['parts'] = PARTS[::-1]
    states = _extract_states(spin_system)

    for mask, expected in zip(states, EXPECTED_MASKS[::-1]):
        assert np.array_equal(mask, expected)


def test_extract_states_handles_the_single_species_default():
    """create() defaults chem.parts to one part covering every spin."""
    spin_system = _corr_system([1e-9])
    spin_system['chem']['parts'] = [list(range(BASIS.shape[1]))]
    (mask,) = _extract_states(spin_system)

    # Every row but the all-zero unit state involves at least one spin
    assert np.array_equal(mask, np.array([False, True, True, True, True, True]))


# ---------------------------------------------------------------------------
# The three rotational diffusion branches, against the closed forms in the .m
# ---------------------------------------------------------------------------


def test_isotropic_branch_is_reachable_and_correct():
    """numel(tau_c{s})==1: weight 1/(2n+1) on the diagonal, rate -n(n+1)/(6 tau_c)."""
    weights, rates, states = corrfun(_corr_system(ISOTROPIC), 2, 3, 2, 3, 2, extract_states=True)

    assert states is not None
    for s, tau in enumerate(ISOTROPIC):
        np.testing.assert_allclose(weights[s], np.array([1 / 5]), rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(rates[s], np.array([-6 / (6 * tau)]), rtol=1e-12, atol=0)


def test_isotropic_branch_kills_the_off_diagonal_weight():
    """krondelta(k,p)*krondelta(m,q) is zero unless both index pairs match."""
    weights, _, _ = corrfun(_corr_system(ISOTROPIC), 2, 3, 2, 4, 2)
    for w in weights:
        np.testing.assert_allclose(w, np.array([0.0]), rtol=0, atol=0)


def test_axial_branch_is_reachable_and_correct():
    """numel(tau_c{s})==2: rate -(n(n+1)D_eq + (n-m+1)^2 (D_ax - D_eq))."""
    weights, rates, states = corrfun(_corr_system(AXIAL), 2, 3, 2, 3, 2, extract_states=True)

    assert states is not None
    for s, tau in enumerate(AXIAL):
        d_ax = 1 / (6 * tau[0])
        d_eq = 1 / (6 * tau[1])
        expected = -(2 * 3 * d_eq + ((2 - 2 + 1) ** 2) * (d_ax - d_eq))
        np.testing.assert_allclose(weights[s], np.array([1 / 5]), rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(rates[s], np.array([expected]), rtol=1e-12, atol=0)


def test_axial_branch_depends_on_m_and_not_on_k():
    """The (n-m+1)^2 term is the only index dependence in the axial rate."""
    _, rates_m2, _ = corrfun(_corr_system(AXIAL), 2, 3, 2, 3, 2)
    _, rates_m3, _ = corrfun(_corr_system(AXIAL), 2, 3, 3, 3, 3)
    _, rates_k4, _ = corrfun(_corr_system(AXIAL), 2, 4, 2, 4, 2)
    assert not np.allclose(rates_m2[0], rates_m3[0])
    np.testing.assert_allclose(rates_k4[0], rates_m2[0], rtol=0, atol=0)


def test_rhombic_branch_is_reachable_and_correct():
    """numel(tau_c{s})==3: five analytical rates and five h-matrix weights."""
    weights, rates, states = corrfun(_corr_system(RHOMBIC), 2, 3, 3, 3, 3, extract_states=True)

    assert states is not None
    dxx, dyy, dzz = (1 / (6 * t) for t in RHOMBIC[0])
    delta = np.sqrt(dxx**2 + dyy**2 + dzz**2 - dxx * dyy - dxx * dzz - dyy * dzz)
    expected = -np.array(
        [
            4 * dxx + dyy + dzz,
            dxx + 4 * dyy + dzz,
            dxx + dyy + 4 * dzz,
            2 * dxx + 2 * dyy + 2 * dzz - 2 * delta,
            2 * dxx + 2 * dyy + 2 * dzz + 2 * delta,
        ]
    )
    for s in range(2):
        assert rates[s].shape == (5,)
        assert weights[s].shape == (5,)
        np.testing.assert_allclose(rates[s], expected, rtol=1e-12, atol=0)

    # h(:,3) is the middle column: only rows 4 and 5 of the .m's h are non-zero
    # there, so an m=q=3 autocorrelation keeps exactly two components
    assert np.count_nonzero(weights[0]) == 2


def test_rhombic_branch_refuses_degenerate_correlation_times():
    """Equal principal diffusion rates make lambda_p/lambda_m divide by zero."""
    equal = [np.array([1e-9, 1e-9, 3e-9]), np.array([1e-9, 2e-9, 3e-9])]
    with pytest.raises(ValueError, match='must be different'):
        corrfun(_corr_system(equal), 2, 3, 3, 3, 3)


def test_rhombic_branch_refuses_ranks_other_than_two():
    """The h matrix is written out for L=2 only."""
    with pytest.raises(ValueError, match='only implemented for n=2'):
        corrfun(_corr_system(RHOMBIC), 1, 2, 2, 2, 2)


# ---------------------------------------------------------------------------
# grumble, which the gate must not have moved
# ---------------------------------------------------------------------------


def test_grumble_runs_before_the_gate():
    """A bad formalism is refused whether or not the masks were requested."""
    spin_system = _corr_system(ISOTROPIC)
    spin_system['bas']['formalism'] = 'zeeman-hilb'
    for flag in (False, True):
        with pytest.raises(ValueError, match='sphten-liouv'):
            corrfun(spin_system, 2, 3, 3, 3, 3, extract_states=flag)


@pytest.mark.parametrize('indices', [(2, 0, 3, 3, 3), (2, 6, 3, 3, 3), (2, 3, 3, 3, 6)])
def test_grumble_rejects_indices_outside_one_to_two_n_plus_one(indices):
    """k,m,p,q must be from [1,2*n+1]."""
    with pytest.raises(ValueError, match=r'\[1,2\*n\+1\]'):
        corrfun(_corr_system(ISOTROPIC), *indices)


def test_grumble_rejects_negative_rank():
    with pytest.raises(ValueError, match='greater than zero'):
        corrfun(_corr_system(ISOTROPIC), -1, 1, 1, 1, 1)
