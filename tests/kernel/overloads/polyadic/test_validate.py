"""Tests for kernel/overloads/polyadic/validate.py, pinning the end of the
suffix chain that the core-boundary check reads.

The check is `size(p.suffix{1},1)`, not `size(p.suffix{end},1)`. The reasoning,
in Spinach's own words, is about which matrix touches the core:

    Multiplication applies suffixes in forward order - mtimes runs
    B=A.suffix{n}*B for n=end:-1:1, so the full product is
    prefix{1}...prefix{end}*core*suffix{1}...suffix{end} - which makes
    suffix{1} the matrix multiplied directly by the core result. The
    core-suffix boundary check compared the core column count against
    suffix{end} instead, so valid multi-suffix chains were rejected and a
    malformed core boundary with a compatible tail could pass.

Both halves of that last sentence are pinned below, because they are separate
failures and a check that simply rejected everything would satisfy only one.

The PREFIX check (`p.prefix{end}` with `,2`) is correct as it stands -- the
prefix chain runs the other way, so its core-facing end really is the last
element. It is pinned so a later reader does not "harmonise" the two lines. So
is the suffix-sequence interior loop.

Reaching the branch at all takes some doing: `validate` has exactly one call
site in each tree, the `Polyadic` constructor, and that constructor takes only
`cores` and then sets `prefix` and `suffix` to empty. Every site that actually
builds a suffix chain assigns the field directly and never re-validates. These
tests therefore populate `suffix` and call `validate` by hand, which is the same
state the recursion into a nested `Polyadic` would present.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import Polyadic
from spintropy.kernel.overloads.polyadic.validate import validate

# A single term of two 2x2 cores, so the core product is 4x4
CORES = [[np.eye(2), np.eye(2)]]


def _polyadic(prefix=None, suffix=None):
    """A 4x4-core polyadic carrying the given prefix and suffix chains."""
    p = Polyadic([[c.copy() for c in CORES[0]]])
    p.prefix = list(prefix or [])
    p.suffix = list(suffix or [])
    return p


def test_a_valid_multi_suffix_chain_is_accepted():
    """4x4 core, then 4x3 then 3x5. A `suffix{end}` check rejects this."""
    validate(_polyadic(suffix=[np.ones((4, 3)), np.ones((3, 5))]))


def test_a_valid_three_element_suffix_chain_is_accepted():
    """The same, one link longer, so the first and last differ in both extents."""
    validate(_polyadic(suffix=[np.ones((4, 3)), np.ones((3, 5)), np.ones((5, 2))]))


def test_a_malformed_core_boundary_with_a_compatible_tail_is_rejected():
    """The other half of that sentence: `suffix{end}` matches, `suffix{1}` does not.

    The tail has to genuinely match the core column count for this to
    discriminate. Here `suffix[-1]` is 4x2, so `size(p.suffix{end},1)` reads 4,
    equals the core column count and accepts the chain; `size(p.suffix{1},1)`
    reads 5 and rejects it. A tail whose
    own row count already differs from the core column count -- `[5x3, 3x4]`, say
    -- is rejected by both spellings and pins nothing at all.
    """
    bad = _polyadic(suffix=[np.ones((5, 4)), np.ones((4, 2))])
    with pytest.raises(ValueError, match='inconsistent dimensions in core-suffix product.'):
        validate(bad)


def test_a_single_suffix_is_checked_the_same_way():
    """With one element `suffix{1}` and `suffix{end}` coincide, so this cannot regress."""
    validate(_polyadic(suffix=[np.ones((4, 7))]))
    with pytest.raises(ValueError, match='inconsistent dimensions in core-suffix product.'):
        validate(_polyadic(suffix=[np.ones((5, 7))]))


def test_an_empty_suffix_skips_the_check():
    """`(~isempty(p.suffix))&&...` short-circuits, which is the constructor's own state."""
    validate(_polyadic())


def test_the_suffix_interior_loop_is_still_enforced():
    """`size(p.suffix{n},2)~=size(p.suffix{n+1},1)`, the interior of the chain."""
    with pytest.raises(ValueError, match='inconsistent dimensions in the suffix sequence.'):
        validate(_polyadic(suffix=[np.ones((4, 3)), np.ones((6, 5))]))


def test_the_prefix_check_still_reads_the_last_element():
    """`size(p.prefix{end},2)~=core_dims(1,1)` -- correct as it stands."""
    validate(_polyadic(prefix=[np.ones((7, 3)), np.ones((3, 4))]))
    with pytest.raises(ValueError, match='inconsistent dimensions in prefix-core product.'):
        validate(_polyadic(prefix=[np.ones((7, 4)), np.ones((4, 5))]))


def test_the_prefix_and_suffix_checks_are_not_symmetric():
    """The mutation pin against a later "harmonisation" of the two lines.

    A chain that is valid as a suffix is invalid as a prefix and vice versa,
    because the two run in opposite directions relative to the core.
    """
    validate(_polyadic(suffix=[np.ones((4, 3)), np.ones((3, 5))]))
    with pytest.raises(ValueError, match='inconsistent dimensions in prefix-core product.'):
        validate(_polyadic(prefix=[np.ones((4, 3)), np.ones((3, 5))]))
