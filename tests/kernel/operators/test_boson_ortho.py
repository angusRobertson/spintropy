"""Parity tests for kernel/operators/boson_ortho.py.

Ground truth is MATLAB R2025b: `boson_ortho(2)` and `boson_ortho(3)` printed
element for element, and all 256 elements of `boson_ortho(4)` compared against
`boson_ortho` at max|ML - PY| = 8.882e-16.

Two things could be wrong here and neither is loud. The first is
normalisation: Spinach deliberately does NOT normalise, and
`bos_product_table` divides by the norms itself, so a body that normalised
here would double-apply the scaling and every structure coefficient would come
out wrong by a factor that varies with the monomial. The second is classical
versus modified Gram-Schmidt: the `.m` reassigns `B{n}` inside the inner loop,
so each projection is taken against the partially reduced vector. Both are
pinned below.

The Gram-Schmidt variant is pinned at nlevels = 8 and NOWHERE BELOW IT,
because below it there is nothing to see: max|MGS - CGS| over the whole basis
is 0.000e+00 at nlevels = 2, 2.220e-16 at 3, 1.110e-15 at 4, 1.421e-14 at 5,
9.663e-13 at 6, 1.483e-11 at 7 and 3.770e-09 at 8, against a largest element
of 71.0. Every assertion in the rest of this file is looser than the
separation at the level count it uses, so the forbidden classical rewrite
passes all of them. At nlevels = 8 `boson_ortho` agrees with R2025b to
1.087e-12 and classical Gram-Schmidt disagrees with it by 3.769e-09 -- a
factor of 3466 -- so TestModifiedGramSchmidt separates them with room to
spare.

Coverage: SCOPE31-PARTIAL — pins orthogonality, the absence of normalisation,
the exact MATLAB matrices at nlevels 2, 3 and (for one monomial) 8, the
modified-versus-classical Gram-Schmidt choice, and the grumble.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import boson_mono, boson_ortho, hdot

ROOT2 = 1.4142135623730951

# MATLAB R2025b, boson_ortho(2), cells 1 to 4 in order
# fmt: off
ORTHO_2 = [np.array([[1.0, 0.0], [0.0, 1.0]]),
           np.array([[0.0, 0.0], [1.0, 0.0]]),
           np.array([[0.0, 1.0], [0.0, 0.0]]),
           np.array([[-0.5, 0.0], [0.0, 0.5]])]
# fmt: on

# MATLAB R2025b, boson_ortho(3), cells 1 to 9 in order
# fmt: off
ORTHO_3 = [np.array([[1.0,   0.0,   0.0], [0.0,   1.0,   0.0], [0.0,   0.0,   1.0]]),
           np.array([[0.0,   0.0,   0.0], [1.0,   0.0,   0.0], [0.0,   ROOT2, 0.0]]),
           np.array([[0.0,   1.0,   0.0], [0.0,   0.0,   ROOT2], [0.0,  0.0,   0.0]]),
           np.array([[0.0,   0.0,   0.0], [0.0,   0.0,   0.0], [ROOT2, 0.0,   0.0]]),
           np.array([[-1.0,  0.0,   0.0], [0.0,   0.0,   0.0], [0.0,   0.0,   1.0]]),
           np.array([[0.0,   0.0,   ROOT2], [0.0,  0.0,   0.0], [0.0,   0.0,   0.0]]),
           np.array([[0.0,   0.0,   0.0], [-2 / 3, 0.0,  0.0], [0.0, 0.4714045207910317, 0.0]]),
           np.array([[0.0, -2 / 3,  0.0], [0.0,   0.0, 0.4714045207910317], [0.0, 0.0, 0.0]]),
           np.array([[1 / 3, 0.0,   0.0], [0.0, -2 / 3, 0.0], [0.0,   0.0,   1 / 3]])]
# fmt: on

# sqrt(hdot(B{n},B{n})) as printed by MATLAB for nlevels = 3
NORMS_3 = [1.7320508075688772, 1.7320508075688774, 1.7320508075688774,
           1.4142135623730951, 1.4142135623730954, 1.4142135623730951,
           0.81649658092772603, 0.81649658092772603, 0.81649658092772603]  # fmt: skip

# MATLAB R2025b, diag(boson_ortho(8){64}) to 17 significant figures. The last,
# most reduced monomial is exactly diagonal in the R2025b dump, so eight
# numbers pin it; it is also where MGS and CGS separate most widely
ORTHO_8_LAST_DIAGONAL = [-1.4685314685303652, 10.279720279719612,
                         -30.839160839162133, 51.398601398601073,
                         -51.398601398601713, 30.839160839161678,
                         -10.279720279720053, 1.4685314685308555]  # fmt: skip


def classical_gram_schmidt(nlevels) -> list:
    """The forbidden rewrite: every projection taken against the ORIGINAL.

    This is what the vectorised numpy form computes -- all the projection
    coefficients against the untouched B[n], subtracted in one go. It spans
    the same space and is orthogonal to within its own error, which is why no
    property test can tell it from the real thing.
    """

    b = boson_mono(nlevels)
    out: list = []
    for n in range(len(b)):
        reduced = b[n].copy()
        for k in range(n):
            reduced = reduced - out[k] * (hdot(out[k], b[n]) / hdot(out[k], out[k]))
        out.append(reduced)
    return out


class TestAgainstMatlab:
    """Element for element against the R2025b print-out."""

    @pytest.mark.parametrize('position', range(4))
    def test_two_level_mode(self, position):
        got = boson_ortho(2)[position].toarray()
        assert np.allclose(got, ORTHO_2[position], rtol=0, atol=1e-14)

    @pytest.mark.parametrize('position', range(9))
    def test_three_level_mode(self, position):
        got = boson_ortho(3)[position].toarray()
        assert np.allclose(got, ORTHO_3[position], rtol=0, atol=1e-14)


class TestOrthogonality:
    """The property the function exists to establish."""

    @pytest.mark.parametrize('nlevels', [2, 3, 4])
    def test_all_pairs_are_orthogonal(self, nlevels):
        b = boson_ortho(nlevels)
        for n in range(len(b)):
            for k in range(len(b)):
                if n != k:
                    assert abs(hdot(b[n], b[k])) < 1e-12, (n, k)

    @pytest.mark.parametrize('nlevels', [2, 3, 4])
    def test_the_input_basis_is_not_already_orthogonal(self, nlevels):
        # Without this, the test above would pass for a function that
        # returned boson_mono() untouched.
        b = boson_mono(nlevels)
        overlaps = [abs(hdot(b[n], b[k])) for n in range(len(b)) for k in range(len(b)) if n != k]
        assert max(overlaps) > 0.5


class TestNormalisationIsAbsent:
    """Upstream orthogonalises without normalising, on purpose."""

    def test_norms_match_matlab(self):
        b = boson_ortho(3)
        got = [float(np.sqrt(hdot(m, m)).real) for m in b]
        assert np.allclose(got, NORMS_3, rtol=0, atol=1e-14)

    def test_no_element_has_unit_norm_by_accident(self):
        # If boson_ortho normalised, every entry here would be 1.0 and
        # bos_product_table would double-apply its own division.
        b = boson_ortho(3)
        norms = np.array([float(np.sqrt(hdot(m, m)).real) for m in b])
        assert np.count_nonzero(np.isclose(norms, 1.0, atol=1e-12)) == 0


class TestSpan:
    """Gram-Schmidt must not lose the space it started from."""

    @pytest.mark.parametrize('nlevels', [2, 3, 4])
    def test_rank_is_preserved(self, nlevels):
        flat = np.array([m.toarray().ravel() for m in boson_ortho(nlevels)])
        assert np.linalg.matrix_rank(flat) == nlevels**2

    def test_first_element_is_untouched(self):
        # n = 0 has no predecessors, so it must come through unchanged.
        assert np.allclose(boson_ortho(4)[0].toarray(), boson_mono(4)[0].toarray())


class TestModifiedGramSchmidt:
    """MGS, not CGS. The two only separate at a level count no other test uses.

    KEEP: baabf269b3ca5b19ed1396 forbids the vectorised classical rewrite.
    These are the assertions that make the tag enforceable.
    """

    def test_last_monomial_matches_matlab_at_eight_levels(self):
        # atol is 1e-10: boson_ortho sits 1.087e-12 from R2025b and classical
        # Gram-Schmidt sits 3.769e-09 from it, so this passes for one
        # algorithm and fails for the other with ~90x and ~38x of margin.
        last = boson_ortho(8)[63].toarray()
        assert np.allclose(np.diag(last), ORTHO_8_LAST_DIAGONAL, rtol=0, atol=1e-10)

    def test_the_classical_form_fails_that_same_assertion(self):
        # Guards the test above against passing for the wrong reason: if the
        # tolerance were loose enough to admit CGS, this would fail.
        last = classical_gram_schmidt(8)[63].toarray()
        assert not np.allclose(np.diag(last), ORTHO_8_LAST_DIAGONAL, rtol=0, atol=1e-10)

    def test_the_port_is_not_computing_the_classical_form(self):
        # Stated without reference to MATLAB, so it still bites if the
        # reference numbers above are ever regenerated wrongly.
        mgs = np.array([m.toarray() for m in boson_ortho(8)])
        cgs = np.array([m.toarray() for m in classical_gram_schmidt(8)])
        assert np.abs(mgs - cgs).max() > 1e-10

    def test_the_two_forms_agree_at_the_level_counts_used_elsewhere(self):
        # And this is why the rest of the file cannot see the difference.
        for nlevels in [2, 3, 4]:
            mgs = np.array([m.toarray() for m in boson_ortho(nlevels)])
            cgs = np.array([m.toarray() for m in classical_gram_schmidt(nlevels)])
            assert np.abs(mgs - cgs).max() < 1e-14

    def test_modified_is_the_more_orthogonal_of_the_two(self):
        # 2.078e-11 for MGS against 5.391e-07 for CGS, measured at nlevels 8.
        for basis, bound in [(boson_ortho(8), 1e-9), (classical_gram_schmidt(8), None)]:
            flat = np.array([m.toarray().ravel() for m in basis])
            gram = np.conj(flat) @ flat.T
            worst = np.abs(gram - np.diag(np.diag(gram))).max()
            if bound is None:
                assert worst > 1e-9
            else:
                assert worst < bound


class TestGrumble:
    """Rejections, matching boson_ortho.m's grumble."""

    @pytest.mark.parametrize('bad', [0, -1, 2.5, 'two', None, [2], np.array([2, 3])])
    def test_rejected(self, bad):
        with pytest.raises(ValueError, match='nlevels must be a positive integer'):
            boson_ortho(bad)

    @pytest.mark.parametrize('bad', [float('inf'), -float('inf'), float('nan')])
    def test_non_finite_rejected(self, bad):
        # mod(Inf,1) is NaN in MATLAB, so boson_ortho.m's grumble fires and
        # R2025b answers 'nlevels must be a positive integer.'.
        with pytest.raises(ValueError, match='nlevels must be a positive integer'):
            boson_ortho(bad)


class TestScalarIsNumelOne:
    """MATLAB's isscalar is numel(x)==1, so a 1x1 array is a legal scalar."""

    @pytest.mark.parametrize('one_by_one', [np.array([3]), np.array([[3]]), np.array(3), np.array([3.0])])
    def test_size_one_array_gives_the_matlab_basis(self, one_by_one):
        # R2025b: boson_ortho([3]) returns nine matrices. Checked against the
        # MATLAB print-out rather than against boson_ortho(3), so the coerced
        # value is proved to have reached the BODY.
        got = boson_ortho(one_by_one)
        assert len(got) == 9
        for position in range(9):
            assert np.allclose(got[position].toarray(), ORTHO_3[position], rtol=0, atol=1e-14)
