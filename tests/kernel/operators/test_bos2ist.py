"""Parity tests for kernel/operators/bos2ist.py.

Ground truth is MATLAB R2025b on three product specifications, plus upstream's
own regression assertion in `tests/kernel/test_operator_expansion_suite.m`:
`bos2ist('CAN',3)` must reconstruct `W.c*W.a*W.n`.

The product is formed LEFT TO RIGHT and the operators do not commute, so the
ordering of the loop is the whole of the function. TestOrderMatters pins it by
showing that reversing the specification gives a different operator; without
that, a body that folded the product the other way round would still return a
plausible-looking expansion of a plausible-looking matrix.

The grumble here is a deliberate divergence: `if ~char(prod_spec)` in the `.m`
is unreachable for any ordinary string, so it never catches the wrong TYPE it
claims to guard against. `bos2ist` raises instead.

Coverage: SCOPE31-PARTIAL — pins the states and coefficients against MATLAB,
the product order, the empty specification, and both grumble branches.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from spintropy import bos2ist, human2opspec, irr_sph_ten, weyl

# bos2ist('CAN', 3) through MATLAB R2025b
CAN_3_STATES = [0, 2, 6]
CAN_3_COEFFS = [1.666666666666667, -2.0000000000000004, 0.81649658092772626]

# bos2ist('CCANAA', 5) through MATLAB R2025b
CCANAA_5_STATES = [1, 5, 11, 19]


def reconstruct(nlevels, states, coeffs):
    """Sum coeffs[n] * T[states[n]], the identity upstream asserts."""
    t = irr_sph_ten(nlevels)
    out = np.zeros((nlevels, nlevels), dtype=complex)
    for n in range(len(states)):
        out = out + coeffs[n] * t[states[n]].toarray()
    return out


def explicit_product(prod_spec, nlevels):
    """The operator product built directly from weyl(), as commutation_7.m does."""
    w = weyl(nlevels)
    out = np.eye(nlevels, dtype=complex)
    for letter in prod_spec:
        out = out @ w[{'C': 'c', 'A': 'a', 'N': 'n'}[letter]].toarray()
    return out


class TestAgainstMatlab:
    """State list and coefficients against the R2025b print-out."""

    def test_can_three_states(self):
        states, _ = bos2ist('CAN', 3)
        assert states.tolist() == CAN_3_STATES

    def test_can_three_coeffs(self):
        _, coeffs = bos2ist('CAN', 3)
        assert np.allclose(coeffs, CAN_3_COEFFS, rtol=0, atol=1e-13)

    def test_ccanaa_five_states(self):
        states, _ = bos2ist('CCANAA', 5)
        assert states.tolist() == CCANAA_5_STATES


class TestUpstreamRegressionIdentity:
    """`bos2ist(spec, n)` must expand exactly the product weyl() builds."""

    @pytest.mark.parametrize(
        'prod_spec,nlevels',
        [('CAN', 3), ('CA', 3), ('AC', 3), ('CCAA', 4), ('N', 4), ('CCANAA', 5), ('ACCA', 6), ('CCAAA', 6)],
    )
    def test_reconstruction(self, prod_spec, nlevels):
        states, coeffs = bos2ist(prod_spec, nlevels)
        rebuilt = reconstruct(nlevels, states, coeffs)
        assert np.allclose(rebuilt, explicit_product(prod_spec, nlevels), rtol=0, atol=1e-11)


class TestOrderMatters:
    """The ladder operators do not commute, so the loop order is the function."""

    def test_ca_and_ac_differ(self):
        ca_states, ca_coeffs = bos2ist('CA', 4)
        ac_states, ac_coeffs = bos2ist('AC', 4)
        different_states = ca_states.tolist() != ac_states.tolist()
        different_coeffs = ca_states.shape == ac_states.shape and not np.allclose(ca_coeffs, ac_coeffs, atol=1e-9)
        assert different_states or different_coeffs

    def test_ca_is_the_number_operator(self):
        # A.c @ A.a == A.n exactly, by weyl's normalisation.
        states, coeffs = bos2ist('CA', 4)
        assert np.allclose(reconstruct(4, states, coeffs), weyl(4)['n'].toarray(), rtol=0, atol=1e-12)

    def test_reversing_a_long_specification_changes_the_operator(self):
        forward = explicit_product('CCANAA', 5)
        backward = explicit_product('AANACC', 5)
        assert not np.allclose(forward, backward, atol=1e-9)


class TestEmptySpecification:
    """`speye` is the seed, so an empty product is the identity."""

    def test_empty_string_gives_the_unit_state(self):
        states, coeffs = bos2ist('', 3)
        assert states.tolist() == [0]
        assert coeffs[0] == pytest.approx(1.0)


class TestGrumble:
    """Rejections, including the one that diverges from the `.m`."""

    @pytest.mark.parametrize('bad', ['X', 'c', 'a', 'n', 'CAX', ' '])
    def test_unknown_operator_letter_rejected(self, bad):
        # The switch is case-sensitive upstream, so lowercase must bomb out.
        with pytest.raises(ValueError, match='unknown operator specification'):
            bos2ist(bad, 3)

    @pytest.mark.parametrize('bad', [['C', 'A'], 3, None, np.array(['C'])])
    def test_non_string_specification_rejected(self, bad):
        # The `.m` check `if ~char(prod_spec)` is unreachable for any
        # ordinary input; this one actually fires.
        with pytest.raises(ValueError, match='prod_spec must be a character string'):
            bos2ist(bad, 3)

    @pytest.mark.parametrize('bad', [0, -1, 'three', None, [3], np.array([3, 4])])
    def test_bad_nlevels_rejected(self, bad):
        with pytest.raises(ValueError, match='nlevels must be a positive real integer'):
            bos2ist('CA', bad)

    def test_non_integer_nlevels_is_caught_downstream_by_weyl(self):
        # bos2ist.m's own grumble omits mod(nlevels,1)~=0, unlike weyl.m's.
        # The error must still arrive, just with weyl's wording.
        with pytest.raises(ValueError, match='nlevels must be a positive real integer'):
            bos2ist('CA', 3.5)

    @pytest.mark.parametrize('bad', [float('inf'), -float('inf'), float('nan')])
    def test_non_finite_nlevels_is_caught_downstream_by_weyl(self, bad):
        # Same route as the fractional case: bos2ist.m's grumble has no
        # finiteness test either, and R2025b answers bos2ist('CA',Inf) with
        # weyl's 'nlevels must be a positive real integer.'.
        with pytest.raises(ValueError, match='nlevels must be a positive real integer'):
            bos2ist('CA', bad)


class TestScalarIsNumelOne:
    """MATLAB's isscalar is numel(x)==1, so a 1x1 array is a legal scalar."""

    @pytest.mark.parametrize('one_by_one', [np.array([3]), np.array([[3]]), np.array(3), np.array([3.0])])
    def test_size_one_array_gives_the_matlab_expansion(self, one_by_one):
        # R2025b: bos2ist('CA',[3]) gives states [0 2]. The coerced value has
        # to reach the BODY, which uses nlevels to size the seed identity.
        states, _ = bos2ist('CA', one_by_one)
        assert states.tolist() == [0, 2]

    @pytest.mark.parametrize('one_by_one', [np.array([3]), np.array([[3]]), np.array(3), np.array([3.0])])
    def test_size_one_array_gives_the_matlab_coefficients(self, one_by_one):
        # Against the R2025b print-out for bos2ist('CAN',3), so this compares
        # the widened path with MATLAB rather than with bos2ist's own
        # bare-integer path.
        states, coeffs = bos2ist('CAN', one_by_one)
        assert states.tolist() == CAN_3_STATES
        assert np.allclose(coeffs, CAN_3_COEFFS, rtol=0, atol=1e-14)


class TestReachedFromHuman2opspec:
    """human2opspec handles 'E' and 'BL<n>' itself, and only the rest reaches this function."""

    @staticmethod
    def _spy(monkeypatch):
        module = importlib.import_module('spintropy.kernel.utilities.human2opspec')
        calls = []

        def recording_bos2ist(*args):
            calls.append(args)
            return bos2ist(*args)

        monkeypatch.setattr(module, 'bos2ist', recording_bos2ist)
        return calls

    SYSTEM = {'comp': {'nspins': 1, 'types': ['C'], 'mults': np.array([3]), 'isotopes': ['C3']}}

    def test_a_product_specification_reaches_it(self, monkeypatch):
        calls = self._spy(monkeypatch)
        opspecs, coeffs = human2opspec(self.SYSTEM, ['CAN'], [0])
        assert calls == [('CAN', 3)]
        assert [spec[0] for spec in opspecs] == CAN_3_STATES
        assert np.allclose(np.ravel(coeffs), CAN_3_COEFFS, rtol=0, atol=1e-14)

    @pytest.mark.parametrize('operator', ['E', 'BL1', 'BL3'])
    def test_the_unit_and_the_level_projectors_do_not(self, monkeypatch, operator):
        calls = self._spy(monkeypatch)
        human2opspec(self.SYSTEM, [operator], [0])
        assert calls == []
