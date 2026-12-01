"""Parity tests for isnucleus / iselectron spec validation.

Both MATLAB grumbles end with ``[~,~]=spin(spin_spec);``, so an unparseable
particle specification is rejected. Without that check, ``isnucleus('15Nx')``
would silently return True. ``_grumble`` fires unconditionally, as MATLAB's
grumble does.
"""

from __future__ import annotations

import pytest

from spintropy import iselectron, isnucleus


class TestClassificationUnchanged:
    """Valid specs must classify exactly as MATLAB does."""

    @pytest.mark.parametrize(
        'spec, expected',
        [
            ('1H', True),
            ('15N', True),
            ('13C', True),
            # 'T' is in the first-character set, so a transmon spec is a non-nucleus
            ('T3', False),
            ('E', False),
            ('E3', False),
            ('G', False),
            ('M', False),
            # 'N' (the neutron) is in the exact-match set
            ('N', False),
        ],
    )
    def test_isnucleus(self, spec, expected):
        assert isnucleus(spec) is expected

    @pytest.mark.parametrize(
        'spec, expected',
        [
            ('E', True),
            ('E3', True),
            ('1H', False),
            ('15N', False),
            ('G', False),
        ],
    )
    def test_iselectron(self, spec, expected):
        assert iselectron(spec) is expected


class TestInvalidSpecsNowRaise:
    """MATLAB's spin() validation must reject unparseable specs."""

    @pytest.mark.parametrize('fn', [isnucleus, iselectron])
    def test_unknown_isotope(self, fn):
        with pytest.raises(ValueError, match='15Nx - unknown isotope.'):
            fn('15Nx')

    @pytest.mark.parametrize('fn', [isnucleus, iselectron])
    @pytest.mark.parametrize('spec', ['T', 'C', 'V', 'Q'])
    def test_bare_letters_are_not_valid_specs(self, fn, spec):
        """Bare 'T'/'C'/'V' are rejected by MATLAB's spin(), so they must be
        rejected here too. For these four letters isnucleus's
        first-character set is therefore reached only with a level count
        attached, as in 'T3'; bare 'E' is a valid spec and does reach it.
        Preserving the quirk is the point of a faithful port."""
        with pytest.raises(ValueError, match='unknown isotope.'):
            fn(spec)

    @pytest.mark.parametrize('fn', [isnucleus, iselectron])
    def test_non_string_still_rejected(self, fn):
        with pytest.raises(ValueError, match='spin_spec must be a character string.'):
            fn(123)


class TestFiresInTheDefaultConfiguration:
    """The check must be live with no fixture, or it is not a check.

    It guards against a switch that turns the validation off by default
    coming back.
    """

    def test_a_malformed_spec_is_rejected_without_any_fixture(self):
        with pytest.raises(ValueError, match='unknown isotope.'):
            isnucleus('15Nx')
