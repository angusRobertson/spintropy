"""Tests of isnucleus(): a nucleus is a valid specification that begins with its mass number.

The expected verdicts are MATLAB Spinach's, for every name of the isotope table
and for the special names, from ``tests/reference_data/spin_reference.json``.
The rule the verdict follows is stated independently: of the names spin()
accepts, exactly the table's nuclide rows are nuclei.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from _reference import load_reference
from spintropy import isnucleus, spin

REFERENCE = load_reference('spin_reference')

# MATLAB's digit class takes these two as mode names; spin() refuses them here
NON_ASCII_DIGIT_NAMES = ['C٣', 'E٣']


class TestVerdictsAgainstMatlab:
    """Every name MATLAB's spin() answers."""

    def test_every_answered_name(self):
        wrong = []
        for name, (_, _, verdict, _) in REFERENCE['answered'].items():
            if name in NON_ASCII_DIGIT_NAMES:
                continue
            if isnucleus(name) is not verdict:
                wrong.append(name)
        assert wrong == []
        assert len(REFERENCE['answered']) > 1250

    def test_the_verdict_is_a_python_bool(self):
        assert type(isnucleus('13C')) is bool
        assert type(isnucleus('E')) is bool

    def test_nuclei_are_exactly_the_tables_nuclide_rows(self):
        """Independent of the first-character rule: the table's own kind column says which rows are nuclides."""
        _, _, table = spin('table', compute_data=True)
        assert table is not None
        kind_of = dict(zip(table['isotope'], table['kind']))
        nuclei = [name for name in REFERENCE['answered'] if name in kind_of and kind_of[name] == 'nuclide']
        others = [name for name in REFERENCE['answered'] if name not in NON_ASCII_DIGIT_NAMES and name not in nuclei]
        assert len(nuclei) == 1229 and len(others) > 30
        assert all(isnucleus(name) for name in nuclei)
        assert not any(isnucleus(name) for name in others)

    @pytest.mark.parametrize(
        'name',
        ['E+', 'M+', 'anti1H', 'antiN', 'Lambda', 'Omega-', 'antiOmega-', 'Sigma+', 'Xi0', 'antiXi-'],
    )
    def test_physical_particles_are_not_nuclei(self, name: str):
        """Their names begin with a letter that the older first-character list did not hold."""
        assert REFERENCE['answered'][name][2] is False
        assert isnucleus(name) is False

    @pytest.mark.parametrize('name', ['E', 'N', 'M', 'G', 'E3', 'E4', 'C3', 'V4', 'T5', 'T10'])
    def test_electrons_neutrons_muons_ghosts_and_modes_are_not_nuclei(self, name: str):
        assert isnucleus(name) is False

    @pytest.mark.parametrize('name', ['1H', '2H', '13C', '15N', '180Ta_m', '118Ag_n', '12C', '4He'])
    def test_nuclei_and_isomers(self, name: str):
        assert isnucleus(name) is True


class TestTheSpecificationIsValidated:
    """isnucleus() passes the specification through spin(), whose refusal comes back unchanged."""

    def test_names_without_usable_data_are_refused_with_spins_message(self):
        wrong = []
        for name in REFERENCE['unavailable'][::20]:
            with pytest.raises(ValueError) as refusal:
                isnucleus(name)
            if str(refusal.value) != name + REFERENCE['unavailable_suffix']:
                wrong.append(name)
        assert wrong == []

    @pytest.mark.parametrize('name', REFERENCE['unknown'])
    def test_unknown_names_are_refused_with_spins_message(self, name: str):
        """Among them '0H', '01H' and '13', which do begin with a digit."""
        with pytest.raises(ValueError) as refusal:
            isnucleus(name)
        assert str(refusal.value) == name + REFERENCE['unknown_suffix']

    @pytest.mark.parametrize('name', sorted(REFERENCE['other_refusals']))
    def test_too_few_levels_and_the_table_selector_are_refused(self, name: str):
        with pytest.raises(ValueError) as refusal:
            isnucleus(name)
        assert str(refusal.value) == REFERENCE['other_refusals'][name]

    @pytest.mark.parametrize('name', NON_ASCII_DIGIT_NAMES)
    def test_a_digit_outside_ascii_is_refused(self, name: str):
        with pytest.raises(ValueError) as refusal:
            isnucleus(name)
        assert str(refusal.value) == name + ' - unknown isotope.'

    def test_the_empty_string_is_refused_by_spin(self):
        assert REFERENCE['bad_inputs_isnucleus']['empty char'] == (
            'isotope specification must be a nonempty character row vector.'
        )
        with pytest.raises(ValueError) as refusal:
            isnucleus('')
        assert str(refusal.value) == 'isotope specification must be a nonempty character row vector.'

    @pytest.mark.parametrize('spec', [1, 1.5, None, True, ['1H'], ('1H',), b'1H', np.array(['1H'])])
    def test_anything_but_a_string_is_refused(self, spec: Any):
        assert REFERENCE['bad_inputs_isnucleus']['double 1'] == 'spin_spec must be a character string.'
        with pytest.raises(ValueError) as refusal:
            isnucleus(spec)
        assert str(refusal.value) == 'spin_spec must be a character string.'
