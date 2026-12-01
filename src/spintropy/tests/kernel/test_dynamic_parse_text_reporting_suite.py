"""
Tests deterministic parsing, text, and safe reporting utilities. Syntax:

    test_dynamic_parse_text_reporting_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks operator-specification parsing, isotope predicates,
label lookup, silent reporting calls, and polyadic text diagnostics.

Translated from test_dynamic_parse_text_reporting_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import (
    Polyadic,
    banner,
    human2opspec,
    idxof,
    iselectron,
    isnucleus,
    polinfo,
    report,
    summary_coordinates,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_parse_text_reporting_suite(capsys: pytest.CaptureFixture[str]) -> None:
    """deterministic parsing and silent reporting helpers must preserve documented text and metadata semantics."""

    # Build a small spin-system descriptor for parsing helpers
    spin_system = local_parse_spin_system()

    # Check isotope and spin-label parsing into single-spin opspecs
    # DIV: 51e81756dba005341f264a
    opspecs, coeffs = human2opspec(spin_system, 'Lz', 'nuclei')
    test_true(
        'human2opspec nuclei Lz',
        np.array_equal(opspecs, [np.array([2, 0, 0]), np.array([0, 0, 2])])
        and np.array_equal(coeffs, np.array([1.0, 1.0])),
        'nuclei must select non-electron spins and Lz must map to IST index two',
    )

    # Check product-operator parsing and Lx expansion coefficients
    # DIV: 016e089ed3a388bd4f34a8
    prod_ops, prod_coeffs = human2opspec(spin_system, ['Lx', 'Lz'], [0, 2])
    test_true(
        'human2opspec product opspecs',
        np.array_equal(prod_ops, [np.array([1, 0, 2]), np.array([3, 0, 2])]),
        'Lx on spin one expands into L+ and L- terms while Lz remains on spin three',
    )
    # DIV: 4cbf3e8eed9bf44e0c5e91
    test_close(
        'human2opspec Lx coefficients',
        prod_coeffs,
        np.array([-np.sqrt(2), np.sqrt(2)]) / 2,
        1e-15,
        1e-15,
        'Spinach spherical tensor convention gives Lx=(L+ + L-)/2',
    )

    # Check label lookup against a unique label list
    sys: dict = {}
    sys['isotopes'] = spin_system['comp']['isotopes']
    sys['labels'] = spin_system['comp']['labels']
    # DIV: c3e795ab858a4afc854683
    test_close(
        'idxof label lookup',
        idxof(sys, 'carbon'),
        2,
        1e-15,
        1e-15,
        'idxof must return the one-based spin index matching the requested label',
    )

    # Check electron and nucleus isotope predicates
    test_true(
        'isnucleus proton',
        isnucleus('1H'),
        'ordinary isotope specifications must be classified as nuclei',
    )
    test_true(
        'iselectron electron',
        iselectron('E'),
        'the electron particle specification must be classified as an electron',
    )
    test_true(
        'isnucleus electron false',
        not isnucleus('E'),
        'electron specifications must not be classified as nuclei',
    )

    # Check that hush-mode report is side-effect-free on the console
    # DIV: 5fda2366922c0c19e111fd
    capsys.readouterr()
    report(spin_system, 'hidden message')
    report_text = capsys.readouterr().out
    test_true(
        'report hush output',
        len(report_text) == 0,
        'report must produce no console text when spin_system.sys.output is hush',
    )

    # Check that banner delegates safely through hush-mode report
    capsys.readouterr()
    banner(spin_system, 'basis_banner')
    banner_text = capsys.readouterr().out
    test_true(
        'banner hush output',
        len(banner_text) == 0,
        'banner must complete silently when reporting is hushed',
    )

    # Check that summary can traverse coordinate metadata without printing
    capsys.readouterr()
    summary_coordinates(spin_system, 'coordinate summary')
    summary_text = capsys.readouterr().out
    test_true(
        'summary hush output',
        len(summary_text) == 0,
        'summary_coordinates must respect hush-mode reporting while reading coordinate metadata',
    )

    # Check polyadic text diagnostics on a small unopened Kronecker product
    capsys.readouterr()
    polinfo(Polyadic([[sps.eye(2, format='csc'), sps.csc_matrix(np.array([[1.0]]))]]))
    info_text = capsys.readouterr().out
    test_true(
        'polinfo shape output',
        ('polyadic [2x2]' in info_text) and ('matrix 1 [2x2]' in info_text) and ('matrix 2 [1x1]' in info_text),
        'polinfo must describe the unopened polyadic size and its matrix cores',
    )


# Small spin-system descriptor for the parsing, reporting and summary helpers
def local_parse_spin_system() -> dict:
    """Build a small spin-system descriptor for the parsing helpers."""

    # Create quiet system output settings
    spin_system: dict = {'sys': {}, 'comp': {}, 'inter': {}}
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['disable'] = []

    # Define three simple spin particles
    spin_system['comp']['nspins'] = 3
    spin_system['comp']['isotopes'] = ['1H', 'E', '13C']
    spin_system['comp']['labels'] = ['proton', 'electron', 'carbon']
    spin_system['comp']['types'] = ['S', 'S', 'S']
    spin_system['comp']['mults'] = [2, 2, 2]

    # Attach coordinates for summary traversal
    spin_system['inter']['coordinates'] = [
        np.array([0, 0, 0]),
        np.array([1, 0, 0]),
        np.array([0, 1, 0]),
    ]

    return spin_system
