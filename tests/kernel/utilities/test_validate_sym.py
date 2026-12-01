"""Tests for kernel/utilities/validate_sym.py.

Target: src/spintropy/kernel/utilities/validate_sym.py

`validate_sym.m` raises one of three errors when the interaction data does not
have the declared permutation symmetry, and each names spins by MATLAB's
1-based numbers. `bas['sym_spins']` holds 0-based indices here, so
`validate_sym` prints each index plus one, and every expected message below is
the one `validate_sym.m` raised in MATLAB R2025b for the same system, character
for character. The spins compared are the second and third, so a body that
printed the bare index would print 1 and 2, and the coupling message would name a
spin 0.

The three systems: three protons with S2 declared on the last two, whose
couplings to the first differ; the same protons with Zeeman shifts that differ
instead; and a proton beside two electrons whose giant-spin coefficients
differ. A fourth, fully symmetric, system passes and reports.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from spintropy import create, validate_sym

# S2 on the second and third spins, as 0-based indices
BAS = {'sym_group': ['S2'], 'sym_spins': [[1, 2]]}

# The error messages validate_sym.m raised in MATLAB R2025b for the three systems below
MATLAB_COUPLING_MESSAGE = (
    'the interaction between spins 2 and 1 is not preserved by the S2 symmetry; it differs from the interaction '
    'between spins 3 and 1; the condition enforced is componentwise identity in the laboratory frame, because '
    'symmetry.m permutes spin labels without rotating it.'
)
MATLAB_ZEEMAN_MESSAGE = (
    'spins 2 and 3 are declared symmetric under S2, but their Zeeman interaction tensors are not identical.'
)
MATLAB_GIANT_MESSAGE = (
    'spins 2 and 3 are declared symmetric under S2, but their giant-spin interactions are not identical.'
)


def three_protons(shifts, couplings):
    """Three protons at 14.1 T with the given shifts in ppm and scalar couplings in Hz, keyed by 0-based pair."""

    scalar = [[None] * 3 for _ in range(3)]
    for (row, col), value in couplings.items():
        scalar[row][col] = value
    inter = {'zeeman': {'scalar': list(shifts)}, 'coupling': {'scalar': scalar}}
    return create({'magnet': 14.1, 'isotopes': ['1H', '1H', '1H'], 'output': 'hush'}, inter)


def test_a_coupling_mismatch_names_matlabs_spin_numbers():
    """J(1,2)=7 Hz and J(1,3)=5 Hz in MATLAB's numbering: the S2 image of the pair 2-1 is 3-1."""

    spin_system = three_protons([1.0, 2.0, 2.0], {(0, 1): 7.0, (0, 2): 5.0})

    with pytest.raises(ValueError) as excinfo:
        validate_sym(spin_system, BAS)

    assert str(excinfo.value) == MATLAB_COUPLING_MESSAGE


def test_a_zeeman_mismatch_names_matlabs_spin_numbers():
    """Shifts of 2.0 and 2.5 ppm on the two spins the group permutes."""

    spin_system = three_protons([1.0, 2.0, 2.5], {})

    with pytest.raises(ValueError) as excinfo:
        validate_sym(spin_system, BAS)

    assert str(excinfo.value) == MATLAB_ZEEMAN_MESSAGE


def test_a_giant_spin_mismatch_names_matlabs_spin_numbers():
    """Two electrons whose rank 1 giant-spin coefficients differ in their last element."""

    inter = {
        'zeeman': {'scalar': [1.0, 2.0, 2.0]},
        'giant': {
            'coeff': [None, [np.array([1e5, 2e5, 3e5])], [np.array([1e5, 2e5, 4e5])]],
            'euler': [None, [np.zeros(3)], [np.zeros(3)]],
        },
    }
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H', 'E', 'E'], 'output': 'hush'}, inter)

    with pytest.raises(ValueError) as excinfo:
        validate_sym(spin_system, BAS)

    assert str(excinfo.value) == MATLAB_GIANT_MESSAGE


def test_a_symmetric_system_passes_and_says_so():
    """Equal shifts and equal couplings to the first spin: every check passes and the success line is reported."""

    spin_system = three_protons([1.0, 2.0, 2.0], {(0, 1): 7.0, (0, 2): 7.0})
    sink = io.StringIO()
    spin_system['sys']['output'] = sink

    validate_sym(spin_system, BAS)

    assert 'declared permutation symmetry is consistent with the interaction data.' in sink.getvalue()


# The messages validate_sym.m raised in MATLAB R2025b for the S3 and the four-spin S2 systems below
MATLAB_S3_COUPLING_MESSAGE = (
    'the interaction between spins 1 and 2 is not preserved by the S3 symmetry; it differs from the interaction '
    'between spins 2 and 3; the condition enforced is componentwise identity in the laboratory frame, because '
    'symmetry.m permutes spin labels without rotating it.'
)
MATLAB_FAR_ZEEMAN_MESSAGE = (
    'spins 2 and 4 are declared symmetric under S2, but their Zeeman interaction tensors are not identical.'
)
MATLAB_FAR_COUPLING_MESSAGE = (
    'the interaction between spins 2 and 1 is not preserved by the S2 symmetry; it differs from the interaction '
    'between spins 4 and 1; the condition enforced is componentwise identity in the laboratory frame, because '
    'symmetry.m permutes spin labels without rotating it.'
)

# S2 on the second and fourth of four spins, as 0-based indices
FAR_BAS = {'sym_group': ['S2'], 'sym_spins': [[1, 3]]}


def protons(shifts, couplings):
    """One proton per shift, in ppm, at 14.1 T, with scalar couplings in Hz keyed by 0-based pair."""

    nspins = len(shifts)
    scalar = [[None] * nspins for _ in range(nspins)]
    for (row, col), value in couplings.items():
        scalar[row][col] = value
    inter = {'zeeman': {'scalar': list(shifts)}, 'coupling': {'scalar': scalar}}
    return create({'magnet': 14.1, 'isotopes': ['1H'] * nspins, 'output': 'hush'}, inter)


def test_an_s3_coupling_mismatch_names_the_image_of_each_spin_of_the_pair():
    """The last number is the image of the second spin, which here is not the second spin itself.

    perm_group lists S3's elements class by class, so the first one after the
    identity is the cycle [2 3 1], which sends spin 1 to 2 and spin 2 to 3.
    The first pair it does not preserve is 1-2 (7 Hz), whose image 2-3 carries
    5 Hz, so validate_sym.m names spins 1 and 2, then 2 and 3. Printing the
    second spin's own number in place of its image's prints '2 and 2'.
    """

    spin_system = protons([2.0, 2.0, 2.0], {(0, 1): 7.0, (0, 2): 7.0, (1, 2): 5.0})

    with pytest.raises(ValueError) as excinfo:
        validate_sym(spin_system, {'sym_group': ['S3'], 'sym_spins': [[0, 1, 2]]})

    assert str(excinfo.value) == MATLAB_S3_COUPLING_MESSAGE


def test_a_zeeman_mismatch_between_spins_two_apart_names_both():
    """S2 on spins 2 and 4 of four, whose shifts differ: the message names 2 and 4, not 1 and 3."""

    spin_system = protons([1.0, 2.0, 3.0, 2.5], {})

    with pytest.raises(ValueError) as excinfo:
        validate_sym(spin_system, FAR_BAS)

    assert str(excinfo.value) == MATLAB_FAR_ZEEMAN_MESSAGE


def test_a_coupling_mismatch_between_spins_two_apart_names_the_image_of_the_symmetric_spin():
    """S2 on spins 2 and 4 of four: J(1,2)=7 Hz against J(1,4)=5 Hz, so the pair 2-1 maps to 4-1."""

    spin_system = protons([1.0, 2.0, 3.0, 2.0], {(0, 1): 7.0, (0, 3): 5.0})

    with pytest.raises(ValueError) as excinfo:
        validate_sym(spin_system, FAR_BAS)

    assert str(excinfo.value) == MATLAB_FAR_COUPLING_MESSAGE
