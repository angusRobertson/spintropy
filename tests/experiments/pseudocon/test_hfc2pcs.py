"""Tests for src/spintropy/experiments/pseudocon/hfc2pcs.py: both outputs, against MATLAB and against closed forms.

`hfc2pcs.m` returns the isotropic pseudocontact shift and the shift tensor it is the third of the trace of. Since
upstream's `cfac4a51` (#673) the tensor is the rank-two part of the hyperfine tensor times the WHOLE susceptibility
tensor: only the hyperfine tensor loses its trace, which is the contact part. Before it the susceptibility lost its
trace too, so the tensor carried no term from an isotropic susceptibility, while the scalar was the same either way,
because the trace of a traceless symmetric matrix times a multiple of the unit matrix is zero.

Ground truth, in order of weight:

1. MATLAB R2025b running `hfc2pcs.m` with that fix, on five inputs: one hyperfine tensor with a trace, against a
   susceptibility with a trace (for 1H, 13C and 15N), the same susceptibility with its trace removed, and an
   isotropic one. Every MATLAB number below is the IEEE double MATLAB returned, written as the sixteen hex digits
   `num2hex` printed, so no decimal rounding stands between the two languages.
2. Closed forms that hold whatever the port does: for a susceptibility `c` times the unit matrix the tensor is `c`
   times the traceless part of the hyperfine tensor, in the units the header gives; the scalar is the third of the
   tensor's trace; the scalar does not see the trace of either tensor; the tensor does not see the trace of the
   hyperfine tensor, and follows the trace of the susceptibility linearly.

The contract is covered too: what `_grumble` refuses, the two outputs and their types, and inputs left as they were.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from spintropy import hfc2pcs, spin


def _double(hex_digits: str) -> float:
    """The IEEE double whose sixteen hex digits MATLAB's num2hex printed."""
    return struct.unpack('>d', bytes.fromhex(hex_digits))[0]


def _matrix(rows: list[list[str]]) -> np.ndarray:
    """A matrix from num2hex digits, row by row."""
    return np.array([[_double(element) for element in row] for row in rows])


# The hyperfine tensor of every case, Gauss: symmetric, trace 2.9
HFC = np.array([[1.5, 0.2, -0.3], [0.2, -0.7, 0.4], [-0.3, 0.4, 2.1]])

# The susceptibility tensor, cubic Angstrom: symmetric, trace 0.23
CHI = np.array([[0.12, 0.03, -0.05], [0.03, -0.20, 0.07], [-0.05, 0.07, 0.31]])

# The same susceptibility with its trace removed, and an isotropic one
CHI_TRACELESS = CHI - (np.trace(CHI) / 3) * np.eye(3)
CHI_ISOTROPIC = 0.5 * np.eye(3)

# name: (chi, isotope, pcs, pcs_tensor), the last two as MATLAB R2025b returned them
# fmt: off
MATLAB_CASES = {
    '1H, chi with a trace': (
        CHI, '1H', _double('4088e0796a22e6e1'),
        _matrix([['406df841a42603fd', 'c05fbb90cbec043b', 'c072a0d5799b249d'],
                 ['c060380b6dea6891', '40903085d7eb6008', 'c01e1657fc2226b6'],
                 ['c06c711f2c58480f', 'c03b443fbc7ef26f', '4091612812c439ca']]),
    ),
    '1H, chi traceless': (
        CHI_TRACELESS, '1H', _double('4088e0796a22e6e0'),
        _matrix([['405f1b19a155f8c3', 'c06545cc354424f8', 'c06d25a53c4114f2'],
                 ['c065a00f3d388b6c', '4095d2347a876eff', 'c0578174bcfaadd3'],
                 ['c0645519756313c8', 'c05c711f2c58480b', '408b19a0152f1788']]),
    ),
    '13C, chi with a trace': (
        CHI, '13C', _double('40a8bac6d8cc7cad'),
        _matrix([['408dcad75de02d5f', 'c07f8b7a9fa211ee', 'c092849af291ddf5'],
                 ['c0801f77902b037a', '40b017fd602383f0', 'c03de8c01dfe2c1c'],
                 ['c08c46059c5a452a', 'c05b1aee1b2e5755', '40b146d1f9533169']]),
    ),
    '15N, chi with a trace': (
        CHI, '15N', _double('c0beae7a4e747407'),
        _matrix([['c0a27b3d940bb0b7', '4093918c7ea2f75a', '40a6f994d527a175'],
                 ['409400df42df7a02', 'c0c3f7985d2fc474', '40528dcb5f6b1c2d'],
                 ['40a18a0a4033404e', '4070d0804e791123', 'c0c56f4fb37bfd68']]),
    ),
    '1H, chi isotropic': (
        CHI_ISOTROPIC, '1H', _double('0000000000000000'),
        _matrix([['40878174bcfaadcc', '4071a1178dbc025a', 'c07a71a3549a0385'],
                 ['4071a1178dbc025a', 'c0a25d2333a3d7c9', '4081a1178dbc025a'],
                 ['c07a71a3549a0385', '4081a1178dbc025a', '4098f98c08ca58ac']]),
    ),
}
# fmt: on

# Two products and a division separate the languages, so a few units in the last place; the smallest
# element of a tensor is three orders below its largest, and is compared on the largest one's scale
RELATIVE = 1e-12


def _traceless(matrix: np.ndarray) -> np.ndarray:
    """A symmetric matrix with its trace removed, which is its rank-two part."""
    return matrix - (np.trace(matrix) / 3) * np.eye(3)


def _ppm_per_gauss_cubic_angstrom(isotope: str) -> float:
    """What the header's units give: Gauss times cubic Angstrom into ppm, for one nucleus."""
    gamma_n = spin(isotope)[1]
    hbar = 1.05457173e-34
    mu0 = 4 * np.pi * 1e-7
    return 1e6 / (4 * np.pi) / (1e4 * gamma_n * hbar * mu0 / (4 * np.pi * 1e-30))


# ---------------------------------------------------------------------------
# Against MATLAB
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('name', list(MATLAB_CASES))
def test_the_shift_tensor_is_matlabs(name):
    """The second output, element for element. Four of the five cases have a susceptibility with a trace."""
    chi, isotope, _, matlab_tensor = MATLAB_CASES[name]
    _, pcs_tensor = hfc2pcs(HFC, chi, isotope)
    scale = np.abs(matlab_tensor).max()
    np.testing.assert_allclose(pcs_tensor, matlab_tensor, rtol=0, atol=RELATIVE * scale)


@pytest.mark.parametrize('name', list(MATLAB_CASES))
def test_the_isotropic_shift_is_matlabs(name):
    """The first output. For the isotropic susceptibility MATLAB returns exactly zero, so the scale is the tensor's."""
    chi, isotope, matlab_pcs, matlab_tensor = MATLAB_CASES[name]
    pcs, _ = hfc2pcs(HFC, chi, isotope)
    scale = np.abs(matlab_tensor).max()
    assert pcs == pytest.approx(matlab_pcs, rel=0, abs=RELATIVE * scale)


def test_the_measured_tensors_differ_by_the_trace_of_the_susceptibility():
    """A check of the table above, not of the port: MATLAB's own tensors for a susceptibility with and without its
    trace differ by a third of that trace times MATLAB's tensor for the unit susceptibility."""
    with_trace = MATLAB_CASES['1H, chi with a trace'][3]
    without_trace = MATLAB_CASES['1H, chi traceless'][3]
    for_half_unit = MATLAB_CASES['1H, chi isotropic'][3]
    expected = (np.trace(CHI) / 3) * (for_half_unit / 0.5)
    np.testing.assert_allclose(with_trace - without_trace, expected, rtol=0, atol=RELATIVE * np.abs(with_trace).max())


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('isotope', ['1H', '13C', '15N'])
def test_an_isotropic_susceptibility_gives_the_traceless_hyperfine_tensor(isotope):
    """For chi = c*1 the tensor is c times the traceless part of A, in ppm: nothing of chi is dropped."""
    c = 0.37
    _, pcs_tensor = hfc2pcs(HFC, c * np.eye(3), isotope)
    expected = c * _ppm_per_gauss_cubic_angstrom(isotope) * _traceless(HFC)
    assert np.abs(expected).max() > 100
    np.testing.assert_allclose(pcs_tensor, expected, rtol=0, atol=RELATIVE * np.abs(expected).max())


def test_the_tensor_is_the_traceless_hyperfine_tensor_times_the_whole_susceptibility():
    """The general closed form, written out for a susceptibility with a trace and off-diagonal elements."""
    _, pcs_tensor = hfc2pcs(HFC, CHI, '1H')
    expected = _ppm_per_gauss_cubic_angstrom('1H') * _traceless(HFC) @ CHI
    np.testing.assert_allclose(pcs_tensor, expected, rtol=0, atol=RELATIVE * np.abs(expected).max())


def test_the_tensor_follows_the_trace_of_the_susceptibility():
    """Adding c*1 to chi adds c times the tensor of the unit susceptibility, which is not zero."""
    c = 0.8
    _, base = hfc2pcs(HFC, CHI, '13C')
    _, shifted = hfc2pcs(HFC, CHI + c * np.eye(3), '13C')
    _, unit = hfc2pcs(HFC, np.eye(3), '13C')
    scale = np.abs(shifted).max()
    assert np.abs(unit).max() > 1e-3 * scale
    np.testing.assert_allclose(shifted - base, c * unit, rtol=0, atol=RELATIVE * scale)


def test_the_isotropic_shift_is_a_third_of_the_trace_of_the_tensor():
    pcs, pcs_tensor = hfc2pcs(HFC, CHI, '1H')
    assert pcs == pytest.approx(np.trace(pcs_tensor) / 3, rel=RELATIVE, abs=0)


def test_the_isotropic_shift_does_not_see_the_trace_of_the_susceptibility():
    """trace(A2*c*1) is c*trace(A2), and A2 is traceless: the scalar is the same with and without chi's trace."""
    pcs, _ = hfc2pcs(HFC, CHI, '1H')
    pcs_traceless, _ = hfc2pcs(HFC, CHI_TRACELESS, '1H')
    assert pcs_traceless == pytest.approx(pcs, rel=RELATIVE, abs=0)


def test_neither_output_sees_the_contact_part_of_the_hyperfine_tensor():
    """The trace of A is the contact coupling, which the rank-two reduction removes."""
    pcs, pcs_tensor = hfc2pcs(HFC, CHI, '1H')
    pcs_shifted, tensor_shifted = hfc2pcs(HFC + 4.2 * np.eye(3), CHI, '1H')
    assert pcs_shifted == pytest.approx(pcs, rel=RELATIVE, abs=0)
    np.testing.assert_allclose(tensor_shifted, pcs_tensor, rtol=0, atol=RELATIVE * np.abs(pcs_tensor).max())


def test_a_purely_contact_hyperfine_tensor_gives_no_shift():
    """A = a*1 has no rank-two part, so both outputs vanish for any susceptibility."""
    pcs, pcs_tensor = hfc2pcs(2.9 * np.eye(3), CHI, '1H')
    scale = _ppm_per_gauss_cubic_angstrom('1H') * 2.9 * np.abs(CHI).max()
    assert abs(pcs) <= RELATIVE * scale
    assert np.abs(pcs_tensor).max() <= RELATIVE * scale


# ---------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------


def test_two_outputs_a_float_and_a_real_three_by_three_array():
    answer = hfc2pcs(HFC, CHI, '1H')
    assert isinstance(answer, tuple) and len(answer) == 2
    pcs, pcs_tensor = answer
    assert type(pcs) is float
    assert isinstance(pcs_tensor, np.ndarray) and pcs_tensor.shape == (3, 3)
    assert pcs_tensor.dtype == np.float64


def test_the_inputs_are_left_as_they_were():
    """MATLAB passes arrays by value; the reduction of A inside the function must not reach the caller's array."""
    hfc, chi = HFC.copy(), CHI.copy()
    hfc2pcs(hfc, chi, '1H')
    np.testing.assert_array_equal(hfc, HFC)
    np.testing.assert_array_equal(chi, CHI)


@pytest.mark.parametrize(
    ('hfc', 'chi', 'isotope', 'message'),
    [
        (np.eye(2), CHI, '1H', 'A must be a real symmetric 3x3 matrix.'),
        (HFC.astype(complex), CHI, '1H', 'A must be a real symmetric 3x3 matrix.'),
        (HFC + np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]]), CHI, '1H', 'A must be a real symmetric 3x3 matrix.'),
        (HFC, np.eye(4), '1H', 'chi must be a real symmetric 3x3 matrix.'),
        (HFC, CHI.astype(complex), '1H', 'chi must be a real symmetric 3x3 matrix.'),
        (HFC, CHI + np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]]), '1H', 'chi must be a real symmetric 3x3 matrix.'),
        (HFC, CHI, 1, 'isotope must be a character string.'),
    ],
)
def test_grumble_refuses(hfc, chi, isotope, message):
    with pytest.raises(ValueError, match=message.replace('.', r'\.')):
        hfc2pcs(hfc, chi, isotope)
