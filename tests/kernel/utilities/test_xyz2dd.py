"""Tests for src/spintropy/kernel/utilities/xyz2dd.py.

The centre of gravity is the fixed-arity contract: `xyz2dd` returns
FIVE values on every path, and the fifth is None exactly when the caller
declined it with `compute_matrix=False`. The arity is asserted directly
rather than inferred from an unpack.

The physics checks come from xyz2dd.m: the dipolar constant
d = gamma1*gamma2*hbar*mu0/(4*pi*r^3), the axial tensor d*diag([1,1,-2])
for a z-axis pair, and the symmetrised traceless clean-up.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from spintropy import spin, xyz2dd

# The xyz2dd.m formula with the .m's own constants and the magnetogyric ratios spin() gives, at 1 Angstrom
HBAR = 1.054571628e-34
MU0 = 4 * np.pi * 1e-7
D_HH_1ANG = spin('1H')[1] * spin('1H')[1] * HBAR * MU0 / (4 * np.pi * (1.0 * 1e-10) ** 3)
D_HC_1ANG = spin('1H')[1] * spin('13C')[1] * HBAR * MU0 / (4 * np.pi * (1.0 * 1e-10) ** 3)

ORIGIN = np.array([0.0, 0.0, 0.0])
Z_ONE = np.array([0.0, 0.0, 1.0])
Z_TWO = np.array([0.0, 0.0, 2.0])


# --- Fixed arity: five on every path ----------------------------------------


@pytest.mark.parametrize('flag', [True, False])
def test_arity_is_five_on_both_paths(flag):
    """Both branches return exactly five values -- the fixed-arity contract."""
    out = xyz2dd(ORIGIN, Z_ONE, '1H', '13C', compute_matrix=flag)
    assert isinstance(out, tuple)
    assert len(out) == 5, f'compute_matrix={flag} returned {len(out)} values, expected 5'


def test_arity_is_five_by_default():
    """The default path must not be a special case -- it is still five values."""
    out = xyz2dd(ORIGIN, Z_ONE, '1H', '13C')
    assert len(out) == 5


def test_matrix_is_none_exactly_when_declined():
    """M is None iff compute_matrix is False, and never otherwise."""
    _, _, _, _, m_wanted = xyz2dd(ORIGIN, Z_ONE, '1H', '13C', compute_matrix=True)
    _, _, _, _, m_declined = xyz2dd(ORIGIN, Z_ONE, '1H', '13C', compute_matrix=False)
    assert m_declined is None
    assert m_wanted is not None
    assert isinstance(m_wanted, np.ndarray)
    assert m_wanted.shape == (3, 3)


def test_five_names_unpack_on_the_declined_path():
    """A five-name unpack must work when the tensor was declined."""
    d, alp, bet, gam, m = xyz2dd(ORIGIN, Z_ONE, '1H', '13C', compute_matrix=False)
    assert m is None
    assert np.isfinite([d, alp, bet, gam]).all()


def test_declining_changes_nothing_but_the_fifth_value():
    """The four scalars are identical whether or not the tensor was built."""
    on = xyz2dd(ORIGIN, Z_ONE, '1H', '13C', compute_matrix=True)
    off = xyz2dd(ORIGIN, Z_ONE, '1H', '13C', compute_matrix=False)
    assert on[:4] == off[:4]


# --- The default follows the callers, and the census put it at True ---------


def test_compute_matrix_defaults_to_true():
    """7 of 9 call sites under src/spintropy/ use M, so the default is True."""
    default = inspect.signature(xyz2dd).parameters['compute_matrix'].default
    assert default is True
    _, _, _, _, m = xyz2dd(ORIGIN, Z_ONE, '1H', '13C')
    assert m is not None


# --- The flag is named for what it computes ----------------------------------


def test_flag_is_named_compute_matrix():
    """No return_* name survives: the return shape never changes."""
    names = list(inspect.signature(xyz2dd).parameters)
    assert 'compute_matrix' in names
    assert not [n for n in names if n.startswith('return_')]


# --- the annotation says what the body does ---------------------------------


def test_return_annotation_is_a_fixed_five_tuple():
    """A bare `-> tuple` or an `X | tuple[X, Y]` union would both regress."""
    ann = inspect.get_annotations(xyz2dd)['return']
    assert ann == 'tuple[float, float, float, float, np.ndarray | None]'


def test_scalars_are_floats_including_the_numpy_ones():
    """np.float64 subclasses float, which is what makes the annotation honest."""
    d, alp, bet, gam, _ = xyz2dd(ORIGIN, Z_ONE, '1H', '13C')
    for value in (d, alp, bet, gam):
        assert isinstance(value, float)


# --- physics, straight from the .m ------------------------------------------


def test_dipolar_constant_matches_the_matlab_formula():
    """d = gamma1*gamma2*hbar*mu0/(4*pi*r^3), with the .m's own hbar."""
    d_hh, _, _, _, _ = xyz2dd(ORIGIN, Z_ONE, '1H', '1H')
    d_hc, _, _, _, _ = xyz2dd(ORIGIN, Z_ONE, '1H', '13C')
    assert d_hh == pytest.approx(D_HH_1ANG, rel=1e-12)
    assert d_hc == pytest.approx(D_HC_1ANG, rel=1e-12)


def test_inverse_cube_distance_scaling():
    """Doubling the separation divides the coupling by eight."""
    d_one, _, _, _, _ = xyz2dd(ORIGIN, Z_ONE, '1H', '1H')
    d_two, _, _, _, _ = xyz2dd(ORIGIN, Z_TWO, '1H', '1H')
    assert d_two == pytest.approx(d_one / 8.0, rel=1e-12)


def test_z_axis_gives_the_axial_traceless_tensor():
    """A z-axis point dipole gives d*diag([1, 1, -2]) and zero Euler angles."""
    d, alp, bet, gam, m = xyz2dd(ORIGIN, Z_ONE, '1H', '1H', compute_matrix=True)
    assert np.allclose([alp, bet, gam], [0.0, 0.0, 0.0], atol=1e-13)
    assert np.allclose(m, d * np.diag([1.0, 1.0, -2.0]), rtol=1e-10, atol=1e-12)


def test_tensor_is_symmetric_and_traceless():
    """The .m's clean-up step: M=(M+M')/2 then M=M-eye(3)*trace(M)/3."""
    _, _, _, _, m = xyz2dd(ORIGIN, np.array([1.0, 1.0, 1.0]), '1H', '1H', compute_matrix=True)
    assert np.allclose(m, m.T, atol=1e-14)
    assert np.trace(m) == pytest.approx(0.0, abs=1e-9)


def test_euler_angles_for_an_off_axis_vector():
    """alp is the azimuth, bet is the polar angle from z, gam is always zero."""
    _, alp, bet, gam, _ = xyz2dd(ORIGIN, np.array([1.0, 1.0, 1.0]), '1H', '1H')
    assert alp == pytest.approx(np.pi / 4.0, abs=1e-13)
    assert bet == pytest.approx(np.arccos(1.0 / np.sqrt(3.0)), abs=1e-13)
    assert gam == 0.0


def test_gamma_angle_is_always_zero():
    """Euler angles are not unique for an axial interaction; the .m pins gam=0."""
    for target in (Z_ONE, np.array([1.0, 0.0, 0.0]), np.array([-2.0, 3.0, 1.5])):
        _, _, _, gam, _ = xyz2dd(ORIGIN, target, '1H', '13C')
        assert gam == 0.0


def test_swapping_the_two_spins_leaves_the_tensor_unchanged():
    """d is symmetric in the two magnetogyric ratios and the ort flips sign."""
    _, _, _, _, m_ab = xyz2dd(ORIGIN, np.array([1.0, 2.0, 3.0]), '1H', '13C', compute_matrix=True)
    _, _, _, _, m_ba = xyz2dd(np.array([1.0, 2.0, 3.0]), ORIGIN, '13C', '1H', compute_matrix=True)
    assert np.allclose(m_ab, m_ba, rtol=1e-12, atol=1e-12)


# --- grumble ----------------------------------------------------------------


def test_grumble_rejects_wrong_length_vectors():
    with pytest.raises(ValueError, match='r1 must be a three-element real vector'):
        xyz2dd(np.array([0.0, 0.0]), Z_ONE, '1H', '1H')
    with pytest.raises(ValueError, match='r2 must be a three-element real vector'):
        xyz2dd(ORIGIN, np.array([0.0, 0.0, 1.0, 2.0]), '1H', '1H')


def test_grumble_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match='same dimension'):
        xyz2dd(ORIGIN, np.array([[0.0, 0.0, 1.0]]), '1H', '1H')


def test_grumble_rejects_coincident_coordinates():
    with pytest.raises(ValueError, match='must be different'):
        xyz2dd(ORIGIN, np.array([0.0, 0.0, 0.0]), '1H', '1H')


def test_grumble_rejects_non_string_isotopes():
    with pytest.raises(ValueError, match='character strings'):
        xyz2dd(ORIGIN, Z_ONE, 1, '1H')


def test_grumble_runs_before_the_matrix_is_built():
    """Declining the tensor must not skip validation."""
    with pytest.raises(ValueError, match='must be different'):
        xyz2dd(ORIGIN, ORIGIN, '1H', '1H', compute_matrix=False)
