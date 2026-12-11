"""Tests for experiments/pseudocon/geffect.py.

Target: src/spintropy/experiments/pseudocon/geffect.py

`geffect` takes every spin's g-tensor from `gtensorof()`, as Spinach's
`geffect.m` does, which is `-ddscal{n}*gammas(n)*hbar/muB`, a 3x3 matrix in Bohr
magneton units. `inter['zeeman']['matrix'][n]` is not a substitute: after
`create()` that field is the Zeeman frequency matrix in rad/s, equal to
`g*basefrq/freeg` for an electron, so every magnetic moment operator built from
it is zero at zero field and about 8.8e10*B0 times too large at any other field.

The claims pinned here:

- **A lone S=1/2 electron returns its own g-tensor, at any field.** For a
  two-level Kramers doublet, Equation 61 of doi:10.1063/1.4793736 gives
  G = g*g', whatever basis the eigensolver picks inside the doublet, so
  sqrtm(G) = g for a symmetric positive-definite g. The expectation is the
  user's input tensor, not a value computed by the code under test, scaled by
  the one conversion factor `gtensorof` applies to it,
  |gamma_e|*hbar/(muB*freeg). That factor is 1 + 6.5e-12, not 1: `spin('E')`
  carries CODATA 2022's electron gamma as published, as `spin.m` does, and
  `tolerances()` carries CODATA 2022's muB and freeg, as `tolerances.m` does,
  whose product over hbar is 6.5e-12 below that gamma. So the test computes
  the factor from `spin('E')` and `spin_system['tols']`, the sources
  `gtensorof` reads, and keeps an rtol of 1e-12, which the factor alone would
  exceed.
- **That factor is the ratio of two published electron gyromagnetic ratios.**
  CODATA's gamma_e is 2*|mu_e|/hbar = |g_e|*muB/hbar, so muB*freeg/hbar is
  CODATA 2022's gamma_e to 6.5e-12, and the factor is the ratio of the gamma
  the isotope table carries to CODATA 2022's. Both are CODATA 2022's published
  value, so the ratio is one. A second test checks the g-tensor against that
  ratio, with both gammas written as CODATA publishes them rather than read
  from the package, at an rtol of 2e-11. With CODATA 2018's electron gamma,
  1.76085963023e11, which the isotope table carried before, the factor is
  1 + 1.357e-9, and that test fails by 1.35e-9.
- **A nucleus gets its small nuclear g.** `gtensorof.m`'s note says the same
  `mu=-mu_b*g*S/hbar` convention is used for nuclei. For a lone proton with no
  shift, the answer is |gamma_1H|*hbar/muB (about 3.04e-3) times the unit
  matrix. The sign drops out because sqrtm(g*g') = |g|.
- **The corpus example reproduces MATLAB.** `giant_spin/dy_lft_single_1` at
  zero field prints `Eigenvalues: 19.3084 0.0521629 0.0376648` under MATLAB
  R2026a. num2str prints six significant digits, so the rtol is sized to that
  rounding, not to the arithmetic.
- **`grumble` refuses what `geffect.m`'s grumble refuses.** That includes a
  state number beyond the size of the basis.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import basis, create, geffect, spin
from spintropy.examples.giant_spin import dy_lft_single_1 as dy_lft_single_1_module

# fmt: off
G_USER = np.array([[2.10, 0.05, 0.08],
                   [0.05, 2.02, 0.03],
                   [0.08, 0.03, 1.95]])
# fmt: on

# The electron gyromagnetic ratio (s^-1 T^-1) as CODATA 2022 publishes it, and as the isotope table publishes it
GAMMA_E_CODATA_2022 = 1.76085962784e11
GAMMA_E_ISOTOPE_TABLE = 1.76085962784e11


def _lone_spin(isotope: str, magnet: float, inter: dict) -> dict:
    """A single-spin zeeman-hilb system with the given interactions."""
    spin_system = create({'magnet': magnet, 'isotopes': [isotope], 'output': 'hush'}, inter)
    return basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})


@pytest.mark.parametrize('magnet', [0.0, 3.5])
def test_a_lone_electron_returns_its_own_g_tensor(magnet):
    # The input tensor must be symmetric positive-definite for sqrtm(g*g') = g
    assert np.all(np.linalg.eigvalsh(G_USER) > 0)
    spin_system = _lone_spin('E', magnet, {'zeeman': {'matrix': [G_USER]}})

    # The factor gtensorof applies to the input tensor, from the constants it reads
    tols = spin_system['tols']
    conversion = abs(spin('E')[1]) * tols['hbar'] / (tols['muB'] * tols['freeg'])
    assert abs(conversion - 1) < 2e-9

    g = geffect(spin_system, [0, 1])

    np.testing.assert_allclose(g, conversion * G_USER, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('magnet', [0.0, 3.5])
def test_a_lone_electron_s_g_tensor_is_scaled_by_the_ratio_of_the_published_gammas(magnet):
    spin_system = _lone_spin('E', magnet, {'zeeman': {'matrix': [G_USER]}})

    g = geffect(spin_system, [0, 1])

    np.testing.assert_allclose(g, (GAMMA_E_ISOTOPE_TABLE / GAMMA_E_CODATA_2022) * G_USER, rtol=2e-11, atol=0)


@pytest.mark.parametrize('magnet', [0.0, 14.1])
def test_a_lone_proton_returns_its_nuclear_g(magnet):
    spin_system = _lone_spin('1H', magnet, {})
    nuclear_g = abs(spin_system['inter']['gammas'][0]) * spin_system['tols']['hbar'] / spin_system['tols']['muB']
    assert 3.0e-3 < nuclear_g < 3.1e-3

    g = geffect(spin_system, [0, 1])

    np.testing.assert_allclose(g, nuclear_g * np.eye(3), rtol=1e-9, atol=1e-15)


def test_dy_lft_single_1_reproduces_matlab(monkeypatch):
    captured = []

    def spy(spin_system, states):
        g = geffect(spin_system, states)
        captured.append(g)
        return g

    monkeypatch.setattr(dy_lft_single_1_module, 'geffect', spy)
    dy_lft_single_1_module.dy_lft_single_1()
    assert len(captured) == 1

    eigenvalues = np.sort(np.real(np.linalg.eigvals(captured[0])))[::-1]

    np.testing.assert_allclose(eigenvalues, [19.3084, 0.0521629, 0.0376648], rtol=5e-6)


def test_grumble_needs_hilbert_space():
    spin_system = create({'magnet': 0.0, 'isotopes': ['E'], 'output': 'hush'}, {'zeeman': {'matrix': [G_USER]}})
    spin_system = basis(spin_system, {'formalism': 'zeeman-liouv', 'approximation': 'none'})
    with pytest.raises(ValueError, match='only available in Hilbert space'):
        geffect(spin_system, [0, 1])


@pytest.mark.parametrize('states', [[0], [0, 1, 2], [0.5, 1], [-1, 0]])
def test_grumble_refuses_malformed_states(states):
    spin_system = _lone_spin('E', 0.0, {'zeeman': {'matrix': [G_USER]}})
    with pytest.raises(ValueError, match='the two elements of states argument'):
        geffect(spin_system, states)


def test_grumble_refuses_identical_states():
    spin_system = _lone_spin('E', 0.0, {'zeeman': {'matrix': [G_USER]}})
    with pytest.raises(ValueError, match='the two states must be distinct'):
        geffect(spin_system, [1, 1])


def test_grumble_refuses_a_state_beyond_the_basis():
    spin_system = _lone_spin('E', 0.0, {'zeeman': {'matrix': [G_USER]}})
    with pytest.raises(ValueError, match='exceeds the number of states'):
        geffect(spin_system, [0, 2])
