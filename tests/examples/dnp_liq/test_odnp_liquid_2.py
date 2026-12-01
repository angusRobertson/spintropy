"""Tests for examples/dnp_liq/odnp_liquid_2.py.

The example starts from the isotropic equilibrium,
``rho_eq=equilibrium(spin_system);``, not from the anisotropic one at a fixed
orientation, ``equilibrium(spin_system,H,Q,[0 0 0])``. equilibrium.m's
one-argument branch builds ``I=hamiltonian(assume(spin_system,'labframe'),'left')``
with one output, and hamiltonian.m sets ``build_aniso=(nargout>1)``, so only the
isotropic Hamiltonian enters the Boltzmann exponent. Both subplots also take
``xlim tight; ylim padded;``.

The equilibrium is checked against a closed form. There are no scalar
couplings and the dipolar couplings are traceless, so the isotropic lab-frame
Hamiltonian is a sum of Zeeman terms, and create.m fixes their frequencies:

    electron:  zeeman.matrix * basefrq / freeg
    proton:    (eye(3) + 1e-6 * zeeman.matrix) * basefrq

The isotropic part is a third of the trace, so the electron sees
g_iso = (2.0023+2.0025+2.0027)/3 = 2.0025 and not g_zz = 2.0027. For a sum of
single-spin terms, exp(-beta*H) normalised to unit T(0,0) population carries
-2*tanh(beta*omega_k/2) times Lz_k for each spin k. state.m's 'exact' coil is
``Lz_k * unit``, which is orthogonal to every other basis state, so

    coil_k' * rho_eq = -2 * tanh(beta*omega_k/2) * (coil_k' * coil_k)

and the perfect inversion pulse flips the sign of the electron term only.
These are the quantities the first column of ``answer`` is built from, since
evolution.m's multichannel branch records ``coil'*rho`` before the first step.
g_zz moves the electron value by about 1e-4 relative, far outside the
tolerances used.

The example dispatches its evolution through ``parfor``, so it is not run to
completion here. The equilibrium tests stop it at liquid(); the plotting test
hands it a stand-in answer.

Coverage: SCOPE31-PARTIAL -- the initial state handed to liquid() and the axis
modes of the two subplots. The trajectory itself is covered only by the corpus
run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy.examples.dnp_liq import odnp_liquid_2 as module

# The electron g-tensor and the proton shielding tensors, in ppm, as the .m sets them
G_TENSOR = np.diag([2.0023, 2.0025, 2.0027])
PROTON_PPM = 5.0

# The .m's x_axis=linspace(0,1000,1001)
NSTEPS = 1000


class _StopAtLiquid(Exception):
    """Raised by the liquid() spy once the spin system and parameters have been recorded."""


@pytest.fixture(scope='module')
def handed_to_liquid():
    """Run odnp_liquid_2() up to liquid(); return the spin system and parameters it was handed."""
    handed: dict = {}

    def spy_liquid(spin_system, pulse_sequence, parameters, assumptions):
        handed['spin_system'] = spin_system
        handed['parameters'] = parameters
        raise _StopAtLiquid

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'liquid', spy_liquid)
    try:
        with pytest.raises(_StopAtLiquid):
            module.odnp_liquid_2()
    finally:
        patch.undo()
    return handed['spin_system'], handed['parameters']


def _initial_projections(spin_system: dict, parameters: dict) -> tuple[np.ndarray, np.ndarray]:
    """coil'*rho0 and coil_k'*coil_k for each of the three coil columns."""
    coil = parameters['coil'].toarray()
    rho0 = parameters['rho0']
    rho0 = rho0.toarray() if hasattr(rho0, 'toarray') else np.asarray(rho0)
    projections = (coil.conj().T @ rho0).ravel()
    norms = np.einsum('ij,ij->j', coil.conj(), coil).real
    return projections, norms


def _polarisation(spin_system: dict, omega: float) -> float:
    """-2*tanh(beta*omega/2), the Lz coefficient of a thermal spin-1/2 at unit T(0,0) population."""
    tols = spin_system['tols']
    beta_factor = tols['hbar'] / (tols['kbol'] * spin_system['rlx']['temperature'])
    return -2.0 * np.tanh(beta_factor * omega / 2.0)


def test_the_electron_starts_from_the_isotropic_g_value(handed_to_liquid):
    """rho_eq=equilibrium(spin_system); then a perfect pi pulse on the electron, as the .m does."""
    spin_system, parameters = handed_to_liquid
    projections, norms = _initial_projections(spin_system, parameters)

    g_iso = np.trace(G_TENSOR) / 3
    omega_e = spin_system['inter']['basefrqs'][2] * g_iso / spin_system['tols']['freeg']
    expected = -_polarisation(spin_system, omega_e) * norms[2]
    np.testing.assert_allclose(projections[2].real, expected, rtol=1e-10, atol=0)
    assert abs(projections[2].imag) < 1e-12 * abs(expected)


def test_the_protons_start_from_their_isotropic_values(handed_to_liquid):
    """The protons are untouched by the .m's pulse and keep their thermal Lz."""
    spin_system, parameters = handed_to_liquid
    projections, norms = _initial_projections(spin_system, parameters)

    for k in (0, 1):
        omega_h = spin_system['inter']['basefrqs'][k] * (1 + 1e-6 * PROTON_PPM)
        expected = _polarisation(spin_system, omega_h) * norms[k]
        np.testing.assert_allclose(projections[k].real, expected, rtol=1e-10, atol=0)
        assert abs(projections[k].imag) < 1e-12 * abs(expected)


def test_the_initial_projections_match_the_matlab_capture(handed_to_liquid):
    """answer(:,1) as MATLAB R2026a computed it from the .m.

    Read from the MATLAB parity capture file for this example, from the
    instrumented .m whose equilibrium is rho_eq=equilibrium(spin_system).
    The file is bulk and not tracked, so the three numbers are carried here.
    They agree with the closed form above to 7e-12 and 3e-13 relative.
    """
    spin_system, parameters = handed_to_liquid
    projections, _ = _initial_projections(spin_system, parameters)

    matlab = [5.828509629701887e-06, 5.828509629701887e-06, 0.003836639055071994]
    np.testing.assert_allclose(projections.real, matlab, rtol=1e-10, atol=0)


@pytest.fixture(scope='module')
def plotted_axes():
    """Run odnp_liquid_2() with liquid() returning a known answer; return the two plotted axes' limits."""
    answer = np.vstack(
        [
            0.1 + 0.02 * np.sin(np.linspace(0, 3, NSTEPS + 1)),
            -0.3 + 0.05 * np.cos(np.linspace(0, 2, NSTEPS + 1)),
            2.0 - np.exp(-np.linspace(0, 4, NSTEPS + 1)),
        ]
    ).astype(complex)

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'liquid', lambda *args: answer)
    patch.setattr(module, 'spinach_capture', lambda **outputs: None)
    patch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    try:
        module.odnp_liquid_2()
        axes = plt.gcf().axes
        limits = [(ax.get_xlim(), ax.get_ylim()) for ax in axes]
    finally:
        plt.close('all')
        patch.undo()
    return answer.real, limits


def test_both_subplots_are_x_tight_and_y_padded(plotted_axes):
    """xlim tight; ylim padded; on each subplot, as the .m sets them.

    MATLAB R2026a, measured headless on a two-subplot figure of the same
    x_axis: ``xlim tight`` gives exactly [0 1000], and ``ylim padded`` widens
    the data range by 0.07 of itself on each side.
    """
    data, limits = plotted_axes

    assert len(limits) == 2
    for (xlim, ylim), rows in zip(limits, (data[[2]], data[[0, 1]])):
        lo, hi = rows.min(), rows.max()
        pad = 0.07 * (hi - lo)
        np.testing.assert_allclose(xlim, (0.0, float(NSTEPS)), rtol=0, atol=1e-12)
        np.testing.assert_allclose(ylim, (lo - pad, hi + pad), rtol=1e-12, atol=0)
