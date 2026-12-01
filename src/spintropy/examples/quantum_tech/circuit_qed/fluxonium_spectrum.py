"""
Energy spectrum of a fluxonium qubit as a function of the exter-
nal flux, reproducing Fig. 2.3(b,c,d) of Y. Lu, Optimal Control
and Coherence Engineering for Superconducting Qubits, PhD thesis,
Northwestern University, 2026. The Hamiltonian is built in the
truncated harmonic oscillator basis by fluxonium() for EJ/h=5.0
GHz, EC/h=1.0 GHz, and EL/h=1.0 GHz; the three lowest levels are
plotted against the external flux, and the potential landscape
with the two lowest probability densities is shown at 0.4 and
0.5 flux quanta. The harmonic limit, the flux periodicity, the
half-flux sweet spot, the Hermiticity of the Hamiltonian, and
the convergence with respect to the basis size are validated.

Translated from fluxonium_spectrum.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    fluxonium,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    num2str,
    scale_figure,
    spinach_capture,
)


@add_citation('Lu2026', 'Superconducting qubit control and coherence engineering')
def fluxonium_spectrum():
    """Energy spectrum of a fluxonium qubit as a function of the external flux."""

    # Circuit energies, Hz
    ec = 1.0e9
    ej = 5.0e9
    el = 1.0e9

    # Flux sweep and oscillator basis sizes
    flux_pts = np.linspace(0, 1, 201)
    nlev = np.array([30, 60])

    # Three lowest levels in GHz for both basis sizes
    # DIV: 75a2b40b432d8c36c290a0
    levels = np.zeros((3, flux_pts.size, 2))
    for m in range(2):
        for k in range(flux_pts.size):
            H, _, _ = fluxonium(ec, ej, el, 2 * np.pi * flux_pts[k], nlev[m])
            energies = np.linalg.eigvalsh(H)
            levels[:, k, m] = energies[0:3] / (2 * np.pi * 1e9)

    # Hermiticity check on the last Hamiltonian
    if np.linalg.norm(H - H.conj().T, 1) > 1e-12 * np.linalg.norm(H, 1):
        raise RuntimeError('fluxonium Hamiltonian is not Hermitian.')

    # Qubit frequency from the bigger basis
    f01 = levels[1, :, 1] - levels[0, :, 1]

    # Report the qubit frequency at zero and half flux
    # DIV: 3c0eac6d46807010ee53b6
    print(f'f01 at zero flux: {f01[0]:.6f} GHz')
    print(f'f01 at half flux: {f01[100]:.6f} GHz')

    # Convergence of the levels and of their spacings
    lev_conv = np.max(np.abs(levels[:, :, 0] - levels[:, :, 1])) / np.max(np.abs(levels[:, :, 1]))
    spacings = levels[1:3, :, :] - levels[[0, 0], :, :]
    spc_conv = np.max(np.abs(spacings[:, :, 0] - spacings[:, :, 1]) / spacings[:, :, 1])
    print(f'level convergence, 30 vs 60 states: {lev_conv:.2e}')
    print(f'spacing convergence, 30 vs 60 states: {spc_conv:.2e}')
    if (lev_conv > 1e-6) or (spc_conv > 1e-6):
        raise RuntimeError('levels are not converged with respect to the basis size.')

    # Harmonic limit: tiny Josephson energy gives the plasma frequency
    energies = np.linalg.eigvalsh(fluxonium(ec, 1, el, 0, nlev[1])[0])
    harm_err = np.abs((energies[1] - energies[0]) / (2 * np.pi) - np.sqrt(8 * ec * el)) / np.sqrt(8 * ec * el)
    print(f'harmonic limit deviation: {harm_err:.2e}')
    if harm_err > 1e-6:
        raise RuntimeError('harmonic limit does not reproduce the plasma frequency.')

    # Sweet spot at half flux and periodicity in the flux quantum
    # DIV: a7d16989fc0eb444292fa9
    min_idx = np.argmin(f01)
    if min_idx != 100:
        raise RuntimeError('qubit frequency is not minimal at half flux.')
    if np.max(np.abs(levels[:, 0, 1] - levels[:, -1, 1])) > 1e-6 * np.max(np.abs(levels[:, 0, 1])):
        raise RuntimeError('spectrum is not periodic in the flux quantum.')

    # Spectrum as a function of the external flux
    kfigure()
    scale_figure(np.array([2.4, 0.75]))
    plt.subplot(1, 3, 1)
    plt.plot(flux_pts, levels[:, :, 1].T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'$\Phi_{ext}/\Phi_0$')
    kylabel('energy/h, GHz')
    ktitle('fluxonium spectrum')

    # Phase grid wide enough for the whole basis, and its normalised Hermite functions, phi=sqrt(2)*phi_zpf*xi
    # DIV: 1fa2e4da524a29426b9f3f
    phi_grid = np.linspace(-20, 20, 2001)
    phi_scale = np.sqrt(2) * (2 * ec / el) ** (1 / 4)
    xi = phi_grid / phi_scale
    herm = np.zeros((nlev[1], phi_grid.size))
    herm[0, :] = np.exp(-(xi**2) / 2) / (np.pi ** (1 / 4) * np.sqrt(phi_scale))
    herm[1, :] = np.sqrt(2) * xi * herm[0, :]
    for k in range(2, nlev[1]):
        herm[k, :] = np.sqrt(2 / k) * xi * herm[k - 1, :] - np.sqrt((k - 1) / k) * herm[k - 2, :]

    # Potential and the two lowest probability densities at 0.4 and 0.5 flux quanta
    # DIV: e814c58b68fe14af73a272
    for m in range(1, 3):
        flux = 0.3 + 0.1 * m
        phi_e = 2 * np.pi * flux
        H, _, phi_op = fluxonium(ec, ej, el, phi_e, nlev[1])
        # DIV: d2c4284bb34bb6a99690fd
        vals, vecs = np.linalg.eigh(H)
        potential = (-ej * np.cos(phi_grid - phi_e) + (el / 2) * phi_grid**2) / 1e9
        densities = np.abs(herm.conj().T @ vecs[:, 0:2]) ** 2
        energies = vals / (2 * np.pi * 1e9)

        # Validate the phase space wavefunctions against the operator expectation values
        # DIV: 8ccf88b9c39a770e692c9b
        norms = np.trapezoid(densities, x=phi_grid, axis=0)
        phi_sq = np.trapezoid(phi_grid[:, np.newaxis] ** 2 * densities, x=phi_grid, axis=0)
        phi_sq_op = np.real(np.diag(vecs[:, 0:2].conj().T @ (phi_op @ phi_op) @ vecs[:, 0:2]))
        if (np.max(np.abs(norms - 1)) > 1e-6) or (np.max(np.abs(phi_sq - phi_sq_op) / phi_sq_op) > 1e-6):
            raise RuntimeError('phase space wavefunctions are inconsistent with the oscillator basis.')

        # Potential and the two lowest probability densities offset by their energies
        # DIV: c68b6ad883dfa45e593c22
        plt.subplot(1, 3, m + 1)
        plt.plot(phi_grid, potential, color=[0.5, 0.5, 0.5], linewidth=1.5)
        plt.plot(phi_grid, energies[0] + densities[:, 0], linewidth=1.5)
        plt.plot(phi_grid, energies[1] + densities[:, 1], linewidth=1.5)
        plt.xlim([-5, 5])
        plt.ylim([-5, 5])
        kgrid()
        kxlabel(r'$\varphi$, rad')
        kylabel('energy/h, GHz')
        ktitle(r'$\Phi_{ext}=' + num2str(flux) + r'\Phi_0$')
        klegend(['potential', r'$|\psi_0|^2$', r'$|\psi_1|^2$'], loc='upper center')

    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        flux_pts=flux_pts,
        levels=levels,
        f01=f01,
        phi_grid=phi_grid,
        potential=potential,
        energies=energies,
        densities=densities,
    )


if __name__ == '__main__':
    fluxonium_spectrum()
