"""
Rayleigh-Schrodinger and Van Vleck perturbation theory
modules test. Eigenvector representations differ in the
two theories, but the energies are the same.

Translated from perturb_theory.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.linalg import expm

from spintropy import kfigure, kgrid, klegend, kxlabel, kylabel, pauli, rspert, vvpert

import matplotlib.pyplot as plt


def perturb_theory():
    """Perturbation theory modules test."""

    # Settings: matrix dimension, maximum PT order, relative H1 amplitude
    ham_dim = 512
    max_ord = 10
    per_amp = 1 / 25

    # H0 - Zeeman interaction
    sigma = pauli(ham_dim)
    H0 = sigma['z'].toarray()

    # H1 - random matrix
    H1 = np.random.randn(ham_dim, ham_dim) + 1j * np.random.randn(ham_dim, ham_dim)
    H1 = per_amp * (H1 + H1.conj().T) / 2

    # Energies - perturbation theories
    E_rs = np.zeros((ham_dim, max_ord))
    E_vv = np.zeros((ham_dim, max_ord))
    for n in range(1, max_ord + 1):
        E_rs_n, _ = rspert(np.real(np.diag(H0)), H1, n)
        E_rs[:, n - 1] = np.sort(E_rs_n)[::-1]
        E_vv_n, _ = vvpert(np.real(np.diag(H0)), H1, n)
        E_vv[:, n - 1] = np.sort(E_vv_n)[::-1]

    # Energies - diagonalisation
    E_inf = np.linalg.eigvalsh(H0 + H1)
    E_inf = np.sort(np.real(E_inf))[::-1]

    # Comparison with diagonalisation
    diffs_rs = np.column_stack([np.diag(H0), np.real(E_rs)]) - E_inf[:, np.newaxis]
    diffs_rs = np.sqrt(np.sum(diffs_rs**2, axis=0)) / np.linalg.norm(E_inf, 2)
    diffs_vv = np.column_stack([np.diag(H0), np.real(E_vv)]) - E_inf[:, np.newaxis]
    diffs_vv = np.sqrt(np.sum(diffs_vv**2, axis=0)) / np.linalg.norm(E_inf, 2)

    # Plotting
    kfigure()
    plt.subplot(1, 2, 1)
    plt.plot(range(max_ord + 1), diffs_rs, '-')
    plt.gca().set_xmargin(0.07)
    plt.plot(range(max_ord + 1), diffs_vv, '--')
    plt.gca().set_xmargin(0.07)
    plt.yscale('log')
    kxlabel('order')
    kylabel(r'energies, $\|pt-exact\|/\|exact\|$')
    klegend(['RSPT', 'VVPT'])
    kgrid()

    # Eigensystems, PTs
    V_rs = [None] * max_ord
    V_vv = [None] * max_ord
    for n in range(1, max_ord + 1):
        # RSPT gets the eigensystem directly
        _, V_rs[n - 1] = rspert(np.real(np.diag(H0)), H1, n)

        # VVPT returns a generator that needs exponentiation
        _, G_vv = vvpert(np.real(np.diag(H0)), H1, n)
        V_vv[n - 1] = expm(G_vv)

    # Zero order is unit matrices
    V_rs = [np.eye(ham_dim)] + V_rs
    V_vv = [np.eye(ham_dim)] + V_vv

    # Eigensystem - diagonalisation
    E_inf, V_inf = np.linalg.eigh(H0 + H1)
    idx = np.argsort(np.real(E_inf))[::-1]
    V_inf = V_inf[:, idx]

    # Comparison with diagonalisation
    diffs_rs = np.array([np.linalg.norm(np.abs(V.conj().T @ V_inf) - np.eye(*V.shape), 2) for V in V_rs])
    diffs_vv = np.array([np.linalg.norm(np.abs(V.conj().T @ V_inf) - np.eye(*V.shape), 2) for V in V_vv])

    # Plotting
    plt.subplot(1, 2, 2)
    plt.plot(range(max_ord + 1), diffs_rs, '-')
    plt.gca().set_xmargin(0.07)
    plt.plot(range(max_ord + 1), diffs_vv, '--')
    plt.gca().set_xmargin(0.07)
    plt.yscale('log')
    kxlabel('order')
    kylabel('eigenv. overlap residual with exact')
    klegend(['RSPT', 'VVPT'])
    kgrid()
    plt.show()


if __name__ == '__main__':
    perturb_theory()
