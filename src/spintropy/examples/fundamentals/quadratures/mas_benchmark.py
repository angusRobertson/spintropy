"""
Integrating the Liouville-von Neumann equation through
one period of the MAS rotor using the piecewise-constant
Hamiltonian approximation as well as the more accurate
Lie group integrators.

Translated from mas_benchmark.m

Calculation time: seconds

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import (
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    orientation,
    scale_figure,
    spinach_capture,
    state,
    step,
)

import matplotlib.pyplot as plt


def mas_benchmark():
    """MAS rotor period integrator benchmark with Lie group methods."""

    # System specification
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '1H']

    inter = {}
    inter['zeeman'] = {'scalar': [5.0, -2.0]}
    inter['coordinates'] = [[0, 0, 0], [0, 3.9, 0.1]]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['projections'] = [+1]

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system = assume(spin_system, 'nmr')

    # Get Hamiltonian
    H, Q = hamiltonian(spin_system, compute_aniso=True)

    # Spinning speed, Hz
    rate = 50000
    T = 1 / rate

    # Magic angle
    mag = np.arctan(np.sqrt(2))

    # Initial condition
    rho_init = state(spin_system, 'L+', '1H')

    # Discretise the period
    np_ref = 2**13 + 1
    t_ref = np.linspace(0, T, np_ref)
    dt = T / (len(t_ref) - 1)

    # Pre-compute H(t)
    HF = [None] * len(t_ref)
    for n in range(len(t_ref)):
        HF[n] = H + orientation(Q, [0, mag, 2 * np.pi * n / (len(t_ref) - 1)])

    # Run reference simulation
    rho_ref = rho_init.copy()
    for n in range(0, len(t_ref) - 2, 2):
        rho_ref = step(spin_system, [HF[n], HF[n + 1], HF[n + 2]], rho_ref, 2 * dt)

    # Pre-allocate error array
    np_arr = 2 ** np.arange(4, 13) + 1
    error = np.zeros((len(np_arr), 4))

    # Benchmarking loop
    for k, npts in enumerate(np_arr):
        # Discretise the period
        t = np.linspace(0, T, npts)
        dt_k = T / (len(t) - 1)

        # Pre-compute H(t)
        HF_k = [None] * len(t)
        for n in range(len(t)):
            HF_k[n] = H + orientation(Q, [0, mag, 2 * np.pi * n / (len(t) - 1)])

        # Piecewise constant, left point
        rho_one = rho_init.copy()
        for n in range(0, len(t) - 1, 2):
            rho_one = step(spin_system, HF_k[n], rho_one, 2 * dt_k)
        error[k, 0] = np.linalg.norm(rho_ref - rho_one) / np.linalg.norm(rho_ref)

        # Piecewise constant, mid point
        rho_one = rho_init.copy()
        for n in range(0, len(t) - 1, 2):
            rho_one = step(spin_system, HF_k[n + 1], rho_one, 2 * dt_k)
        error[k, 1] = np.linalg.norm(rho_ref - rho_one) / np.linalg.norm(rho_ref)

        # Lie group, 2nd order
        rho_two = rho_init.copy()
        for n in range(0, len(t) - 2, 2):
            rho_two = step(spin_system, [HF_k[n], HF_k[n + 2]], rho_two, 2 * dt_k)
        error[k, 2] = np.linalg.norm(rho_ref - rho_two) / np.linalg.norm(rho_ref)

        # Lie group, 4th order
        rho_thr = rho_init.copy()
        for n in range(0, len(t) - 2, 2):
            rho_thr = step(spin_system, [HF_k[n], HF_k[n + 1], HF_k[n + 2]], rho_thr, 2 * dt_k)
        error[k, 3] = np.linalg.norm(rho_ref - rho_thr) / np.linalg.norm(rho_ref)

    # Plotting
    kfigure()
    plt.plot(np_arr, error)
    plt.gca().set_yscale('log')
    plt.gca().set_xscale('log')
    kxlabel('number of points in the rotor grid')
    kylabel(r'$\|$difference$\|$/$\|$exact$\|$')
    klegend(['LP', 'MP', 'LG-2', 'LG-4'], loc='best')
    kgrid()

    # Minor grid lines solid and light grey
    # DIV: 0dd775368cd371f400d156
    plt.gca().grid(True, which='minor', linestyle='-', color=(0.9, 0.9, 0.9))
    plt.gca().set_xmargin(0.0)
    plt.ylim([1e-13, 1e-2])
    scale_figure(np.array([1.00, 0.65]))

    spinach_capture(error=error)


if __name__ == '__main__':
    mas_benchmark()
