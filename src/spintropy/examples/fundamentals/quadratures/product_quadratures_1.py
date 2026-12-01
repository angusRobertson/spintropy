"""
Accuracy test for Lie-group product quadratures as a function of
discretisation step in the E1000B Veshtort-Griffin pulse.

Translated from product_quadratures_1.m

Calculation time: seconds

MATLAB implementation author(s):

    a.graham@soton.ac.uk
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
    operator,
    parfor,
    scale_figure,
    spinach_capture,
    state,
    step,
    vg_pulse,
)
from spintropy.examples.fundamentals.quadratures.quadrature_benchmark_row import quadrature_benchmark_row

import matplotlib.pyplot as plt


def product_quadratures_1():
    """Accuracy benchmark for Lie-group product quadratures on a shaped pulse."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 14.1

    # Isotopes
    sys['isotopes'] = ['1H'] * 31

    # Zeeman interactions
    inter = {}
    inter['zeeman'] = {'scalar': list(np.linspace(-4, 4, 31))}

    # Couplings
    coupling = [[None] * 31 for _ in range(31)]
    for n in range(30):
        coupling[n][n + 1] = 10
    inter['coupling'] = {'scalar': coupling}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Hamiltonian superoperator
    H, _ = hamiltonian(spin_system)

    # Control operator
    Lx = operator(spin_system, 'Lx', '1H')

    # Pulse duration
    duration = 1e-2

    # Accurate reference calculation
    rho_ref = state(spin_system, 'Lz', '1H')
    npts = 2000
    dt = duration / (npts - 1)
    amps = vg_pulse('E1000B', 2 * npts - 1, duration)
    for n in range(0, len(amps) - 2, 2):
        rho_ref = step(spin_system, [H + amps[n + 0] * Lx, H + amps[n + 1] * Lx, H + amps[n + 2] * Lx], rho_ref, dt)

    # Plotting
    kfigure()
    scale_figure(np.array([1.50, 0.60]))
    time_axis = np.linspace(0, duration, 2 * npts - 1)
    ax1 = plt.subplot(1, 2, 1)
    ax1.plot(time_axis, amps / (2 * np.pi))
    ax1.set_xlim([time_axis[0], time_axis[-1]])
    ax1.set_ymargin(0.07)
    kgrid(ax=ax1)
    kylabel('nutation freq., Hz', ax=ax1)
    kxlabel('time, seconds', ax=ax1)

    # Benchmark arrays
    npi = np.arange(100, 1001, 100)
    bench = np.zeros((len(npi), 4))

    # Benchmarking loop
    rows = parfor(quadrature_benchmark_row, range(len(npi)), (spin_system, npi, duration, H, Lx, rho_ref))

    # Benchmarks
    # KEEP: 7f188b51e8d5671ddac5f6
    for k, row in enumerate(rows):
        bench[k, :] = row

    # Plotting
    ax2 = plt.subplot(1, 2, 2)
    ax2.plot(npi, bench)
    ax2.set_xmargin(0.0)
    ax2.set_ymargin(0.0)
    ax2.set_ylim([1e-9, 0.2])
    ax2.set_yscale('log')
    ax2.set_xscale('log')
    kgrid(ax=ax2)
    ax2.grid(False, which='minor')
    klegend(['LP', 'MP', 'LG-2', 'LG-4'], loc='best', ax=ax2)
    kxlabel('number of points in the time grid', ax=ax2)
    kylabel(r'$\|$difference$\|$/$\|$exact$\|$', ax=ax2)
    ax2.set_xticks([100, 200, 400, 800])
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.set_yticks(10.0 ** np.arange(-9, 0, 2))

    spinach_capture(time_axis=time_axis, amps=amps, npi=npi, bench=bench)


if __name__ == '__main__':
    product_quadratures_1()
