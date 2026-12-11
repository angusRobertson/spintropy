"""
Convergence and accuracy test of the spatial dynamics during a pulse
field gradient (PFG) echo sequence. The accuracy of spatial diffusion
is tested with respect to the grid size and the finite difference
stencil size. The PFG spin echo pulse sequence is simulated, and then
the diffusion coefficient extracted back by fitting the Stejskal-Tanner
equation.

Run time: minutes on NVidia Tesla A100, much longer on CPU

Translated from conv_test.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import time

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    num2str,
    parfor,
    report,
    scale_figure,
    spin,
    spinach_capture,
    st_ideal,
    state,
)
from spintropy.examples.nmr_spen.gradient_amp_intensity import gradient_amp_intensity


def conv_test():
    """PFG echo convergence test: grid size and stencil size sweep."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 11.7426

    # Isotopes
    sys['isotopes'] = ['1H']

    # Chemical shift
    inter = {}
    inter['zeeman'] = {'scalar': [4.6]}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Algorithmic options ('gpu' may be added to the list)
    sys['disable'] = ['pt', 'krylov']
    sys['enable'] = ['zte', 'greedy']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Acquisition parameters
    parameters = {}
    parameters['sweep'] = 5000
    parameters['npoints'] = 1024
    parameters['spins'] = ['1H']
    parameters['zerofill'] = 32768
    parameters['axis_units'] = 'ppm'
    parameters['offset'] = 2500

    # No relaxation
    parameters['rlx_ph'] = []
    parameters['rlx_op'] = []

    # Gradient duration
    parameters['delta_sml'] = 0.002

    # Diffusion delay
    parameters['delta_big'] = 0.050

    # Sample length, m
    parameters['dims'] = 0.015

    # Diffusion coefficient, m^2/s
    parameters['diff'] = 18e-10

    # Point stencil size list
    stencil_sizes = [3, 5, 7]

    # Gradient amplitude list, T/m
    grad_amps = np.linspace(0, 0.5, 20)

    # Grid size list
    grid_sizes = np.ceil(np.linspace(1000, 10000, 50)).astype(int)

    # Preallocate result arrays
    n_grids = len(grid_sizes)
    n_stencils = len(stencil_sizes)
    D = np.zeros((n_grids, n_stencils))
    T = np.zeros((n_grids, n_stencils))
    sig_ints = [[None] * n_stencils for _ in range(n_grids)]

    # Grid size loop
    for k in range(n_grids):
        # Set grid size
        parameters['npts'] = grid_sizes[k]

        # Velocity field is zero
        parameters['u'] = np.zeros((parameters['npts'], 1))

        # Initial state - Gaussian in the middle
        parameters['rho0_ph'] = [np.exp(-(np.linspace(-10, 10, parameters['npts']).reshape(-1, 1) ** 2))]
        parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]

        # Detection state - uniform across sample
        parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
        parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

        # Hush the reporting
        report(spin_system, 'Spinach output hushed.')
        spin_system['sys']['output'] = 'hush'

        # Stencil size loop
        for s in range(n_stencils):
            # Set stencil size
            parameters['deriv'] = ['period', stencil_sizes[s]]

            # Preallocate result array
            intensities = np.zeros(len(grad_amps))
            t_start = time.time()

            # Gradient amplitude loop
            # KEEP: bf9f894e97b1ce740b6219
            intensities[:] = parfor(
                gradient_amp_intensity,
                range(len(grad_amps)),
                (parameters, grad_amps, spin_system, st_ideal),
            )

            # Normalise and store the intensities
            sig_ints[k][s] = intensities / intensities[0]

            # Run S-T fitting (linear least squares via SVD)
            delta_sml = parameters['delta_sml']
            delta_big = parameters['delta_big']
            gamma = spin(parameters['spins'][0])[1]
            expfactors = -((grad_amps * gamma * delta_sml) ** 2) * (delta_big - delta_sml / 3) * 1e-10
            # Linear least squares: log(I) = D * expfactors
            log_ints = np.log(sig_ints[k][s][1:])
            D[k, s] = np.linalg.lstsq(expfactors[1:].reshape(-1, 1), log_ints, rcond=None)[0][0]
            T[k, s] = time.time() - t_start

            # Report to the user
            print(
                f'grid size {num2str(grid_sizes[k])}, stencil size {num2str(stencil_sizes[s])}, '
                f'D={num2str(D[k, s])}, T={num2str(T[k, s])}'
            )

    # Generate convergence plot A
    fig = kfigure()
    scale_figure(np.array([2.0, 1.5]))
    ax1, ax2 = fig.subplots(2, 1)

    # Upper subplot: diffusion coefficient convergence
    ax1.plot(grid_sizes, D)
    ax1.axhline(y=18, color='k', linestyle='--')
    ax1.set_ylim([0, 20])
    ax1.set_xlim([1000, 10000])
    kgrid(ax1)
    kxlabel('grid point count', ax=ax1)
    kylabel(r'$D / 10^{-10} m^2/s$', ax=ax1)
    klegend(['3-point stencil', '5-point stencil', '7-point stencil'], ax=ax1, loc='best')

    # Lower subplot: wall clock time
    ax2.plot(grid_sizes, T)
    kgrid(ax2)
    ax2.set_xmargin(0.0)
    ax2.set_ymargin(0.0)
    kxlabel('grid point count', ax=ax2)
    kylabel('wall clock time / s', ax=ax2)
    klegend(['3-point finite difference', '5-point finite difference', '7-point finite difference'], ax=ax2, loc='best')

    # Generate convergence plot B
    fig2 = kfigure()
    scale_figure(np.array([2.0, 1.5]))
    axes = fig2.subplots(2, 3)
    grids_to_plot = range(2, 10)

    # Upper row: signal intensities
    for s in range(n_stencils):
        ax = axes[0, s]
        for k_idx in grids_to_plot:
            ax.plot(grad_amps, sig_ints[k_idx][s])
        kgrid(ax)
        ax.set_xlim([grad_amps[0], grad_amps[-1]])

    ktitle('3-point finite difference', ax=axes[0, 0])
    kylabel('normalised intensity', ax=axes[0, 0])
    ktitle('5-point finite difference', ax=axes[0, 1])
    kylabel('normalised intensity', ax=axes[0, 1])
    ktitle('7-point finite difference', ax=axes[0, 2])
    kylabel('normalised intensity', ax=axes[0, 2])

    # Ideal curve for comparison
    gamma = spin(parameters['spins'][0])[1]
    ideal_curve = np.exp(-((grad_amps * gamma * delta_sml) ** 2) * (delta_big - delta_sml / 3) * 18e-10)

    # Lower row: difference from exact
    for s in range(n_stencils):
        ax = axes[1, s]
        for k_idx in grids_to_plot:
            ax.plot(grad_amps, np.abs(sig_ints[k_idx][s] - ideal_curve))
        ax.set_ylim([1e-3, 1])
        ax.set_yscale('log')
        kgrid(ax)
        ax.set_xmargin(0.0)

    kylabel('difference from exact', ax=axes[1, 0])
    kxlabel('gradient amplitude, T/m', ax=axes[1, 0])
    kxlabel('gradient amplitude, T/m', ax=axes[1, 1])
    kylabel('difference from exact', ax=axes[1, 1])
    kxlabel('gradient amplitude, T/m', ax=axes[1, 2])
    kylabel('difference from exact', ax=axes[1, 2])

    # Legend on the upper right subplot
    legend_labels = [f'{num2str(grid_sizes[k])} points' for k in grids_to_plot]
    klegend(legend_labels, ax=axes[0, 2], loc='best')

    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        grid_sizes=grid_sizes,
        D=D,
        grad_amps=grad_amps,
        ideal_curve=ideal_curve,
        stencil_sizes=stencil_sizes,
    )


if __name__ == '__main__':
    conv_test()
