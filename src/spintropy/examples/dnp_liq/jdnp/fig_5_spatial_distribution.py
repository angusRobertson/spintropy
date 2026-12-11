"""
An illustration of the fact that JDNP effect does not vanish on position
and orientation averaging in liquid phase. The simulation shows proton
polarisation at 20 ms for different proton locations around a radical
pair with inter-electron exchange coupling chosen to achieve the JDNP
effect. Details in:

              https://doi.org/10.1039/d1cp04186j

Translated from fig_5_spatial_distribution.m

Calculation time: seconds

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    g2freq,
    kfigure,
    ktitle,
    kxlabel,
    kylabel,
    parfor,
    scale_figure,
    spin,
    spinach_capture,
)
from spintropy.examples.dnp_liq.jdnp.system_specification import system_specification
from spintropy.examples.dnp_liq.jdnp.xy_plane_dnp_point import xy_plane_dnp_point
from spintropy.examples.dnp_liq.jdnp.xz_plane_dnp_point import xz_plane_dnp_point


@add_citation('Concilio2022', 'J-driven DNP in solution')
def fig_5_spatial_distribution():
    """JDNP spatial distribution of proton DNP enhancement."""

    # Load the spin system
    sys, inter, bas, parameters = system_specification()

    # Set magnet field
    sys['magnet'] = 14.08

    # Experiment parameters
    parameters['mw_pwr'] = 2 * np.pi * 250e3
    parameters['t_evol'] = 20e-3

    # Set microwave offset frequency
    f_free = g2freq(parameters['g_ref'], sys['magnet'])
    f_trityl = g2freq(parameters['g_trityl'], sys['magnet'])
    parameters['mw_off'] = 2 * np.pi * (f_trityl - f_free)

    # Set the exchange coupling
    electron_zeeman_tensor = g2freq(inter['zeeman']['matrix'][1], sys['magnet'])
    electron_zeeman_iso = np.mean(np.diag(electron_zeeman_tensor))
    _, gamma_1H, _ = spin('1H')
    proton_zeeman_iso = sys['magnet'] * gamma_1H / (2 * np.pi)
    inter['coupling']['scalar'][1][2] = electron_zeeman_iso + proton_zeeman_iso

    # Specify coordinate arrays
    X = np.linspace(-30, 30, 30)
    Y = np.linspace(-30, 30, 30)
    Z = np.linspace(-30, 30, 30)

    # Preallocate answer arrays
    xy_dnp = np.full((len(X), len(Y)), np.nan)
    xz_dnp = np.full((len(X), len(Z)), np.nan)

    # Get a figure going
    fig = kfigure()
    scale_figure(np.array([1.75, 1.0]))
    ax1, ax2 = fig.subplots(1, 2)

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # XY plane scan, Z=0
    for n in range(len(X)):
        # Parallel inner loop
        # KEEP: b615685cf2f8b5eb947523
        xy_dnp[n, :] = parfor(
            xy_plane_dnp_point,
            range(len(Y)),
            (parameters, inter, X, n, Y, sys, bas),
        )

        # Update the plot
        ax1.clear()
        im1 = ax1.imshow(xy_dnp, aspect='auto', extent=[Y[0], Y[-1], X[-1], X[0]], origin='upper', vmin=-200, vmax=1)
        ktitle(r'$Z=0$ plane', ax=ax1)
        ax1.set_aspect('equal')
        kxlabel('Proton Y coordinate, Angstrom', ax=ax1)
        kylabel('Proton X coordinate, Angstrom', ax=ax1)
        plt.draw()
        plt.pause(0.01)

    cb1 = plt.colorbar(im1, ax=ax1)
    cb1.set_label(r'$^{1}$H DNP @ 20 ms')

    # XZ plane scan, Y=0
    for n in range(len(X)):
        # Parallel inner loop
        # KEEP: d76f415b4c2c3eedd032d6
        xz_dnp[n, :] = parfor(
            xz_plane_dnp_point,
            range(len(Z)),
            (parameters, inter, X, n, Z, sys, bas),
        )

        # Update the plot
        ax2.clear()
        im2 = ax2.imshow(xz_dnp, aspect='auto', extent=[Z[0], Z[-1], X[-1], X[0]], origin='upper', vmin=-200, vmax=1)
        ktitle(r'$Y=0$ plane', ax=ax2)
        ax2.set_aspect('equal')
        kxlabel('Proton Z coordinate, Angstrom', ax=ax2)
        kylabel('Proton X coordinate, Angstrom', ax=ax2)
        plt.draw()
        plt.pause(0.01)

    cb2 = plt.colorbar(im2, ax=ax2)
    cb2.set_label(r'$^{1}$H DNP @ 20 ms')

    plt.show()

    spinach_capture(xy_dnp=xy_dnp, xz_dnp=xz_dnp)


if __name__ == '__main__':
    fig_5_spatial_distribution()
