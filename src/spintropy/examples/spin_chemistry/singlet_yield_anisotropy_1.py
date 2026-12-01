"""
Singlet yield anisotropy calculation for a radical pair
using exponential recombination kinetics model.

Translated from singlet_yield_anisotropy_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    h.j.hogben@chem.ox.ac.uk
    peter.hore@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import basis, create, gauss2mhz, get_hull, kfigure, kgrid, powder, rydmr_exp, spinach_capture


def singlet_yield_anisotropy_1():
    """Singlet yield anisotropy for a radical pair."""

    # Unit magnet (field sweep)
    sys = {'magnet': 1}

    # System specification
    sys['isotopes'] = ['E', 'E', '1H']
    inter = {'zeeman': {'scalar': [2.0023, 2.0023, 0]}}

    # Coupling tensor (full 3x3 matrix)
    n = 3
    inter['coupling'] = {'matrix': [[None] * n for _ in range(n)]}
    inter['coupling']['matrix'][0][2] = gauss2mhz(np.array([[5e6, 0, 0], [0, 4e6, 0], [0, 0, 10e6]]))

    # Basis set
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['fields'] = 50e-6
    parameters['rates'] = 2e6
    parameters['electrons'] = [0, 1]
    parameters['grid'] = 'leb_2ang_rank_71'
    parameters['spins'] = ['E']
    parameters['needs'] = ['zeeman_op']
    parameters['sum_up'] = 0

    # Simulation
    yields = powder(spin_system, rydmr_exp, parameters, 'labframe')
    grid = parameters['sph_grid']

    # Preprocessing
    yields = np.concatenate(yields)
    yields = yields - np.sum(yields * grid['weights'])

    # Plotting
    hull, _ = get_hull(grid['betas'], grid['gammas'])
    x = (yields * np.sin(grid['betas']) * np.cos(grid['gammas'])).ravel()
    y = (yields * np.sin(grid['betas']) * np.sin(grid['gammas'])).ravel()
    z = (yields * np.cos(grid['betas'])).ravel()
    c = np.sqrt(x**2 + y**2 + z**2)

    # Surface coloured by the distance from the origin
    fig = kfigure()
    ax = fig.add_subplot(111, projection='3d')
    tri = ax.plot_trisurf(x, y, z, triangles=hull, cmap='viridis', edgecolor='gray', linewidth=0.25, alpha=0.8)
    tri.set_array(c[hull].mean(axis=1))
    tri.set_clim(c.min(), c.max())

    # Grid, limits tight on the data, equal data aspect
    kgrid(ax)
    ax.set_xlim(x.min(), x.max(), view_margin=0)
    ax.set_ylim(y.min(), y.max(), view_margin=0)
    ax.set_zlim(z.min(), z.max(), view_margin=0)
    ax.set_aspect('equal', adjustable='box')

    # At most four tick intervals on the short horizontal axes, so that their labels do not overlap
    ax.locator_params(axis='x', nbins=4)
    ax.locator_params(axis='y', nbins=4)

    # Default three-dimensional view, orthographic
    ax.view_init(elev=30, azim=-127.5)
    ax.set_proj_type('ortho')
    plt.show()

    spinach_capture(x=x, y=y, z=z)


if __name__ == '__main__':
    singlet_yield_anisotropy_1()
