"""
A comparison between a point model fit and a multipole model
fit described in

           http://dx.doi.org/10.1039/c6cp05437d

in a situation where the probability density of the paramag-
netic centre is certainly not a point (four randomly placed
Gaussians are used).

Translated from point_vs_distr.m

Calculation time: minutes

MATLAB implementation author(s):

    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    kpcs,
    ippcs,
    ilpcs,
    points2mult,
    euler2dcm,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    klegend,
    volplot,
)


@add_citation('Suturina2016', 'Distributed model of mobile spin label PCS')
def point_vs_distr():
    """Point model vs multipole model PCS fitting comparison."""

    # Size of the cube containing the Gaussians, Angstrom
    bounding_cube_size = 3

    # Randomly positioned Gaussian centroids
    # DIV: cbe92337d79942a82acb93
    c = bounding_cube_size * np.random.rand(4, 3) - bounding_cube_size / 2

    # Gaussian standard deviations, Angstrom
    sigma = 0.5

    # Number of points in each dimension of the 3D grid
    npoints = 64

    # Grid extents, Angstrom
    blind_radius = 5
    layer_thickness = 10
    a = blind_radius + layer_thickness
    ext = np.array([-a, a, -a, a, -a, a])

    # Get a 3D grid
    lin = np.linspace(-a, a, npoints)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing='ij')

    # Get the normalized density
    rho = (
        1
        / (np.sqrt(2 * np.pi) * sigma) ** 3
        * (
            np.exp(-((X - c[0, 0]) ** 2 + (Y - c[0, 1]) ** 2 + (Z - c[0, 2]) ** 2) / (2 * sigma**2))
            + np.exp(-((X - c[1, 0]) ** 2 + (Y - c[1, 1]) ** 2 + (Z - c[1, 2]) ** 2) / (2 * sigma**2))
            + np.exp(-((X - c[2, 0]) ** 2 + (Y - c[2, 1]) ** 2 + (Z - c[2, 2]) ** 2) / (2 * sigma**2))
            + np.exp(-((X - c[3, 0]) ** 2 + (Y - c[3, 1]) ** 2 + (Z - c[3, 2]) ** 2) / (2 * sigma**2))
        )
        / 4
    )

    # Number of randomly placed nuclei
    n_nuclei = 100

    # Random positions for the nuclei within a spherical layer
    # DIV: cbe92337d79942a82acb93
    theta = np.pi * np.random.rand(n_nuclei)
    phi = 2 * np.pi * np.random.rand(n_nuclei)
    blind_radius = 5
    layer_thickness = 10
    r = layer_thickness * np.random.rand(n_nuclei) + blind_radius
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)

    # Plot density and nuclei
    # DIV: d5251b1f4eb6a8874c71db
    kfigure()
    volplot(rho, ext)
    plt.gca().plot(x, y, z, 'b.')
    plt.draw()

    # A random susceptibility tensor (cubic Angstroms)
    ax_val = -0.45
    rh = -0.05
    R = euler2dcm(np.pi / 3, np.pi / 4, np.pi / 5)
    chi = R @ np.diag([(-ax_val / 3 + rh), (-ax_val / 3 - rh), (2 * ax_val / 3)]) @ R.T

    # Pad density with zeros (two volumes each side) to avoid PBC effects
    pad_size = 2
    pad_width = [(pad_size * s, pad_size * s) for s in rho.shape]
    pad_density = np.pad(rho, pad_width, mode='constant', constant_values=0)

    # Update grid extents to include the padded samples
    ext = ext + np.array([-1, 1, -1, 1, -1, 1]) * pad_size * rho.shape[0] * (ext[1] - ext[0]) / (npoints - 1)

    # Compute PCS exactly using FFT method for PDE equation
    expt_pcs, _ = kpcs(pad_density, chi, ext, np.column_stack([x, y, z]), 'fft')

    # Fit the results with the point model
    mxyz_p, chi_p, pred_pcs_p, s_mxyz_p, s_chi_p = ippcs(np.column_stack([x, y, z]), np.array([0, 0, 0]), expt_pcs)

    # Define the ranks of multipole moments to be considered
    ranks = [0, 1, 2]

    # Fit the results with the multipole model up to second rank
    mxyz_m, chi_m, Ilm, pred_pcs_m, s_mxyz_m, s_chi_m, s_Ilm = ilpcs(
        np.column_stack([x, y, z]), expt_pcs, ranks, np.array([0, 0, 0]), compute_stats=True
    )

    # Print the true values
    print('\nTRUE VALUES')
    print('-----------')
    print('Susceptibility tensor (cubic Angstrom):')
    print(chi)

    # Print the point model results
    print('\nPOINT APPROXIMATION')
    print('-------------------')
    print('Paramagnetic centre position (Angstrom):')
    print(mxyz_p)
    print('Standard deviation (Angstrom):')
    print(s_mxyz_p)
    print()
    print('Susceptibility tensor (cubic Angstrom):')
    print(chi_p)
    print('Standard deviation (cubic Angstrom):')
    print(s_chi_p)

    # Print the multipole model results
    print('\nMULTIPOLE APPROXIMATION')
    print('-----------------------')
    print('Origin (Angstrom):')
    print(mxyz_m)
    print('Standard deviation (Angstrom):')
    print(s_mxyz_m)
    print()
    print('Susceptibility tensor (cubic Angstrom):')
    print(chi_m)
    print('Standard deviation (cubic Angstrom):')
    print(s_chi_m)

    # Plot the diagnostics
    r_dist = np.sqrt(x**2 + y**2 + z**2)
    kfigure()
    plt.plot(r_dist, pred_pcs_p - expt_pcs, 'bo')
    plt.plot(r_dist, pred_pcs_m - expt_pcs, 'ro')
    kgrid()
    kxlabel('Distance from the origin, Angstrom')
    kylabel('PCS fitting error (ppm)')
    klegend(['point model', 'delocalised model'], loc='best')
    plt.show()

    # Compare fitted multipole moments with the original ones
    Ilm0 = points2mult(
        np.column_stack([X.ravel(order='F'), Y.ravel(order='F'), Z.ravel(order='F')]),
        mxyz_m,
        rho.ravel(order='F'),
        [0, 1, 2],
        'grid',
    )
    print('Moments of the true density:')
    print(np.concatenate(Ilm0))
    print('Moments recovered from PCS fitting:')
    print(np.concatenate(Ilm))
    print('Standard deviations from PCS fitting:')
    print(np.concatenate(s_Ilm))


if __name__ == '__main__':
    point_vs_distr()
