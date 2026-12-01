"""
Simulation of the temperature dependence of the magnetisation of a
triple-Dy triangular complex - see Figure S27 and S28 in the Supple-
mentary Information of the following paper

               https://doi.org/10.1002/chem.201703842

Ligand field parameters and g-tensor for the J=15/2 ground term were
computed using the SINGLE_ANISO routine in MOLCAS.

Translated from triple_dy_eqmag_temp.m

Calculation time: hours

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os

from spintropy.demodata import demodata_path
import numpy as np
import scipy.io as sio

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    dcm2euler,
    eqmag,
    euler2dcm,
    icm2hz,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    spinach_capture,
    stev2sph,
    wigner,
)


@add_citation('Goura2017', 'Zn3Ln3 Dy3 single-molecule magnet parameters')
def triple_dy_eqmag_temp():
    """Temperature dependence of magnetisation for a triple-Dy complex."""

    # Three J=15/2 dysprosium atoms
    sys = {}
    sys['isotopes'] = ['E16', 'E16', 'E16']

    # g-tensor eigenvalues
    g_eigs = np.array([1.325781502, 1.322640525, 1.317917615])

    # Spin-orbit corrections
    # to the DD couplings
    sys['enable'] = ['sodd']

    # g-tensor eigenvectors
    U3 = np.array([[-0.507708, 0.520032, 0.686877], [-0.589399, 0.371842, -0.717177], [-0.628364, -0.768961, 0.117719]])

    # g-tensor matrix
    g3 = U3.T @ np.diag(g_eigs) @ U3

    # Triangle arrangement
    R120 = euler2dcm(0, 0, -2 * np.pi / 3)
    g2 = R120 @ g3 @ R120.T
    g1 = R120 @ g2 @ R120.T

    # Data supplied to Spinach
    inter = {}
    inter['zeeman'] = {'matrix': [g1, g2, g3]}

    # Dy atom coordinates
    inter['coordinates'] = [
        np.array([0.011931000, 7.936473000, 12.476785000]),
        np.array([2.024747000, 11.464103000, 12.476785000]),
        np.array([-2.036678000, 11.443438000, 12.476785000]),
    ]

    # Exchange couplings (Spinach uses NMR convention)
    J = icm2hz(0.0063)
    inter['coupling'] = {'scalar': [[None, J, J], [None, None, J], [None, None, None]]}

    # Rotate the ligand field into the molecular frame
    R = np.array(
        [
            [-0.00244652355382, 0.10885648156199, 0.99405446578366],
            [-0.90442270078080, 0.42385563577788, -0.04864132329304],
            [-0.42663051090478, -0.89916442681040, 0.09741530025544],
        ]
    )
    alp, bet, gam = dcm2euler(R.T)

    # Stevens coefficients
    Bkq = {}
    Bkq[2] = np.array(
        [0.10326442519536e01, 0.87708188068863e00, -0.18677405749006e01, 0.91671003105747e-01, 0.21762357826531e00]
    )
    # fmt: off
    Bkq[4] = np.array([ 0.11295055284297e-01,
                        -0.10066233934224e-01,
                        -0.13233111716614e-01,
                        -0.71197744039963e-02,
                         0.96641829711565e-03,
                        -0.35617075647864e-02,
                         0.17555195686494e-01,
                        -0.14706928649860e-01,
                         0.83452445804378e-02])
    # fmt: on
    # fmt: off
    Bkq[6] = np.array([-0.21293172047501e-03,
                         0.40418140640703e-03,
                        -0.31028761183788e-04,
                        -0.53546889849400e-04,
                         0.10980961975085e-03,
                         0.16627815256680e-03,
                        -0.64316087884035e-05,
                         0.10520043927213e-03,
                        -0.16007101746115e-03,
                        -0.24045075061691e-04,
                        -0.24385297781429e-03,
                         0.10725179140414e-03,
                        -0.15569612484251e-03])
    # fmt: on

    # Convert to irreducible spherical tensors and rotate
    Bkq3 = {}
    for k in [2, 4, 6]:
        Bkq[k] = icm2hz(Bkq[k])
        Bkq3[k] = wigner(k, alp, bet, gam) @ stev2sph(k, Bkq[k])

    # Supply to Spinach (same LFT for all three Dy atoms)
    # fmt: off
    coeff_one = [[0, 0, 0], Bkq3[2],
                 [0, 0, 0, 0, 0, 0, 0], Bkq3[4],
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Bkq3[6]]
    # fmt: on
    inter['giant'] = {}
    inter['giant']['coeff'] = [coeff_one, coeff_one, coeff_one]
    # fmt: off
    inter['giant']['euler'] = [
        [[+2 * np.pi / 3, 0, 0], [+2 * np.pi / 3, 0, 0],
         [+2 * np.pi / 3, 0, 0], [+2 * np.pi / 3, 0, 0],
         [+2 * np.pi / 3, 0, 0], [+2 * np.pi / 3, 0, 0]],
        [[-2 * np.pi / 3, 0, 0], [-2 * np.pi / 3, 0, 0],
         [-2 * np.pi / 3, 0, 0], [-2 * np.pi / 3, 0, 0],
         [-2 * np.pi / 3, 0, 0], [-2 * np.pi / 3, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0],
         [0, 0, 0], [0, 0, 0], [0, 0, 0]]]
    # fmt: on

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spherical powder grid
    parameters = {}
    parameters['grid'] = 'leb_2ang_rank_11'

    # Magnet field
    sys['magnet'] = 0.1

    # Temperature range
    # fmt: off
    T = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 35, 40, 45,
         50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
         170, 180, 190, 200, 250, 300]
    # fmt: on

    # Preallocate the answer
    Mz = np.full(len(T), np.nan)
    kfigure()

    # Scan the temperature
    for n in range(len(T)):
        # Set the temperature
        inter['temperature'] = T[n]

        # Run Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Compute equilibrium magnetisation
        mag = eqmag(spin_system, parameters)

        # Take the Z component
        Mz[n] = mag[2]

        # Get theoretical chi in cm^3*K/mol
        T_arr = np.array(T, dtype=float)
        chi_theo = 0.5585 * T_arr * (Mz / sys['magnet'])

        # Do the plotting (theory)
        plt.cla()
        plt.plot(T, chi_theo, '-')
        kxlabel('Temperature, Kelvin')
        kylabel(r'$\chi T$, cm$^{3}$ K/mol')

        # Do the plotting (experiment)
        data_path = demodata_path('mat', 'triple_dy_eqmag.mat')
        if os.path.isfile(data_path):
            expt = sio.loadmat(data_path)
            plt.plot(expt['temperature'].ravel(), expt['chiT'].ravel(), 'o')

        kgrid()
        plt.gca().set_box_aspect(None)
        plt.gca().set_ymargin(0.07)
        plt.draw()
        plt.pause(0.01)

    plt.show()

    spinach_capture(T=T, chi_theo=chi_theo)


if __name__ == '__main__':
    triple_dy_eqmag_temp()
