"""
Simulation of the temperature dependence of the magnetisation of a
triple-Tb triangular complex - see Figure S27 and S28 in the Supple-
mentary Information of the following paper

               https://doi.org/10.1002/chem.201703842

Ligand field parameters and g-tensor for the J=6 ground term were
computed using the SINGLE_ANISO routine in MOLCAS.

Translated from triple_tb_eqmag_temp.m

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
def triple_tb_eqmag_temp():
    """Temperature dependence of magnetisation for a triple-Tb complex."""

    # Three J=6 terbium atoms
    sys = {}
    sys['isotopes'] = ['E13', 'E13', 'E13']

    # g-tensor eigenvalues
    g1v = np.array([1.497075749, 1.495252923, 1.481370349])
    g2v = np.array([1.496540374, 1.494559188, 1.482686210])
    g3v = np.array([1.497265940, 1.494866241, 1.481858735])

    # Spin-orbit corrections
    # to the DD couplings
    sys['enable'] = ['sodd']

    # g-tensor eigenvectors (rows)
    U1 = np.array(
        [[-0.847221, -0.510119, -0.148306], [-0.119123, -0.089636, 0.988825], [-0.517712, 0.855420, 0.015175]]
    )
    U2 = np.array([[0.632422, -0.325205, 0.703053], [-0.595957, 0.375537, 0.709794], [-0.494851, -0.867879, 0.043689]])
    U3 = np.array([[0.038754, -0.801228, 0.597102], [0.102049, -0.591253, -0.800003], [0.994024, 0.091937, 0.058852]])

    # g-tensor matrices
    g1 = U1 @ np.diag(g1v) @ U1.T
    g2 = U2 @ np.diag(g2v) @ U2.T
    g3 = U3 @ np.diag(g3v) @ U3.T
    inter = {}
    inter['zeeman'] = {'matrix': [g1, g2, g3]}

    # Tb atom coordinates
    inter['coordinates'] = [
        np.array([2.074806000, 1.089908000, -0.432651000]),
        np.array([-2.010910000, 1.254299000, -0.348424000]),
        np.array([-0.076869000, -2.348277000, -0.304763000]),
    ]

    # Exchange couplings (Spinach uses NMR convention)
    J = icm2hz(0.003)
    inter['coupling'] = {'scalar': [[None, J, J], [None, None, J], [None, None, None]]}

    # Ligand field rotations
    R1 = np.array(
        [
            [-0.84722146280957, -0.51011886371357, -0.14830555565586],
            [-0.11912258988979, -0.08963606761341, 0.98882515338191],
            [-0.51771189046879, 0.85542043479588, 0.01517492012673],
        ]
    )
    R2 = np.array(
        [
            [0.63242234003580, -0.32520539385769, 0.70305293942172],
            [-0.59595675112025, 0.37553661563385, 0.70979419630796],
            [-0.49485102265009, -0.86787885221622, 0.04368939525808],
        ]
    )
    R3 = np.array(
        [
            [0.03875378043232, -0.80122835625537, 0.59710239124837],
            [0.10204946466104, -0.59125348643743, -0.80000326345458],
            [0.99402417036237, 0.09193713019178, 0.05885161703387],
        ]
    )
    alp1, bet1, gam1 = dcm2euler(R1.T)
    alp2, bet2, gam2 = dcm2euler(R2.T)
    alp3, bet3, gam3 = dcm2euler(R3.T)

    # Stevens coefficients, Tb 1
    Bkq1 = {}
    Bkq1[2] = np.array(
        [0.14292463619745e00, 0.21658923202324e00, -0.33140926967160e01, 0.60032391844434e-01, -0.34446225851076e-01]
    )
    # fmt: off
    Bkq1[4] = np.array([ 0.23860615148267e-01,
                          0.12761921726717e-01,
                          0.29178580341228e-01,
                          0.12249490958578e-01,
                         -0.24899958599662e-02,
                          0.10883918241352e-01,
                          0.49198314453769e-01,
                         -0.52016603964636e-01,
                         -0.63954337288585e-02])
    # fmt: on
    # fmt: off
    Bkq1[6] = np.array([ 0.30409866363673e-03,
                          0.29055196625909e-03,
                         -0.24291094887073e-03,
                          0.64765806167618e-04,
                         -0.29681455189744e-03,
                         -0.17518004787538e-03,
                          0.20738256831800e-04,
                         -0.10671420915421e-03,
                         -0.33590415849587e-03,
                          0.49759784841870e-04,
                          0.22330758826760e-03,
                         -0.51574662254096e-03,
                         -0.61867616051731e-05])
    # fmt: on

    # Stevens coefficients, Tb 2
    Bkq2 = {}
    Bkq2[2] = np.array(
        [-0.51308162627882e00, 0.12361510240242e00, -0.29158352524191e01, -0.13816191875976e00, 0.60439671867331e00]
    )
    # fmt: off
    Bkq2[4] = np.array([-0.11150671922993e-01,
                         -0.49436450765688e-01,
                          0.34377773356676e-01,
                          0.10415820652642e-01,
                         -0.28467231045610e-02,
                         -0.23517312106687e-01,
                         -0.45075159919989e-01,
                          0.44560867597321e-01,
                          0.18374163635278e-01])
    # fmt: on
    # fmt: off
    Bkq2[6] = np.array([ 0.21927537442048e-03,
                          0.38729833587733e-03,
                          0.85024371415302e-04,
                          0.42987699294441e-04,
                         -0.16454995657660e-03,
                         -0.71362754056714e-04,
                          0.20788985051287e-04,
                          0.15821585623698e-03,
                          0.39742053551055e-03,
                         -0.72357337431331e-04,
                         -0.35652585204448e-03,
                          0.10321196261628e-03,
                          0.17006270652148e-03])
    # fmt: on

    # Stevens coefficients, Tb 3
    Bkq3 = {}
    Bkq3[2] = np.array(
        [0.60574413436613e00, -0.16204396070300e00, -0.31067317436176e01, -0.27421710020226e00, 0.65151096146868e00]
    )
    # fmt: off
    Bkq3[4] = np.array([-0.30653118498582e-02,
                         -0.12350202833528e+00,
                         -0.15320664291983e-01,
                         -0.24104929479275e-01,
                         -0.36788283598152e-02,
                         -0.14303634455007e-01,
                          0.39627670779535e-01,
                         -0.99068260124337e-03,
                          0.23074798079080e-01])
    # fmt: on
    # fmt: off
    Bkq3[6] = np.array([-0.17289907271010e-03,
                         -0.15619075817764e-03,
                         -0.14202820722595e-03,
                          0.38681172246870e-03,
                          0.45947107590599e-04,
                          0.17542915055988e-03,
                          0.23660815730785e-04,
                          0.20081385547536e-03,
                         -0.33649492646116e-03,
                         -0.10978719724285e-03,
                         -0.26497047244238e-03,
                         -0.93670145366188e-03,
                          0.21149957398903e-03])
    # fmt: on

    # Convert to irreducible spherical tensors
    for k in [2, 4, 6]:
        Bkq1[k] = icm2hz(Bkq1[k])
        Bkq2[k] = icm2hz(Bkq2[k])
        Bkq3[k] = icm2hz(Bkq3[k])
        Bkq1[k] = wigner(k, alp1, bet1, gam1) @ stev2sph(k, Bkq1[k])
        Bkq2[k] = wigner(k, alp2, bet2, gam2) @ stev2sph(k, Bkq2[k])
        Bkq3[k] = wigner(k, alp3, bet3, gam3) @ stev2sph(k, Bkq3[k])

    # Supply to Spinach (different LFT for each Tb atom)
    inter['giant'] = {}
    # fmt: off
    inter['giant']['coeff'] = [
        [[0, 0, 0], Bkq1[2], [0, 0, 0, 0, 0, 0, 0], Bkq1[4],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Bkq1[6]],
        [[0, 0, 0], Bkq2[2], [0, 0, 0, 0, 0, 0, 0], Bkq2[4],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Bkq2[6]],
        [[0, 0, 0], Bkq3[2], [0, 0, 0, 0, 0, 0, 0], Bkq3[4],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Bkq3[6]]]
    # fmt: on
    # fmt: off
    inter['giant']['euler'] = [
        [[0, 0, 0], [0, 0, 0], [0, 0, 0],
         [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0],
         [0, 0, 0], [0, 0, 0], [0, 0, 0]],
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

        # Get theoretical chi*T in cm^3*K/mol
        T_arr = np.array(T, dtype=float)
        chi_theo = 0.5585 * T_arr * (Mz / sys['magnet'])

        # Do the plotting (theory)
        plt.cla()
        plt.plot(T, chi_theo, '-')
        kxlabel('Temperature, Kelvin')
        kylabel(r'$\chi T$, cm$^{3}$ K/mol')

        # Do the plotting (experiment)
        data_path = demodata_path('mat', 'triple_tb_eqmag.mat')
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
    triple_tb_eqmag_temp()
