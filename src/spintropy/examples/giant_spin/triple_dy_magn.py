"""
Simulation of a finite-speed magnetic field sweep experiment for a
single crystal of a triple-Dy triangular complex in a micro-SQUID,
see Figure S24 in the Supplementary Information of

               https://doi.org/10.1002/chem.201703842

Ligand field parameters and g-tensor for the J=15/2 ground term were
computed using the SINGLE_ANISO routine in MOLCAS.

Translated from triple_dy_magn.m

Calculation time: hours

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    dcm2euler,
    euler2dcm,
    fieldscan_magn,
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
def triple_dy_magn():
    """Magnetisation during a field sweep for a triple-Dy complex."""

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

    # Coordinates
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
    Bkq[4] = np.array(
        [
            0.11295055284297e-01,
            -0.10066233934224e-01,
            -0.13233111716614e-01,
            -0.71197744039963e-02,
            0.96641829711565e-03,
            -0.35617075647864e-02,
            0.17555195686494e-01,
            -0.14706928649860e-01,
            0.83452445804378e-02,
        ]
    )
    Bkq[6] = np.array(
        [
            -0.21293172047501e-03,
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
            -0.15569612484251e-03,
        ]
    )

    # Convert to irreducible spherical tensors
    Bkq3 = {}
    for k in [2, 4, 6]:
        Bkq[k] = icm2hz(Bkq[k])
        Bkq3[k] = wigner(k, alp, bet, gam) @ stev2sph(k, Bkq[k])

    # Supply to Spinach (same LFT for all three Dy atoms)
    coeff_one = [[0, 0, 0], Bkq3[2], [0, 0, 0, 0, 0, 0, 0], Bkq3[4], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Bkq3[6]]
    inter['giant'] = {}
    inter['giant']['coeff'] = [coeff_one, coeff_one, coeff_one]
    inter['giant']['euler'] = [
        [
            [+2 * np.pi / 3, 0, 0],
            [+2 * np.pi / 3, 0, 0],
            [+2 * np.pi / 3, 0, 0],
            [+2 * np.pi / 3, 0, 0],
            [+2 * np.pi / 3, 0, 0],
            [+2 * np.pi / 3, 0, 0],
        ],
        [
            [-2 * np.pi / 3, 0, 0],
            [-2 * np.pi / 3, 0, 0],
            [-2 * np.pi / 3, 0, 0],
            [-2 * np.pi / 3, 0, 0],
            [-2 * np.pi / 3, 0, 0],
            [-2 * np.pi / 3, 0, 0],
        ],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ]

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Temperature in Kelvin
    inter['temperature'] = 0.03

    # This must be set to 1 Tesla
    sys['magnet'] = 1.0

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters, fields in Tesla, sweep time in seconds
    parameters = {}
    parameters['fields'] = [0, 1]
    parameters['npoints'] = 5000
    parameters['sweep_time'] = 1e-5
    parameters['orientation'] = [0, np.pi / 2, 0]
    parameters['nstates'] = 64

    # Run the experiment
    fields, z_magn = fieldscan_magn(spin_system, parameters)

    # Plot the results
    kfigure()
    plt.plot(fields, z_magn)
    kxlabel('Magnetic field, Tesla')
    kylabel('Magnetisation')
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.07)
    plt.show()

    spinach_capture(fields=fields, z_magn=z_magn)


if __name__ == '__main__':
    triple_dy_magn()
