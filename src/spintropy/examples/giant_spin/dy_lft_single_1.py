"""
Reproduction of MOLCAS results with the Ligand Field Theory model
for a single Dy(III) ion.

Translated from dy_lft_single_1.m

Calculation time: seconds

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import basis, create, dcm2euler, eig, geffect, icm2hz, num2str, spinach_capture, stev2sph, wigner


def dy_lft_single_1():
    """Reproduction of MOLCAS results with the LFT model for Dy(III)."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 0

    # Single Dy ion
    sys['isotopes'] = ['E16']

    # Real g-tensor
    D = np.array([1.325781, 1.322640, 1.317917])
    V = np.array([[-0.507708, 0.520032, 0.686877], [-0.589399, 0.371842, -0.717177], [-0.628364, -0.768961, 0.117719]])
    inter = {}
    inter['zeeman'] = {'matrix': [V.T @ np.diag(D) @ V]}

    # Rotate the ligand field into the molecular frame
    R = np.array(
        [
            [-0.00244652355382, 0.10885648156199, 0.99405446578366],
            [-0.90442270078080, 0.42385563577788, -0.04864132329304],
            [-0.42663051090478, -0.89916442681040, 0.09741530025544],
        ]
    )
    alp, bet, gam = dcm2euler(R.T)

    # Liza - this needs more decimal places
    rkd = np.array([[-0.2821, 0.7292, 0.6234], [0.2751, -0.5610, 0.7807], [0.9191, 0.3918, -0.0423]])
    a, b, g = dcm2euler(rkd.T)

    # Ligand field parameters (MOLCAS)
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

    # Convert to irreducible spherical tensors
    SBkq = {}
    for k in [2, 4, 6]:
        Bkq[k] = icm2hz(Bkq[k])
        SBkq[k] = wigner(k, a, b, g) @ wigner(k, alp, bet, gam) @ stev2sph(k, Bkq[k])

    # Supply to Spinach
    inter['giant'] = {}
    # fmt: off
    inter['giant']['coeff'] = [[[0, 0, 0], SBkq[2],
                                [0, 0, 0, 0, 0, 0, 0], SBkq[4],
                                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], SBkq[6]]]
    # fmt: on
    # fmt: off
    inter['giant']['euler'] = [[[0, 0, 0], [0, 0, 0], [0, 0, 0],
                                [0, 0, 0], [0, 0, 0], [0, 0, 0]]]
    # fmt: on

    # Formalism specification
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Display Spinach answer
    D_eig, _ = eig(geffect(spin_system, [0, 1]))
    print('  ')
    print('Spinach results:')
    print('Eigenvalues: ' + num2str(np.real(D_eig)))

    # Display MOLCAS answer
    print('  ')
    print('MOLCAS results:')
    print('Eigenvalues: 19.2967    0.0529       0.0579')

    # The eigenvalues as the matrix the comparison joins on
    spinach_capture(D=np.diag(D_eig))


if __name__ == '__main__':
    dy_lft_single_1()
