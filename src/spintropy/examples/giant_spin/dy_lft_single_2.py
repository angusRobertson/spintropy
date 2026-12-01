"""
A demonstration that most lanthanide complexes are in the ZFS limit
for the purposes of relaxation theory. One of the figures from our
forthcoming papers on the subject.

Translated from dy_lft_single_2.m

Calculation time: hours.

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import basis, create, dcm2euler, fieldscan_enlev, icm2hz, spinach_capture, stev2sph, wigner


def dy_lft_single_2():
    """ZFS limit demonstration for a single Dy(III) ion."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 1.0

    # Single Dy ion
    sys['isotopes'] = ['E16']

    # Real g-tensor
    D = np.array([1.322766699, 1.324261429, 1.328750739])
    V = np.array([[0.566995, -0.819250, 0.085715], [0.762814, 0.561489, 0.320696], [-0.310858, -0.116448, 0.943296]])
    inter = {}
    inter['zeeman'] = {'matrix': [V.T @ np.diag(D) @ V]}

    # Rotate the ligand field into the molecular frame
    R = np.array(
        [
            [0.56699461681939, -0.81924972266747, 0.08571462189795],
            [0.76281364538368, 0.56148878891791, 0.32069562257063],
            [-0.31085759909370, -0.11644840844243, 0.94329598814843],
        ]
    )
    alp, bet, gam = dcm2euler(R.T)

    # Ligand field parameters (MOLCAS)
    Bkq = {}
    Bkq[2] = np.array(
        [0.14365204369342e-01, -0.61531135748287e-01, 0.23619823798400e01, -0.15447162033345e00, -0.10971445533015e01]
    )
    # fmt: off
    Bkq[4] = np.array([-0.32862425456238e-01,
                         0.24378068363721e-01,
                        -0.57191655094048e-02,
                        -0.27467726145967e-01,
                         0.31055525736595e-02,
                         0.72000950135235e-02,
                        -0.13083689485342e-01,
                        -0.32573249739364e-01,
                        -0.16118273163304e-01])
    # fmt: on
    # fmt: off
    Bkq[6] = np.array([-0.61447247154955e-04,
                         0.62131530851511e-03,
                         0.14999995093883e-03,
                         0.10986805603157e-03,
                        -0.16773172829085e-03,
                        -0.17727850671693e-03,
                         0.62056810317789e-05,
                        -0.25339852925514e-04,
                        -0.11398439843870e-03,
                         0.38226216128378e-03,
                        -0.28082485105398e-05,
                         0.65043175487855e-03,
                         0.89676120791658e-04])
    # fmt: on

    # Convert to irreducible spherical tensors
    SBkq = {}
    for k in [2, 4, 6]:
        Bkq[k] = icm2hz(Bkq[k])
        SBkq[k] = wigner(k, alp, bet, gam) @ stev2sph(k, Bkq[k])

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

    # Experiment parameters
    parameters = {}
    parameters['fields'] = [0, 500]
    parameters['npoints'] = 1000
    parameters['orientation'] = [0, 0, 0]
    parameters['nstates'] = 16

    # Run the simulation
    # DIV: 34f45b8fb5e4ce99a4809f
    level_energies, _ = fieldscan_enlev(spin_system, parameters)

    spinach_capture(level_energies=level_energies)


if __name__ == '__main__':
    dy_lft_single_2()
