"""
Multipolar fit for the S166C mutant dataset for human carbonic
anhydrase II. The system and the method are described in:

                  http://dx.doi.org/10.1039/c6sc03736d

A step-by-step tutorial is available here:

http://spindynamics.org/wiki/index.php?title=Pseudocontact_shift_analysis

Translated from s166c_mult.m

Calculation time: seconds

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    daniel.haeussinger@unibas.ch
    kaspar.zimmermann@unibas.ch
    maxim.yulikov@phys.chem.ethz.ch
    luca.garbuio@psi.ch
    gunnar.jeschke@phys.chem.ethz.ch
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
http://spindynamics.org/wiki/index.php?title=Pseudocontact_shift_analysis

"""

from __future__ import annotations

import numpy as np
import scipy.io as sio

from spintropy.demodata import demodata_path

import matplotlib.pyplot as plt

from spintropy import add_citation, ilpcs, kfigure, kgrid, kxlabel, kylabel, spinach_capture


@add_citation('Suturina2017', 'Spin label position distributions from PCS')
def s166c_mult():
    """Multipolar fit for the S166C mutant PCS data."""

    # Load experimental data
    data = sio.loadmat(demodata_path('mat', 'carb_anh', 's166c_expt.mat'))
    expt_pcs = data['expt_pcs'].flatten()
    xyz = data['xyz']

    # Solve the inverse problem
    mxyz, chi, _, pred_pcs = ilpcs(xyz, expt_pcs, [0, 1, 2], np.array([-15.0, -3.0, -10.0]))[:4]

    # Plot experimental vs predicted PCS
    kfigure()
    plt.plot(expt_pcs, pred_pcs, 'bo')
    all_vals = np.concatenate([expt_pcs, pred_pcs])
    plt.plot([np.min(expt_pcs), np.max(expt_pcs)], [np.min(expt_pcs), np.max(expt_pcs)], 'r-')
    kxlabel('Experimental PCS, ppm')
    kylabel('Predicted PCS, ppm')
    plt.xlim([np.min(all_vals), np.max(all_vals)])
    plt.ylim([np.min(all_vals), np.max(all_vals)])
    kgrid()
    plt.show()

    # Report and save the parameters
    print('Susceptibility tensor:')
    print(chi)
    print('Magnetic multipole centre location:')
    print(mxyz)

    spinach_capture(pred_pcs=pred_pcs, chi=chi, mxyz=mxyz)


if __name__ == '__main__':
    s166c_mult()
