"""
Electron location and susceptibility tensor recovery from experimental
PCS data using multipolar electron model. Experimental data kindly
provided by Gottfried Otting (Australian National University).

Translated from tm_1igv_mult_fit.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.io as sio

from spintropy.demodata import demodata_path

import matplotlib.pyplot as plt

from spintropy import ilpcs, kfigure, kgrid, kxlabel, kylabel, spinach_capture


def tm_1igv_mult_fit():
    """Multipolar fit for calbindin PCS data."""

    # Load experimental data
    data = sio.loadmat(demodata_path('mat', 'tm_1igv_pcs.mat'))
    expt_pcs = data['expt_pcs'].flatten()
    x = data['x'].flatten()
    y = data['y'].flatten()
    z = data['z'].flatten()
    xyz = np.column_stack([x, y, z])

    # Solve the inverse problem
    mxyz, chi, _, pred_pcs = ilpcs(xyz, expt_pcs, [0, 1, 2], np.array([-5, 5, -15]))[:4]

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

    # Report the parameters
    print('Susceptibility tensor:')
    print(chi)
    print('Point electron location:')
    print(mxyz)

    spinach_capture(pred_pcs=pred_pcs, chi=chi, mxyz=mxyz)


if __name__ == '__main__':
    tm_1igv_mult_fit()
