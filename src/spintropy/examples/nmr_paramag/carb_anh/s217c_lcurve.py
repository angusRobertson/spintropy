"""
L-curves for the S217C mutant dataset for human carbonic anhydrase
II. The system and the method are described in:

                  http://dx.doi.org/10.1039/c6sc03736d

A step-by-step tutorial is available here:

http://spindynamics.org/wiki/index.php?title=Pseudocontact_shift_analysis

Translated from s217c_lcurve.m

Calculation time: minutes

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

from spintropy import add_citation, lcurve, num2str, parfor, spinach_capture
from spintropy.examples.nmr_paramag.ipcs_lcurve_point import ipcs_lcurve_point


@add_citation('Suturina2017', 'Spin label position distributions from PCS')
def s217c_lcurve():
    """L-curve analysis for the S217C mutant PCS inverse problem."""

    # Load experimental data
    data = sio.loadmat(demodata_path('mat', 'carb_anh', 's217c_expt.mat'))
    expt_pcs = data['expt_pcs'].flatten()
    xyz = data['xyz']
    xyz_all = data['xyz_all']

    # Load susceptibility tensor
    chi_data = sio.loadmat(demodata_path('mat', 'carb_anh', 's217c_chi_eff.mat'))
    chi = chi_data['chi']

    # Solver parameters
    parameters = {}
    parameters['plot'] = []
    parameters['equation'] = 'kuprov'
    parameters['box_cent'] = np.array([-21.8, -18.4, 20.2])
    parameters['box_size'] = np.array([50.0, 50.0, 50.0])
    parameters['margins'] = 50 * np.ones(6)
    parameters['confine'] = np.array([2.0, 12.0])
    parameters['sharpen'] = 0.0
    parameters['xyz_all'] = xyz_all
    parameters['expt_pcs'] = expt_pcs
    parameters['xyz'] = xyz
    parameters['chi'] = chi
    parameters['gpu'] = True

    # Regularisation parameter array
    lam = 10.0 ** np.linspace(-2.0, 2.0, 30)

    # Result arrays
    err = np.zeros(30)
    reg = np.zeros(30)

    # Run the regularisation parameter scan
    results = parfor(ipcs_lcurve_point, range(30), (parameters, 64, lam))
    for n, (err_n, reg_n) in enumerate(results):
        err[n] = err_n
        reg[n] = reg_n

    # L-curve analysis
    S = lcurve(lam, err, reg, 'log')
    print('Suggested smoothing parameter: ' + num2str(S))

    spinach_capture(S=S)


if __name__ == '__main__':
    s217c_lcurve()
