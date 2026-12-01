"""
Distributed fit for the S166C mutant dataset for human carbonic
anhydrase II. The system and the method are described in:

                  http://dx.doi.org/10.1039/c6sc03736d

A step-by-step tutorial is available here:

http://spindynamics.org/wiki/index.php?title=Pseudocontact_shift_analysis

Translated from s166c_kuprov.m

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

from spintropy import add_citation, chi_eff, ipcs, spinach_capture


@add_citation('Suturina2017', 'Spin label position distributions from PCS')
def s166c_kuprov():
    """Distributed (Kuprov equation) fit for the S166C mutant PCS data."""

    # Load experimental data
    data = sio.loadmat(demodata_path('mat', 'carb_anh', 's166c_expt.mat'))
    expt_pcs = data['expt_pcs'].flatten()
    xyz = data['xyz']
    xyz_all = data['xyz_all']

    # Load susceptibility tensor
    chi_data = sio.loadmat(demodata_path('mat', 'carb_anh', 's166c_chi_eff.mat'))
    chi = chi_data['chi']

    # Set inverse problem parameters
    parameters = {}
    parameters['equation'] = 'kuprov'
    parameters['plot'] = ['diagnostics', 'density', 'molecule', 'tightzoom', 'box']
    parameters['box_cent'] = np.array([-14.0, -3.6, -11.0])
    parameters['box_size'] = np.array([20.0, 20.0, 20.0])
    parameters['margins'] = 50 * np.ones(6)
    parameters['confine'] = np.array([3.0, 12.0])
    parameters['sharpen'] = 1.0
    parameters['xyz_all'] = xyz_all
    parameters['expt_pcs'] = expt_pcs
    parameters['xyz'] = xyz
    parameters['chi'] = chi
    parameters['gpu'] = True

    # Solve and refine the grid
    for n in [64, 128, 256]:
        source_cube, ranges = ipcs(parameters, n, 0.21)[:2]
        parameters['guess'] = source_cube

    # Get the new susceptibility tensor
    chi, _ = chi_eff(source_cube, ranges, xyz, expt_pcs)
    print('Effective susceptibility tensor: ')
    print(chi)

    spinach_capture(chi=chi)


if __name__ == '__main__':
    s166c_kuprov()
