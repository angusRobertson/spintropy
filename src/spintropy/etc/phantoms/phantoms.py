"""
MRI phantom library. Syntax:

    R1Ph, R2Ph, PDPh, dims, npts = phantoms(ph_name)

Parameters:

    ph_name  - character string giving the name of the
               phantom (see the function text)

Outputs:

    R1Ph   - a cube of R1 values

    R2Ph   - a cube of R2 values

    PDPh   - a cube of PD values

    dims   - array of three cube dimensions, m

    npts   - tuple of three cube dimensions, points

Translated from phantoms.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=phantoms.m

"""

from __future__ import annotations

import numpy as np
import scipy.io as sio

from spintropy.demodata import demodata_path


def phantoms(ph_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    """MRI phantom library."""

    # Check consistency
    _grumble(ph_name)

    # Get the path
    if ph_name == 'boob':
        # Load the breast phantom
        mat_data = sio.loadmat(demodata_path('phantoms', 'mri_lab_boob.mat'))
        boob = mat_data['boob']
        nvoxels = tuple(int(n) for n in np.asarray(mat_data['nvoxels']).ravel())

        # Preallocate arrays
        R1Ph = np.zeros(nvoxels)
        R2Ph = np.zeros(nvoxels)
        PDPh = np.zeros(nvoxels)

        # Set number of points
        npts = R1Ph.shape

        # Assume 1 mm resolution
        dims = np.array(npts) * np.array([1e-3, 1e-3, 1e-3])

        # Assign water proton density (1.0 for pure water) by tissue code: -1 air,
        # -2 skin, -4 muscle, +1.1/+1.2/+1.3 fibroconnective with high/medium/low water,
        # +2 transitional, +3.1/+3.2/+3.3 fatty with low/medium/high fat
        PDPh[boob == -1.0] = 0.00
        PDPh[boob == -2.0] = 0.40
        PDPh[boob == -4.0] = 0.50
        PDPh[boob == +1.1] = 0.75
        PDPh[boob == +1.2] = 0.70
        PDPh[boob == +1.3] = 0.65
        PDPh[boob == +2.0] = 0.60
        PDPh[boob == +3.1] = 0.55
        PDPh[boob == +3.2] = 0.50
        PDPh[boob == +3.3] = 0.45

        # Assign longitudinal water relaxation rate (3 Tesla)
        R1Ph[boob == -1.0] = 0.00
        R1Ph[boob == -2.0] = 0.82
        R1Ph[boob == -4.0] = 1.11
        R1Ph[boob == +1.1] = 0.69
        R1Ph[boob == +1.2] = 1.00
        R1Ph[boob == +1.3] = 1.50
        R1Ph[boob == +2.0] = 0.90
        R1Ph[boob == +3.1] = 2.73
        R1Ph[boob == +3.2] = 2.67
        R1Ph[boob == +3.3] = 2.61

        # Assign transverse water relaxation rate (3 Tesla)
        R2Ph[boob == -1.0] = 0.00
        R2Ph[boob == -2.0] = 6.49
        R2Ph[boob == -4.0] = 34.48
        R2Ph[boob == +1.1] = 18.39
        R2Ph[boob == +1.2] = 25.00
        R2Ph[boob == +1.3] = 35.00
        R2Ph[boob == +2.0] = 8.00
        R2Ph[boob == +3.1] = 14.70
        R2Ph[boob == +3.2] = 16.54
        R2Ph[boob == +3.3] = 18.39

    elif ph_name == 'brain-highres':
        # Load MRiLab phantom
        mat_data = sio.loadmat(demodata_path('phantoms', 'mri_lab_brain.mat'))
        VObj = mat_data['VObj'][0, 0]

        # Assign the variables
        R1Ph = 1.0 / VObj['T1']
        R2Ph = 1.0 / VObj['T2']
        PDPh = VObj['Rho']

        # Clean up infinities
        R1Ph[np.isinf(R1Ph)] = 0
        R2Ph[np.isinf(R2Ph)] = 0

        # Point counts
        npts = PDPh.shape

        # Physical dimensions
        dims = np.array(npts) * np.array([VObj['YDimRes'].item(), VObj['XDimRes'].item(), VObj['ZDimRes'].item()])

    elif ph_name == 'brain-medres':
        # Load MRiLab phantom
        mat_data = sio.loadmat(demodata_path('phantoms', 'mri_lab_brain.mat'))
        VObj = mat_data['VObj'][0, 0]

        # Assign the variables
        R1Ph = 1.0 / VObj['T1']
        R2Ph = 1.0 / VObj['T2']
        PDPh = VObj['Rho']

        # Clean up infinities
        R1Ph[np.isinf(R1Ph)] = 0
        R2Ph[np.isinf(R2Ph)] = 0

        # Downsample
        R1Ph = R1Ph[::2, ::2, ::2]
        R2Ph = R2Ph[::2, ::2, ::2]
        PDPh = PDPh[::2, ::2, ::2]

        # Point counts
        npts = PDPh.shape

        # Physical dimensions
        dims = 2 * np.array(npts) * np.array([VObj['YDimRes'].item(), VObj['XDimRes'].item(), VObj['ZDimRes'].item()])

    elif ph_name == 'brain-lowres':
        # Load MRiLab phantom
        mat_data = sio.loadmat(demodata_path('phantoms', 'mri_lab_brain.mat'))
        VObj = mat_data['VObj'][0, 0]

        # Assign the variables
        R1Ph = 1.0 / VObj['T1']
        R2Ph = 1.0 / VObj['T2']
        PDPh = VObj['Rho']

        # Clean up infinities
        R1Ph[np.isinf(R1Ph)] = 0
        R2Ph[np.isinf(R2Ph)] = 0

        # Downsample
        R1Ph = R1Ph[::4, ::4, ::4]
        R2Ph = R2Ph[::4, ::4, ::4]
        PDPh = PDPh[::4, ::4, ::4]

        # Point counts
        npts = PDPh.shape

        # Physical dimensions
        dims = 4 * np.array(npts) * np.array([VObj['YDimRes'].item(), VObj['XDimRes'].item(), VObj['ZDimRes'].item()])

    else:
        # Complain and bomb out
        raise ValueError('unrecognised phantom name.')

    return R1Ph, R2Ph, PDPh, dims, npts


def _grumble(ph_name: str) -> None:
    """Consistency enforcement."""
    if not isinstance(ph_name, str):
        raise ValueError('ph_name must be a character string.')


# Thank you for saving me from the Library. I can see
# a lot of girls without boyfriends there, and all they
# can do is study. It is a terrible fate. But I have
# you - the Library cannot have me now.
#
# One of IK's girlfriends
