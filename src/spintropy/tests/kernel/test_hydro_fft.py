"""
Tests implicit Fourier flow and diffusion operators. Syntax:

    test_hydro_fft()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks spatial actions, adjoints, and diffusion.

Translated from test_hydro_fft.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic, hydrodynamics, num2str, v2fplanck
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose as poly_ctranspose
from spintropy.kernel.overloads.polyadic.inflate import inflate
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_hydro_fft() -> None:
    """Implicit spatial derivatives must preserve flow and diffusion actions."""

    # Set the spin-space lift and numerical cleanup tolerance
    spin_system: dict[str, Any] = {'bas': {}, 'tols': {}, 'sys': {}}
    spin_system['bas']['basis'] = sps.eye(2, format='csc')
    spin_system['tols']['liouv_zero'] = 1e-14
    spin_system['tols']['dense_matrix'] = 0.5
    spin_system['tols']['small_matrix'] = 200
    spin_system['sys']['disable'] = []

    # Exercise tensor ordering and odd/even grids in one to three dimensions
    for npts in [11, [10, 11], [10, 11, 12]]:
        parameters: dict[str, Any] = {}
        parameters['npts'] = npts
        parameters['dims'] = np.arange(1, np.size(parameters['npts']) + 1)
        parameters['deriv'] = ['fourier']
        nvoxels = int(np.prod(parameters['npts']))
        rhs = np.reshape(
            np.sin(np.arange(1, 2 * nvoxels + 1)) + 1j * np.cos(np.arange(1, 2 * nvoxels + 1)),
            (nvoxels, 2),
            order='F',
        )
        spin_system['sys']['enable'] = []
        ref_x, ref_y, ref_z = hydrodynamics(spin_system, parameters)
        spin_system['sys']['enable'] = ['polyadic']
        obs_x, obs_y, obs_z = hydrodynamics(spin_system, parameters)
        refs = [ref_x, ref_y, ref_z]
        observed = [obs_x, obs_y, obs_z]
        for axis in range(1, np.size(parameters['npts']) + 1):
            label = num2str(np.size(parameters['npts'])) + '/' + num2str(axis)
            test_close(
                'action ' + label,
                observed[axis - 1] @ rhs,
                refs[axis - 1] @ rhs,
                1e-10,
                1e-11,
                'the implicit axis action preserves tensor ordering',
            )
            # DIV: 2366e83894d982c40d3580
            test_close(
                'adjoint ' + label,
                local_ctranspose(observed[axis - 1]) @ rhs,
                local_ctranspose(refs[axis - 1]) @ rhs,
                1e-10,
                1e-11,
                'the Hermitian momentum generator retains its adjoint',
            )
            test_close(
                'constant ' + label,
                observed[axis - 1] @ np.ones((nvoxels, 1)),
                np.zeros((nvoxels, 1)),
                1e-10,
                1e-11,
                'a periodic constant has zero derivative',
            )
        # DIV: a4e426ea21cc2a09c74583
        test_true(
            'absent axes',
            all(value is None for value in observed[np.size(parameters['npts']) :]),
            'absent spatial dimensions keep empty outputs',
        )

        # Compare composed variable-coefficient flow and anisotropic diffusion
        grid_shape = parameters['npts']
        if np.isscalar(grid_shape):
            grid_shape = [grid_shape, 1]
        parameters['u'] = np.reshape(0.02 + 0.01 * np.sin(np.arange(1, nvoxels + 1)), grid_shape, order='F')
        parameters['diff'] = 0.1 * np.eye(np.size(parameters['npts'])) + 0.01 * np.ones(
            (np.size(parameters['npts']), np.size(parameters['npts']))
        )
        spin_system['sys']['enable'] = []
        reference = v2fplanck(spin_system, parameters)
        spin_system['sys']['enable'] = ['polyadic']
        implicit = v2fplanck(spin_system, parameters)
        states = np.vstack([rhs, rhs])
        test_close(
            'flow/diffusion action',
            implicit @ states,
            reference @ states,
            1e-9,
            1e-10,
            'variable coefficients and first-derivative products are preserved',
        )
        test_close(
            'flow/diffusion adjoint',
            local_ctranspose(implicit) @ states,
            local_ctranspose(reference) @ states,
            1e-9,
            1e-10,
            'composed spatial dynamics retain their adjoint',
        )

        # Exercise nonuniform diffusion independently of the uniform tensor
        del parameters['diff']
        parameters['dxx'] = np.reshape(0.01 + 0.001 * np.cos(np.arange(1, nvoxels + 1)), grid_shape, order='F')
        if np.size(parameters['npts']) > 1:
            parameters['dxy'] = np.zeros(grid_shape)
            parameters['dyx'] = parameters['dxy']
            parameters['dyy'] = parameters['dxx']
        if np.size(parameters['npts']) > 2:
            parameters['dxz'] = np.zeros(grid_shape)
            parameters['dyz'] = parameters['dxz']
            parameters['dzx'] = parameters['dxz']
            parameters['dzy'] = parameters['dxz']
            parameters['dzz'] = parameters['dxx']
        spin_system['sys']['enable'] = []
        reference = v2fplanck(spin_system, parameters)
        spin_system['sys']['enable'] = ['polyadic']
        implicit = v2fplanck(spin_system, parameters)
        test_close(
            'nonuniform diffusion',
            implicit @ states,
            reference @ states,
            1e-9,
            1e-10,
            'derivative-coefficient-derivative products retain their action',
        )

    # Confirm that finite-difference representations are unchanged
    parameters = {'npts': 10, 'dims': 1, 'deriv': ['period', 5]}
    spin_system['sys']['enable'] = []
    reference, _, _ = hydrodynamics(spin_system, parameters)
    spin_system['sys']['enable'] = ['polyadic']
    implicit, _, _ = hydrodynamics(spin_system, parameters)
    test_close(
        'finite difference unchanged',
        inflate(implicit),
        reference,
        0,
        0,
        'periodic finite differences still have numeric polyadic cores',
    )


# MATLAB's ' of a polyadic or of a matrix
def local_ctranspose(value: Any) -> Any:
    """The conjugate transpose of a polyadic or a matrix, as MATLAB's ' dispatches on class."""

    # A polyadic answers through its own method, a matrix through numpy's
    if isinstance(value, Polyadic):
        return poly_ctranspose(value)
    return value.conj().T
