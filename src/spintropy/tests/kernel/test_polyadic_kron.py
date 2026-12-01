"""
Tests affixed polyadic tensor products and spin-space flow lifting. Syntax:

    test_polyadic_kron()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Complex rectangular controls cover both operand orders and multiple
affixes. Production v2fplanck calls compare scalar, voxel, and shear
velocities in sparse and polyadic representations.

Translated from test_polyadic_kron.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic, basis, create, hydrodynamics, v2fplanck
from spintropy.kernel.overloads.polyadic.full import full as poly_full
from spintropy.kernel.overloads.polyadic.kron import kron as poly_kron
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_polyadic_kron() -> None:
    """Kronecker products must preserve all prefixes and suffixes."""

    # State the target and preserve the caller's random stream
    # DIV: 5bf13dc931371d34199c33
    old_rng = np.random.get_state()
    try:
        np.random.seed(240924)

        # Build complex non-Hermitian sums with rectangular multiple affixes
        for trial in range(1, 4):
            a = np.random.randn(2, 2) + 1j * np.random.randn(2, 2)
            b = np.random.randn(3, 3) + 1j * np.random.randn(3, 3)
            c = np.random.randn(2, 2) + 1j * np.random.randn(2, 2)
            d = np.random.randn(3, 3) + 1j * np.random.randn(3, 3)
            ext = np.random.randn(2, 3) + 1j * np.random.randn(2, 3)
            left1 = sps.csc_matrix(np.random.randn(5, 6) + 1j * np.random.randn(5, 6))
            left2 = sps.csc_matrix(np.random.randn(7, 5) + 1j * np.random.randn(7, 5))
            right1 = sps.csc_matrix(np.random.randn(6, 4) + 1j * np.random.randn(6, 4))
            right2 = sps.csc_matrix(np.random.randn(4, 8) + 1j * np.random.randn(4, 8))
            P = Polyadic([[a, b], [c, d]])
            base = np.kron(a, b) + np.kron(c, d)
            objects = [
                P,
                left1 @ P,
                left2 @ (left1 @ P),
                P @ right1,
                P @ right1 @ right2,
                left2 @ (left1 @ P) @ right1 @ right2,
            ]
            refs = [
                base,
                left1 @ base,
                left2 @ left1 @ base,
                base @ right1,
                base @ right1 @ right2,
                left2 @ left1 @ base @ right1 @ right2,
            ]
            if not (len(objects[2].prefix) == 2 and len(objects[4].suffix) == 2):
                raise AssertionError('Assertion failed.')

            # Compare full expansion and complex two-column action in both orders
            for shape in range(1, len(objects) + 1):
                for order in range(1, 3):
                    if order == 1:
                        Q = poly_kron(objects[shape - 1], ext)
                        ref = np.kron(refs[shape - 1], ext)
                    else:
                        Q = poly_kron(ext, objects[shape - 1])
                        ref = np.kron(ext, refs[shape - 1])
                    rhs = np.random.randn(ref.shape[1], 2) + 1j * np.random.randn(ref.shape[1], 2)
                    label = f'trial {trial} shape {shape} order {order}'
                    test_close(
                        label + ' full',
                        _full(Q),
                        ref,
                        1e-12,
                        1e-12,
                        'Tensor extension must preserve every matrix factor.',
                    )
                    test_close(
                        label + ' action',
                        Q @ rhs,
                        ref @ rhs,
                        1e-12,
                        1e-12,
                        'Deferred action must agree with explicit expansion.',
                    )

        # Build a physical one-spin Liouville system with one process worker
        sys = {}
        sys['magnet'] = 14.1
        sys['isotopes'] = ['1H']
        sys['parallel'] = ['processes', 1]
        sys['enable'] = ['polyadic']
        sys['disable'] = ['hygiene']
        sys['output'] = 'hush'
        inter = {'zeeman': {'scalar': [0]}}
        spin_system = create(sys, inter)
        bas = {}
        bas['formalism'] = 'sphten-liouv'
        bas['approximation'] = 'none'
        spin_system = basis(spin_system, bas)
        # DIV: 7ef0a1071a04ca755f3af8
        dense_system = copy.deepcopy(spin_system)
        dense_system['sys']['enable'] = []

        # Compare scalar flow with identical voxel flow and divergence-free shear
        parameters: dict[str, Any] = {}
        parameters['npts'] = np.array([10, 10])
        parameters['dims'] = np.array([0.01, 0.01])
        parameters['deriv'] = ['period', 3]
        parameters['v'] = 0
        velocities = [1e-3, 1e-3 * np.ones((10, 10)), np.ones((10, 1)) @ np.arange(1, 11).reshape(1, 10) * 1e-3]
        for flow_case in range(1, len(velocities) + 1):
            parameters['u'] = velocities[flow_case - 1]
            ref = _full(v2fplanck(dense_system, parameters))
            Q = v2fplanck(spin_system, parameters)
            if flow_case == 1:
                uniform_ref = ref
            elif flow_case == 2:
                test_close(
                    'scalar versus voxel flow',
                    ref,
                    uniform_ref,
                    1e-12,
                    1e-12,
                    'Constant voxel velocities describe the same uniform flow.',
                )
            if np.size(parameters['u']) != 1:
                flow_x, _, _ = hydrodynamics(spin_system, parameters)
                test_close(
                    'flow divergence',
                    flow_x @ np.asarray(parameters['u']).reshape(-1, 1, order='F'),
                    np.zeros((100, 1)),
                    1e-12,
                    1e-12,
                    'The chosen transverse shear is divergence-free.',
                )
            rhs = np.random.randn(ref.shape[1], 2) + 1j * np.random.randn(ref.shape[1], 2)
            label = f'flow {flow_case}'
            test_close(
                label + ' dimensions',
                np.asarray(Q.shape, dtype=float),
                np.array([400.0, 400.0]),
                0,
                0,
                'Spatial flow must lift into the four-dimensional spin space.',
            )
            test_close(
                label + ' full',
                _full(Q),
                ref,
                1e-12,
                1e-12,
                'Polyadic and sparse production generators must agree.',
            )
            test_close(
                label + ' action',
                Q @ rhs,
                ref @ rhs,
                1e-12,
                1e-12,
                'Spin-space flow action must not depend on its representation.',
            )

    finally:
        # Restore the random number generator state the test found
        np.random.set_state(old_rng)


def _full(value: Polyadic | sps.spmatrix | np.ndarray) -> np.ndarray:
    """The dense matrix of a polyadic, a sparse matrix, or a dense matrix.

    Parameters
    ----------
    value : Polyadic, sparse matrix, or ndarray
        The object to expand.

    Returns
    -------
    ndarray
        The dense matrix the object represents.
    """

    # DIV: e49be4d3406d13c9f76040
    if isinstance(value, Polyadic):
        return poly_full(value)
    if sps.issparse(value):
        return value.toarray()
    return np.asarray(value)
