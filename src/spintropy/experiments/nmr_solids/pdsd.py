"""
A simplified model of the PDSD experiment using NOESY type
quadrature detection and phase cycle. To be called from the
singlerot context. Syntax:

    fid = pdsd(spin_system, parameters, H, R, K)

Parameters:

    spin_system            - Spinach spin system object

    parameters['sweep']    - sweep width in Hz

    parameters['npoints']  - two-element list giving the number
                             of complex points in the indirect
                             and direct dimensions

    parameters['tmix']     - mixing time in seconds

    parameters['rate']     - MAS rate in Hz, used to set
                             proton irradiation power

    parameters['spc_dim']  - spatial dimension of the MAS
                             problem, received from the
                             context function

    H, R, K                - Hamiltonian, relaxation, and
                             kinetics superoperators, received
                             from the context function

Outputs:

    fid['cos'], fid['sin'] - States quadrature components
                             of the 2D PDSD spectrum

Translated from pdsd.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pdsd.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import operator, state, step, evolution, decouple


def pdsd(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> dict:
    """PDSD experiment with NOESY-type phase cycle.

    Returns a dict with 'cos' and 'sin' keys for States quadrature.
    """

    # Check consistency
    _grumble(parameters, H, R, K)

    # Compose the Liouvillian and its decoupled version
    L = H + 1j * R + 1j * K
    LD = decouple(spin_system, L, None, ['1H'])[0]

    # Get evolution timesteps
    timestep = 1.0 / parameters['sweep']

    # Get pulse operators
    Cx = operator(spin_system, 'Lx', '13C')
    Cy = operator(spin_system, 'Ly', '13C')
    Cx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Cx)
    Cy = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Cy)
    Hx = operator(spin_system, 'Lx', '1H')
    Hx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Hx)

    # Quadrature detection state
    coil = state(spin_system, 'L+', '13C', 'cheap')
    coil = sps.kron(np.ones((parameters['spc_dim'], 1)), coil)
    coil = coil / parameters['spc_dim']

    # Skip CP and start with Ly on carbons
    rho = state(spin_system, 'Ly', '13C', 'cheap')
    rho = sps.kron(np.ones((parameters['spc_dim'], 1)), rho)

    # Phase cycle specification
    Op2 = [Cx, Cy, Cx, Cy]
    An2 = [+np.pi / 2, +np.pi / 2, -np.pi / 2, -np.pi / 2]
    Op3 = [Cx, Cx, Cx, Cx]
    An3 = [+np.pi / 2, +np.pi / 2, +np.pi / 2, +np.pi / 2]

    # FID phase cycle
    fids = [None] * 4

    # Phase cycle loop
    for n in range(4):
        # F1 evolution under proton decoupling
        rho_stack = evolution(spin_system, LD, None, rho, timestep, parameters['npoints'][0] - 1, 'trajectory')

        # Second pulse
        rho_stack = step(spin_system, Op2[n], rho_stack, An2[n])

        # Mixing time evolution with proton irradiation
        rho_stack = evolution(
            spin_system, L + 2 * np.pi * parameters['rate'] * Hx, None, rho_stack, parameters['tmix'], 1, 'final'
        )

        # Third pulse
        rho_stack = step(spin_system, Op3[n], rho_stack, An3[n])

        # Wipe the proton subspace (decoupling)
        _, rho_stack = decouple(spin_system, None, rho_stack, ['1H'])

        # F2 evolution and detection under proton decoupling
        fids[n] = evolution(
            spin_system,
            LD,
            coil,
            rho_stack,
            timestep,
            parameters['npoints'][1] - 1,
            'observable',
        )

    # Axial peak elimination
    fid = {}
    fid['cos'] = fids[0] - fids[2]
    fid['sin'] = fids[1] - fids[3]

    return fid


def _grumble(
    parameters: dict, H: sps.spmatrix | np.ndarray, R: sps.spmatrix | np.ndarray, K: sps.spmatrix | np.ndarray
) -> None:
    """Input validation for pdsd."""

    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not (isinstance(mat, np.ndarray) or sps.issparse(mat)):
            raise ValueError('H, R, K must be square matrices of equal size.')

    if H.shape != R.shape or R.shape != K.shape or H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError('H, R, K must be square matrices of equal size.')

    required = ['sweep', 'npoints', 'tmix', 'rate', 'spc_dim']
    for name in required:
        if name not in parameters:
            raise ValueError(f"parameters['{name}'] is missing.")

    sweep = parameters['sweep']
    if not np.isscalar(sweep) or not np.isreal(sweep) or sweep <= 0:
        raise ValueError("parameters['sweep'] must be a positive real scalar.")

    npoints = parameters['npoints']
    if (
        not hasattr(npoints, '__len__')
        or len(npoints) != 2
        or not all(isinstance(n, (int, np.integer)) for n in npoints)
        or any(n < 1 for n in npoints)
    ):
        raise ValueError("parameters['npoints'] must be a two-element vector of positive integers.")

    tmix = parameters['tmix']
    if not np.isscalar(tmix) or not np.isreal(tmix) or tmix < 0:
        raise ValueError("parameters['tmix'] must be a non-negative real scalar.")

    rate = parameters['rate']
    if not np.isscalar(rate) or not np.isreal(rate):
        raise ValueError("parameters['rate'] must be a real scalar.")

    spc_dim = parameters['spc_dim']
    if not isinstance(spc_dim, (int, np.integer)) or spc_dim < 1:
        raise ValueError("parameters['spc_dim'] must be a positive integer.")


# A language is a dialect with an army and a navy.
#
# Max Weinreich
