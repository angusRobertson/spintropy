"""
Stitching function for bidirectionally propagated 3D NMR pulse
sequences. Propagate your initial condition forward to some mid-
point, propagate your detection state backward to the same mid-
point and use this function to obtain the 3D free induction de-
cay (http://dx.doi.org/10.1016/j.jmr.2014.04.002) at the price
of two 2D simulations. Syntax:

    fid = stitch(spin_system, L, rho_stack, coil_stack,
                 mec_oper, mec_time, t1, t2, t3, tdir='+-')

Parameters:

    L - spin system Liouvillian

    rho_stack - state vector stack from the forward part of
                the simulation

    coil_stack - coil vector stack from the backward part of
                 the simulation

    mec_oper - list of operators in the midpoint event chain,
               e.g. [Lx, L, Sy]

    mec_time - list of durations of each event at the
               midpoint of the t2 evolution period

    t1 : dict with 'nsteps' key - number of time steps in t1

    t2 : dict with 'nsteps' and 'timestep' keys

    t3 : dict with 'nsteps' key - number of time steps in t3

    tdir - time direction for state and coil propagation,
           default is '+-'

Outputs:

    fid - three-dimensional free induction decay

Translated from stitch.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=stitch.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, report, propagator, clean_up
from spintropy.kernel.backend import to_gpu, to_cpu, is_gpu


@add_citation('Edwards2014b', 'Protein-size spin system simulation algorithm')
def stitch(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho_stack: np.ndarray,
    coil_stack: np.ndarray,
    mec_oper: list,
    mec_time: list[float],
    t1: dict,
    t2: dict,
    t3: dict,
    tdir: str = '+-',
) -> np.ndarray:
    """Stitches forward and backward trajectories for 3D NMR.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    L : ndarray or sparse matrix
        Spin system Liouvillian.
    rho_stack : ndarray
        State vector stack, shape (dim, t1['nsteps']).
    coil_stack : ndarray
        Coil vector stack, shape (dim, t3['nsteps']).
    mec_oper : list
        List of operator matrices for midpoint event chain.
    mec_time : list
        List of durations (positive real scalars) for each event.
    t1 : dict
        Must contain 'nsteps' (positive integer).
    t2 : dict
        Must contain 'nsteps' and 'timestep'.
    t3 : dict
        Must contain 'nsteps' (positive integer).
    tdir : str, optional
        Time direction specification: '++', '+-', '-+', or '--'.
        Default is '+-'.

    Returns
    -------
    ndarray
        3D complex free induction decay, shape
        (t3['nsteps'], t2['nsteps'], t1['nsteps']).
    """

    # Check consistency
    _grumble(L, rho_stack, coil_stack, mec_oper, mec_time, t1, t2, t3)

    # Preallocate the fid
    fid = np.zeros((t3['nsteps'], t2['nsteps'], t1['nsteps']), dtype=complex)

    # Compute time step propagators
    P = propagator(spin_system, L, t2['timestep'] / 2)
    if sps.issparse(P):
        Pct = P.conj().T
    else:
        Pct = P.conj().T

    # Compute midpoint event propagator
    dim = L.shape[0]
    Pm = sps.eye(dim, format='csc') if sps.issparse(L) else np.eye(dim)
    for n in range(len(mec_oper)):
        Pm = propagator(spin_system, mec_oper[n], mec_time[n]) @ Pm
    Pm = clean_up(spin_system, Pm, spin_system['tols']['prop_chop'])

    # Decide the device and style
    if 'gpu' in spin_system['sys']['enable']:
        # Upload the problem to GPU
        P = to_gpu(P)
        Pm = to_gpu(Pm)
        Pct = to_gpu(Pct)
        rho_stack = to_gpu(rho_stack)
        coil_stack = to_gpu(coil_stack)

        # Inform the user
        report(spin_system, 'stitching will be done on GPU.')

    else:
        # Inform the user
        report(spin_system, 'stitching will be done on CPU.')

    # Stitch the trajectories
    for k in range(t2['nsteps']):
        # Inform the user
        report(spin_system, f'stitching forward and backward trajectories, step {k + 1}/{t2["nsteps"]}...')

        # Scalar product with the midpoint propagator
        fid[:, k, :] = to_cpu(coil_stack.conj().T @ (Pm @ rho_stack))

        # Time directions
        if tdir == '++':
            # Forward time evolution for rho
            rho_stack = P @ rho_stack

            # Forward time evolution for coil
            coil_stack = P @ coil_stack

        elif tdir == '+-':
            # Forward time evolution for rho
            rho_stack = P @ rho_stack

            # Backward time evolution for coil
            coil_stack = Pct @ coil_stack

        elif tdir == '-+':
            # Backward time evolution for rho
            rho_stack = Pct @ rho_stack

            # Forward time evolution for coil
            coil_stack = P @ coil_stack

        elif tdir == '--':
            # Backward time evolution for rho
            rho_stack = Pct @ rho_stack

            # Backward time evolution for coil
            coil_stack = Pct @ coil_stack

        else:
            # Complain and bomb out
            raise ValueError('invalid time direction specification in tdir')

    return fid


def _grumble(
    L: np.ndarray | sps.spmatrix,
    rho_stack: np.ndarray,
    coil_stack: np.ndarray,
    mec_oper: list,
    mec_time: list[float],
    t1: dict,
    t2: dict,
    t3: dict,
) -> None:
    """Input validation for stitch."""

    if sps.issparse(L):
        m, n = L.shape
    else:
        L = np.asarray(L)
        if L.ndim != 2:
            raise ValueError('L must be a square matrix.')
        m, n = L.shape
    if m != n:
        raise ValueError('L must be a square matrix.')

    if 'nsteps' not in t1 or not isinstance(t1['nsteps'], (int, np.integer)) or t1['nsteps'] < 1:
        raise ValueError('t1["nsteps"] must exist and must be a positive integer.')
    if 'nsteps' not in t2 or not isinstance(t2['nsteps'], (int, np.integer)) or t2['nsteps'] < 1:
        raise ValueError('t2["nsteps"] must exist and must be a positive integer.')
    if (
        'timestep' not in t2
        or not isinstance(t2['timestep'], (int, float, np.integer, np.floating))
        or not np.isreal(t2['timestep'])
        or not np.isfinite(t2['timestep'])
        or t2['timestep'] <= 0
    ):
        raise ValueError('t2["timestep"] must exist and must be a finite positive real scalar.')
    if 'nsteps' not in t3 or not isinstance(t3['nsteps'], (int, np.integer)) or t3['nsteps'] < 1:
        raise ValueError('t3["nsteps"] must exist and must be a positive integer.')

    if not is_gpu(rho_stack):
        rho_stack = np.asarray(rho_stack)
    if rho_stack.ndim != 2 or rho_stack.shape[0] != m or rho_stack.shape[1] != t1['nsteps']:
        raise ValueError('rho_stack must be a numerical array with dimensions size(L, 0) x t1["nsteps"]')

    if not is_gpu(coil_stack):
        coil_stack = np.asarray(coil_stack)
    if coil_stack.ndim != 2 or coil_stack.shape[0] != m or coil_stack.shape[1] != t3['nsteps']:
        raise ValueError('coil_stack must be a numerical array with dimensions size(L, 0) x t3["nsteps"]')

    if not isinstance(mec_oper, list):
        raise ValueError('mec_oper must be a list of matrices.')
    for n in range(len(mec_oper)):
        op = mec_oper[n]
        if sps.issparse(op):
            op_shape = op.shape
        else:
            op = np.asarray(op)
            if op.ndim != 2:
                raise ValueError('mec_oper must contain square matrices of same dimensions as L.')
            op_shape = op.shape
        if op_shape != (m, m):
            raise ValueError('mec_oper must contain square matrices of same dimensions as L.')

    if not isinstance(mec_time, list):
        raise ValueError('mec_time must be a list of scalars.')
    for n in range(len(mec_time)):
        t = mec_time[n]
        if not isinstance(t, (int, float, np.integer, np.floating)) or not np.isreal(t) or t <= 0:
            raise ValueError('elements of mec_time must be positive real scalars.')

    if len(mec_oper) != len(mec_time):
        raise ValueError('mec_oper and mec_time must have the same number of elements.')
