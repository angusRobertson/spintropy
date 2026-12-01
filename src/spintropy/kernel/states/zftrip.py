"""
Projection of the zero-field triplet state with user-specified
populations of Cartesian ZFS eigenstates onto the higher-field
ZFS + Zeeman eigenstates. This is commonly seen in triplet DNP
with photo-generated two-electron triplets. Syntax:

    rho = zftrip(spin_system, ZFS, pops, Z, B, idx)

Parameters:

    ZFS      - 3x3 ZFS tensor (Hz) in the laboratory frame
               of reference; use zfs2mat() to get it from
               D, E, and molecular Euler angles

    pops     - a three-element vector with populations of
               X, Y, and Z eigenstates of the ZFS tensor
               at zero magnetic field, order: [pX, pY, pZ]

               X, Y, and Z are labelled using the organic
               triplet convention |Dzz|>|Dxx|>|Dyy|, under
               which D and E have opposite signs, -1/3<
               E/D<0 (C.P. Poole, H.A. Farach, W.K. Jack-
               son, J. Chem. Phys. 61, 2220 (1974), DOI:
               10.1063/1.1682294). Populations quoted in
               the transition metal convention |Dzz|>|Dyy|
               >|Dxx| with 0<E/D<1/3 must have their X
               and Y entries swapped before the call. At
               E=0 the X and Y states are degenerate (all
               three when D=0 as well) and the labelling
               within the degenerate set is undefined. At
               E/D=-1/3 the X and Z energies are opposite
               in sign, not degenerate, but equal in mag-
               nitude, so the sort by |energy| cannot tell
               X from Z. In both cases the affected popu-
               lations must be equal for the result to be
               meaningful.

    Z        - 3x3 Zeeman interaction tensor (Hz/Tesla) in
               the laboratory frame of reference; use func-
               tions like axrh2mat() to get it from eigen-
               values and molecular Euler angles

    B        - magnetic field directed along the Z axis of
               the laboratory frame of reference, Tesla

    idx      - index (0-based) of the electron triplet (use
               'E3') in the spin_system isotopes list

Outputs:

    rho      - spin density matrix (Hilbert space) or state
               vector (Liouville space)

Translated from zftrip.m

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=zftrip.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, pauli, irr_sph_ten, state, num2str


@add_citation('Poole1974', 'Zero-field splitting parameter convention')
def zftrip(
    spin_system: dict,
    ZFS: np.ndarray | list,
    pops: np.ndarray | list,
    Z: np.ndarray | list,
    B: int | float | np.integer | np.floating,
    idx: int,
) -> np.ndarray | sps.spmatrix:
    """
    Zero-field triplet state projection onto high-field eigenstates.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object.

    ZFS : numpy.ndarray
        3x3 real symmetric ZFS tensor in Hz, laboratory frame.

    pops : array_like
        Three-element vector [pX, pY, pZ] of ZFS eigenstate
        populations at zero field, summing to 1, labelled in
        the organic triplet convention |Dzz|>|Dxx|>|Dyy|.

    Z : numpy.ndarray
        3x3 real symmetric Zeeman interaction tensor in Hz/Tesla,
        laboratory frame.

    B : float
        Magnetic field along the laboratory Z axis, Tesla.

    idx : int
        0-based index of the electron triplet ('E3') in the
        spin system isotope list.

    Returns
    -------
    rho : numpy.ndarray or scipy.sparse matrix
        Spin density matrix (Hilbert space) or state vector
        (Liouville space).
    """

    # Check consistency
    _grumble(spin_system, ZFS, pops, Z, B, idx)

    # Read the tensors as arrays and the populations by linear index
    ZFS = np.asarray(ZFS)
    Z = np.asarray(Z)
    pops = np.asarray(pops, dtype=float).ravel(order='F')

    # Get electron spin-1 operators
    A = pauli(3)
    Ex = A['x'].toarray()
    Ey = A['y'].toarray()
    Ez = A['z'].toarray()

    # Build ZFS Hamiltonian in the laboratory frame
    H_ZFS = (
        2.0
        * np.pi
        * (
            ZFS[0, 0] * Ex @ Ex
            + ZFS[0, 1] * Ex @ Ey
            + ZFS[0, 2] * Ex @ Ez
            + ZFS[1, 0] * Ey @ Ex
            + ZFS[1, 1] * Ey @ Ey
            + ZFS[1, 2] * Ey @ Ez
            + ZFS[2, 0] * Ez @ Ex
            + ZFS[2, 1] * Ez @ Ey
            + ZFS[2, 2] * Ez @ Ez
        )
    )

    # Diagonalise ZFS Hamiltonian
    D_eig, V = np.linalg.eigh(H_ZFS)

    # Organic triplet convention (|zz|>|xx|>|yy|)
    ord_idx = np.argsort(np.abs(D_eig))
    V = V[:, ord_idx]
    Vz = V[:, 2]
    Vx = V[:, 1]
    Vy = V[:, 0]

    # Build zero field density matrix from populations
    DM = pops[0] * np.outer(Vx, Vx.conj()) + pops[1] * np.outer(Vy, Vy.conj()) + pops[2] * np.outer(Vz, Vz.conj())

    # Build Zeeman Hamiltonian in the laboratory frame
    Bx = 0.0
    By = 0.0
    Bz = B
    H_Z = (
        2.0
        * np.pi
        * (
            Z[0, 0] * Ex * Bx
            + Z[0, 1] * Ex * By
            + Z[0, 2] * Ex * Bz
            + Z[1, 0] * Ey * Bx
            + Z[1, 1] * Ey * By
            + Z[1, 2] * Ey * Bz
            + Z[2, 0] * Ez * Bx
            + Z[2, 1] * Ez * By
            + Z[2, 2] * Ez * Bz
        )
    )

    # Diagonalise high field Hamiltonian
    _, V = np.linalg.eigh(H_Z + H_ZFS)

    # Drop high-field coherences
    DM = V @ np.diag(np.diag(V.conj().T @ DM @ V)) @ V.conj().T

    # Construct a Spinach state
    T = irr_sph_ten(3)

    # Normalise IST basis operators
    for n in range(len(T)):
        T[n] = T[n].toarray() / np.linalg.norm(T[n].toarray(), 'fro') ** 2

    # Project into the Spinach basis
    rho = complex(0)
    rho = rho + np.trace(T[0].conj().T @ DM) * state(spin_system, 'T0,0', idx)
    rho = rho + np.trace(T[1].conj().T @ DM) * state(spin_system, 'T1,+1', idx)
    rho = rho + np.trace(T[2].conj().T @ DM) * state(spin_system, 'T1,0', idx)
    rho = rho + np.trace(T[3].conj().T @ DM) * state(spin_system, 'T1,-1', idx)
    rho = rho + np.trace(T[4].conj().T @ DM) * state(spin_system, 'T2,+2', idx)
    rho = rho + np.trace(T[5].conj().T @ DM) * state(spin_system, 'T2,+1', idx)
    rho = rho + np.trace(T[6].conj().T @ DM) * state(spin_system, 'T2,0', idx)
    rho = rho + np.trace(T[7].conj().T @ DM) * state(spin_system, 'T2,-1', idx)
    rho = rho + np.trace(T[8].conj().T @ DM) * state(spin_system, 'T2,-2', idx)

    return rho


def _grumble(
    spin_system: dict,
    ZFS: np.ndarray | list,
    pops: np.ndarray | list,
    Z: np.ndarray | list,
    B: int | float | np.integer | np.floating,
    idx: int,
) -> None:
    """Consistency enforcement for zftrip inputs."""
    ZFS = np.asarray(ZFS)
    Z = np.asarray(Z)
    pops = np.asarray(pops, dtype=float)

    if (
        not np.isrealobj(ZFS)
        or ZFS.shape != (3, 3)
        or np.linalg.norm(ZFS - ZFS.T, 'fro') > 1e-6 * np.linalg.norm(ZFS, 'fro')
    ):
        raise ValueError('ZFS must be a real symmetric 3x3 matrix.')

    if not np.isrealobj(Z) or Z.shape != (3, 3) or np.linalg.norm(Z - Z.T, 'fro') > 1e-6 * np.linalg.norm(Z, 'fro'):
        raise ValueError('Z must be a real symmetric 3x3 matrix.')

    if (
        not np.isrealobj(pops)
        or pops.size != 3
        or not np.all(np.isfinite(pops))
        or np.any(pops < 0)
        or abs(np.sum(pops) - 1) > 1e-10
    ):
        raise ValueError('pops must be a finite non-negative real three-element vector with a unit sum.')

    if not isinstance(B, (int, float, np.integer, np.floating)) or not np.isreal(B) or not np.isscalar(B):
        raise ValueError('B must be a real scalar.')

    if not isinstance(idx, (int, np.integer)) or idx < 0 or idx % 1 != 0:
        raise ValueError('idx must be a non-negative integer.')

    if idx >= len(spin_system['comp']['isotopes']):
        raise ValueError('idx exceeds the number of particles in the system.')

    if spin_system['comp']['isotopes'][idx] != 'E3':
        raise ValueError('spin ' + num2str(idx + 1) + ' is not a triplet electron.')
