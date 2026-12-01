"""
Eigensystem of sparse Hamiltonians to user-specified order in
RSPT with careful handling of diagonal dominance and an opti-
on to do exact diagonalisation (expensive). The function also
returns eigenvalue derivatives and transition moments between
eigenvectors under a user-specified operator. Parametrisation
matches use cases in field-swept EPR spectroscopy. Syntax:

    E, V, dE, T, LP = rspt_eig(spin_system, parameters, Hz, Hc, Hmw, B)

Parameters:

    Hz   -  laboratory frame Hamiltonian, containing only
            Zeeman terms at 1 Tesla

    Hc   -  laboratory frame Hamiltonian, containing all
            spin-spin couplings, but no Zeeman terms

    Hmw  -  observable operator without the amplitude pre-
            factor (2-norm should be around 1)

    B    -  magnetic field, Tesla

    parameters['rspt_order'] - perturbation theory order to use
                               to account for the off-diagonal
                               part of the Hamiltonian, np.inf
                               for exact diagonalisation

    parameters['rho0'] - [optional] when a matrix, sets a user-
                         specified thermal equilibrium state;
                         when a callable f(B, alp, bet, gam),
                         sets the function to call to obtain
                         the thermal equilibrium at each orien-
                         tation and magnetic field; if not pro-
                         vided, the thermal equilibrium is com-
                         puted at the current temperature

Outputs:

    E    - a 1D array of energies (rad/s), in ascending
           order; when spin_system['bas'] carries 'sym_fact',
           they keep the eigensolver's order instead, so
           that symmetry blocks retain their positions

    V    - a matrix with eigenvectors in columns, sorted
           left to right in the same order as the energies

    dE   - a 1D array of dE/dB derivatives, sorted in
           the same order as the energies

    T    - a matrix of transition moments under Hmw

    LP   - a 1D array of energy level populations, sorted
           in the same order as the energies

Translated from rspt_eig.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rspt_eig.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import equilibrium, rspert


def rspt_eig(
    spin_system: dict,
    parameters: dict,
    Hz: np.ndarray | sps.spmatrix,
    Hc: np.ndarray | sps.spmatrix,
    Hmw: np.ndarray | sps.spmatrix,
    B: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Eigensystem of sparse Hamiltonians using RSPT or exact diagonalisation.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.
    parameters : dict
        Dictionary with key 'rspt_order' (int or np.inf), and
        optionally 'rho0' and 'orientation'.
    Hz : numpy.ndarray or scipy.sparse matrix
        Zeeman Hamiltonian at 1 Tesla.
    Hc : numpy.ndarray or scipy.sparse matrix
        Spin-spin coupling Hamiltonian.
    Hmw : numpy.ndarray or scipy.sparse matrix
        Observable/microwave operator.
    B : float
        Magnetic field in Tesla.

    Returns
    -------
    E : numpy.ndarray
        Eigenvalues (rad/s), ascending unless spin_system['bas'] carries
        'sym_fact', in which case they keep the eigensolver's order.
    V : numpy.ndarray
        Eigenvectors as columns, same order as E.
    dE : numpy.ndarray or None
        dE/dB derivatives (returned when requested).
    T : numpy.ndarray or None
        Transition moment matrix (returned when requested).
    LP : numpy.ndarray
        Energy level populations, always computed.
    """

    # Energies and eigenvectors, through the symmetry recursion
    E, V = _eigenpairs(spin_system, parameters, Hz, Hc, Hmw, B)

    # Hellmann-Feynman dE/dB
    Hz_dense = Hz.toarray() if sps.issparse(Hz) else np.asarray(Hz)
    dE = np.real(np.diag(V.conj().T @ Hz_dense @ V))

    # Transition moments
    Hmw_dense = Hmw.toarray() if sps.issparse(Hmw) else np.asarray(Hmw)
    T = np.abs(V.conj().T @ Hmw_dense @ V) ** 2

    # Energy level populations
    if 'rho0' in parameters:
        # User-specified equilibrium
        if callable(parameters['rho0']):
            # Orientation-dependent
            rho0 = parameters['rho0'](
                B, parameters['orientation'][0], parameters['orientation'][1], parameters['orientation'][2]
            )

        else:
            # Orientation-independent
            rho0 = parameters['rho0']

        # Level populations
        rho0_dense = rho0.toarray() if sps.issparse(rho0) else np.asarray(rho0)
        LP = np.real(np.diag(V.conj().T @ rho0_dense @ V))

    else:
        # Hamiltonian
        H = B * Hz + Hc
        H = (H + H.conj().T) / 2

        # Thermal equilibrium
        rho0 = equilibrium(spin_system, H)

        # Level populations
        rho0_dense = rho0.toarray() if sps.issparse(rho0) else np.asarray(rho0)
        LP = np.real(np.diag(V.conj().T @ rho0_dense @ V))

    return E, V, dE, T, LP


def _eigenpairs(
    spin_system: dict,
    parameters: dict,
    Hz: np.ndarray | sps.spmatrix,
    Hc: np.ndarray | sps.spmatrix,
    Hmw: np.ndarray | sps.spmatrix,
    B: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray]:
    """The two outputs the symmetry recursion asks for: energies and eigenvectors.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.
    parameters : dict
        Dictionary with key 'rspt_order' (int or np.inf).
    Hz : numpy.ndarray or scipy.sparse matrix
        Zeeman Hamiltonian at 1 Tesla.
    Hc : numpy.ndarray or scipy.sparse matrix
        Spin-spin coupling Hamiltonian.
    Hmw : numpy.ndarray or scipy.sparse matrix
        Observable/microwave operator.
    B : float
        Magnetic field in Tesla.

    Returns
    -------
    E : numpy.ndarray
        Eigenvalues (rad/s), ascending unless spin_system['bas'] carries
        'sym_fact', in which case they keep the eigensolver's order.
    V : numpy.ndarray
        Eigenvectors as columns, same order as E.
    """

    # Check consistency
    _grumble(parameters, Hz, Hc, Hmw, B)

    # Recursive call for symmetry
    if 'irrep' in spin_system.get('bas', {}):
        # Preallocate irrep output blocks
        n_irreps = len(spin_system['bas']['irrep'])
        E_blocks: list = [None] * n_irreps
        V_blocks: list = [None] * n_irreps

        # Loop over irreps
        for n in range(n_irreps):
            # Extract irrep projector
            P = spin_system['bas']['irrep'][n]['projector']

            # Project Hamiltonian components
            HzIrr = P.conj().T @ Hz @ P
            HzIrr = (HzIrr + HzIrr.conj().T) / 2
            HcIrr = P.conj().T @ Hc @ P
            HcIrr = (HcIrr + HcIrr.conj().T) / 2

            # Project microwave operator
            HmwIrr = P.conj().T @ Hmw @ P
            HmwIrr = (HmwIrr + HmwIrr.conj().T) / 2

            # Issue a recursive call
            spin_system_nosym = dict(spin_system)
            spin_system_nosym['bas'] = dict(spin_system['bas'])
            del spin_system_nosym['bas']['irrep']
            E_blocks[n], V_blocks[n] = _eigenpairs(spin_system_nosym, parameters, HzIrr, HcIrr, HmwIrr, B)

            # Project back
            V_blocks[n] = P @ V_blocks[n]

        # Concatenate irrep blocks
        E = np.concatenate(E_blocks)
        V = np.hstack(V_blocks)

    else:
        # Hamiltonian
        Hz_dense = Hz.toarray() if sps.issparse(Hz) else np.asarray(Hz)
        Hc_dense = Hc.toarray() if sps.issparse(Hc) else np.asarray(Hc)
        H = B * Hz_dense + Hc_dense
        H = (H + H.conj().T) / 2

        # Decide the method
        rspt_order = parameters['rspt_order']

        if rspt_order in (1, 2, 3, 4):
            # Diag and off-diag Hamiltonian
            H_diag = np.diag(H).real.copy()
            H_offd = H - np.diag(np.diag(H))

            # Call perturbation theory
            E, V = rspert(H_diag, H_offd, rspt_order)

        elif rspt_order == np.inf:
            # Full diagonalisation
            E, V = np.linalg.eigh(H)

        else:
            # Complain and bomb out
            raise ValueError('unsupported perturbation theory order.')

    # Sort within each symmetry block, preserving its position in the direct sum
    if 'sym_fact' not in spin_system.get('bas', {}):
        idx = np.argsort(E, kind='stable')
        E = E[idx]
        V = V[:, idx]

    return E, V


def _grumble(
    parameters: dict,
    Hz: np.ndarray | sps.spmatrix,
    Hc: np.ndarray | sps.spmatrix,
    Hmw: np.ndarray | sps.spmatrix,
    B: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for rspt_eig inputs."""

    if 'rspt_order' not in parameters:
        raise ValueError("parameters['rspt_order'] subfield must be present.")
    ro = parameters['rspt_order']
    if not isinstance(ro, (int, float, np.integer, np.floating)) or ro < 1:
        raise ValueError("parameters['rspt_order'] must be a positive integer or np.inf.")

    for name, mat in [('Hz', Hz), ('Hc', Hc), ('Hmw', Hmw)]:
        if sps.issparse(mat):
            if mat.shape[0] != mat.shape[1]:
                raise ValueError(f'{name} must be a square matrix.')
        elif isinstance(mat, np.ndarray):
            if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
                raise ValueError(f'{name} must be a square matrix.')
        else:
            raise ValueError(f'{name} must be a square matrix.')

    if not isinstance(B, (int, float, np.integer, np.floating)):
        raise ValueError('B must be a real scalar.')
    if not np.isreal(B):
        raise ValueError('B must be a real scalar.')
