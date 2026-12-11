"""
Computes resonance fields. For a Hamiltonian Hc+B*Hz, returns all
magnetic fields B for which the difference between two eigenvalues
of Hc+B*Hz is equal to the frequency provided, and the transition
moment across the specified operator Hmw is significant. Syntax:

    tran = eigenfields(spin_system, parameters, Hz, Hc, Hmw)

Parameters:

    Hz  -  field-dependent part of the laboratory frame Hamil-
           tonian operator (Hilbert space) or commutation supe-
           roperator (Liouville space), normalised to 1 Tesla

    Hc  -  field-independent part of the laboratory frame Hamil-
           tonian operator (Hilbert space) or commutation supe-
           roperator (Liouville space), containing couplings and
           offsets

    Hmw -  observable operator (Hilbert space) or observable
           vector (Liouville space), without the amplitude
           prefactor

    parameters['window']      -  magnet field window, Tesla

    parameters['mw_freq']     -  microwave frequency, Hz

    parameters['orientation'] -  three Euler angles in radians
                                 specifying the system orientation

    parameters['tm_tol']      -  relative transition moment
                                 tolerance

    parameters['pp_tol']      -  peak position tolerance in Tesla,
                                 this should be much smaller than
                                 the typical line width

    parameters['fwhm']        -  transition full width at half
                                 maximum, Tesla

    parameters['rspt_order']  -  perturbation theory order to use
                                 to account for the off-diagonal
                                 part of the Hamiltonian, np.inf
                                 for exact diagonalisation

Outputs:

    tran['tf']  -  array of transition fields in Tesla

    tran['tm']  -  array of transition moments

    tran['tw']  -  array of transition FWHMs in Tesla

    tran['pd']  -  array of energy level population differences

    tran['ti']  -  transition identity array, one row per transition

    tran['tj']  -  array of scaled field-sweep Jacobians

    tran['xyz'] -  blank coordinates for later, three NaNs

Translated from eigenfields.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=eigenfields.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import spin, rspt_eig, herm_spline, cubic_roots

# Cubic Hermite basis, [tangent, value, tangent, value] -> (x^3 -> x^0)
# fmt: off
_HERMITE_BASIS = np.array([[ 1, -2,  1,  0],
                           [ 2, -3,  0,  1],
                           [ 1, -1,  0,  0],
                           [-2,  3,  0,  0]], dtype=float)
# fmt: on


def eigenfields(
    spin_system: dict,
    parameters: dict,
    Hz: np.ndarray | sps.spmatrix,
    Hc: np.ndarray | sps.spmatrix,
    Hmw: np.ndarray | sps.spmatrix,
) -> dict:
    """Computes field-swept EPR resonance fields and transition properties.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.
    parameters : dict
        Experiment parameters (see module docstring).
    Hz : ndarray or sparse matrix
        Field-dependent part of the laboratory frame Hamiltonian,
        normalised to 1 Tesla.
    Hc : ndarray or sparse matrix
        Field-independent part of the laboratory frame Hamiltonian.
    Hmw : ndarray or sparse matrix
        Microwave observable operator (Hilbert space) or observable
        vector (Liouville space).

    Returns
    -------
    dict
        Seven keys. 'tf', 'tm', 'tw', 'pd' and 'tj' are 1D float arrays
        of the same length, sorted ascending by 'tf'; 'ti' is an integer
        array with one row per transition, aligned with them; 'xyz' is a
        three-element NaN array that the caller fills in.
    """

    # Check consistency
    _grumble(spin_system, parameters, Hz, Hc)

    # Take the scalar parameters as floats, since a size-one array would broadcast to a 2D mask
    # DIV: 4b5f39dd1c0e2a7c840f16
    pp_tol = float(np.asarray(parameters['pp_tol']).ravel()[0])
    tm_tol = float(np.asarray(parameters['tm_tol']).ravel()[0])
    mw_freq = float(np.asarray(parameters['mw_freq']).ravel()[0])
    fwhm = float(np.asarray(parameters['fwhm']).ravel()[0])
    window = np.asarray(parameters['window'], dtype=float).ravel()

    # Get frequency gap tolerance in rad/s
    _, gamma_e, _ = spin('E')
    frq_gap_tol = abs(gamma_e * pp_tol)

    # Cubic spline root tolerance
    root_tol = np.sqrt(np.finfo(float).eps)

    # Get MW frequency in rad/s
    omega = 2.0 * np.pi * mw_freq

    # Pathway selection
    formalism = spin_system['bas']['formalism']

    # Hilbert space
    if formalism == 'zeeman-hilb':
        # Initial field grid: trisect the window
        # DIV: cb66599bfdc1e0e1401fcd
        left_edge = np.nanmin(window)
        right_edge = np.nanmax(window)
        grid = [
            left_edge + 0 * (right_edge - left_edge) / 3,
            left_edge + 1 * (right_edge - left_edge) / 3,
            left_edge + 2 * (right_edge - left_edge) / 3,
            left_edge + 3 * (right_edge - left_edge) / 3,
        ]

        # Set up field grid data structures: level energies E, level populations LP,
        # dE/dB derivatives dE, level eigenvectors V and transition moments T
        dim = Hz.shape[0]
        E = np.zeros((dim, len(grid)))
        LP = np.zeros((dim, len(grid)))
        dE = np.zeros((dim, len(grid)))
        V: list = [None] * len(grid)
        T: list = [None] * len(grid)

        # Populate field grid
        for n in range(len(grid)):
            # Sorted (ascending) energies, dE/dB derivatives, transition moments, level pops
            E[:, n], V[n], dE[:, n], T[n], LP[:, n] = rspt_eig(spin_system, parameters, Hz, Hc, Hmw, grid[n])

        # Paint all intervals dirty
        converged = [False] * (len(grid) - 1)

        # Iterative trisection
        while not all(converged):
            # Start at the leftmost point of the field grid
            new_grid = [grid[0]]
            new_E = [E[:, 0]]
            new_dE = [dE[:, 0]]
            new_T = [T[0]]
            new_V = [V[0]]
            new_LP = [LP[:, 0]]
            new_conv: list[bool] = []

            # Inspect old intervals
            for n in range(1, len(grid)):
                # Check for prior convergence
                if converged[n - 1]:
                    # Inherit the flag
                    new_conv.append(True)

                else:
                    # Field grid interval
                    dx = grid[n] - grid[n - 1]

                    # Predict midpoint energies in the eigensolver ordering
                    EmP1 = herm_spline(E[:, n - 1], dE[:, n - 1] * dx, E[:, n], dE[:, n] * dx, (1 / 3) * np.ones(dim))
                    EmP2 = herm_spline(E[:, n - 1], dE[:, n - 1] * dx, E[:, n], dE[:, n] * dx, (2 / 3) * np.ones(dim))
                    if 'sym_fact' not in spin_system['bas']:
                        EmP1 = np.sort(EmP1)
                        EmP2 = np.sort(EmP2)

                    # Get eigensystem information for the grid midpoints
                    midp1 = grid[n - 1] + (1 / 3) * dx
                    midp2 = grid[n - 1] + (2 / 3) * dx
                    Em1, Vm1, dEm1, Tm1, LPm1 = rspt_eig(spin_system, parameters, Hz, Hc, Hmw, midp1)
                    Em2, Vm2, dEm2, Tm2, LPm2 = rspt_eig(spin_system, parameters, Hz, Hc, Hmw, midp2)

                    # Append midpoints to the new field grid
                    new_grid.extend([midp1, midp2])
                    new_dE.extend([dEm1, dEm2])
                    new_LP.extend([LPm1, LPm2])
                    new_E.extend([Em1, Em2])
                    new_T.extend([Tm1, Tm2])
                    new_V.extend([Vm1, Vm2])

                    # Check prediction accuracy
                    if (np.linalg.norm(EmP1 - Em1, 1) < frq_gap_tol) and (np.linalg.norm(EmP2 - Em2, 1) < frq_gap_tol):
                        # Paint new intervals clean
                        new_conv.extend([True, True, True])

                    else:
                        # Paint new intervals dirty
                        new_conv.extend([False, False, False])

                # Inherit right point from old grid
                new_grid.append(grid[n])
                new_dE.append(dE[:, n])
                new_E.append(E[:, n])
                new_T.append(T[n])
                new_V.append(V[n])
                new_LP.append(LP[:, n])

            # New field grid becomes old
            E = np.column_stack(new_E)
            dE = np.column_stack(new_dE)
            grid = new_grid
            T = new_T
            V = new_V
            LP = np.column_stack(new_LP)
            converged = new_conv

            # Complain and bomb out if the field grid becomes too large
            if len(grid) > 1e3:
                raise ValueError('field grid construction failed')

        # Reorder eigenstates by maximum overlap between field knots
        for n in range(1, len(grid)):
            # Build a one-to-one state assignment
            perm = _track_states(np.abs(V[n - 1].conj().T @ V[n]))

            # Reorder right-knot quantities into left-knot labelling
            E[:, n] = E[perm, n]
            dE[:, n] = dE[perm, n]
            LP[:, n] = LP[perm, n]
            V[n] = V[n][:, perm]
            T[n] = T[n][np.ix_(perm, perm)]

        # Mark active level pairs
        pair_active = np.zeros((dim, dim), dtype=bool)
        for n in range(len(T)):
            pair_active = pair_active | (T[n] > tm_tol)

        # Compile the active level pair list
        source, destin = _find_colmajor(pair_active)

        # Get the outputs started
        tf_list: list[float] = []
        tm_list: list[float] = []
        tw_list: list[float] = []
        pd_list: list[float] = []
        tj_list: list[float] = []
        ti_list: list[list[int]] = []

        # Initialise branch counters
        pair_branch = np.zeros((dim, dim), dtype=int)

        # Loop over grid intervals
        for n in range(1, len(grid)):
            # Grid interval
            dx = grid[n] - grid[n - 1]

            # State overlap between field knots
            if source.size == 0:
                continue
            state_ovlp = np.abs(V[n - 1].conj().T @ V[n]) ** 2

            # Loop over source-destination pairs
            for k in range(source.size):
                # Get spline coefficients (x^3 -> x^0) for energies in this interval
                source_spline = (
                    np.array(
                        [
                            dE[source[k], n - 1] * dx,
                            E[source[k], n - 1],
                            dE[source[k], n] * dx,
                            E[source[k], n],
                        ]
                    )
                    @ _HERMITE_BASIS
                )
                destin_spline = (
                    np.array(
                        [
                            dE[destin[k], n - 1] * dx,
                            E[destin[k], n - 1],
                            dE[destin[k], n] * dx,
                            E[destin[k], n],
                        ]
                    )
                    @ _HERMITE_BASIS
                )

                # Energies must be omega apart
                destin_spline[3] = destin_spline[3] - omega

                # Get the cubic equation coefficients
                gap_spline = destin_spline - source_spline

                # Find all real roots inside the field interval
                root_list = cubic_roots(gap_spline, root_tol)

                # Add tangent roots at spline extrema
                turn_list = cubic_roots(np.array([0.0, 3 * gap_spline[0], 2 * gap_spline[1], gap_spline[2]]), root_tol)
                turn_gap = (
                    gap_spline[0] * turn_list**3
                    + gap_spline[1] * turn_list**2
                    + gap_spline[2] * turn_list
                    + gap_spline[3]
                )
                turn_list = turn_list[np.abs(turn_gap) < frq_gap_tol]
                root_list = np.sort(np.concatenate((root_list.ravel(), turn_list.ravel())))
                if root_list.size == 0:
                    continue
                root_list = root_list[np.concatenate(([True], np.abs(np.diff(root_list)) > root_tol))]

                # Check state labelling stability
                stable_states = (state_ovlp[source[k], source[k]] > 0.5) and (state_ovlp[destin[k], destin[k]] > 0.5)

                # Loop over all roots in this field interval
                for q in range(root_list.size):
                    # Get the root coordinate
                    alpha = root_list[q]
                    if (alpha <= root_tol) and (n > 1):
                        continue

                    # Interval edge transition moments
                    tm_left = T[n - 1][source[k], destin[k]]
                    tm_right = T[n][source[k], destin[k]]

                    # Interval edge population differences
                    pd_left = LP[source[k], n - 1] - LP[destin[k], n - 1]
                    pd_right = LP[source[k], n] - LP[destin[k], n]

                    # Interpolate transition properties
                    tm_base = (1 - alpha) * tm_left + alpha * tm_right
                    pd_base = (1 - alpha) * pd_left + alpha * pd_right

                    # Get the transition frequency slope
                    jac_slope = (3 * gap_spline[0] * alpha**2 + 2 * gap_spline[1] * alpha + gap_spline[2]) / dx

                    # Rediagonalise at unstable roots
                    if not stable_states:
                        reson_field = grid[n - 1] + alpha * dx
                        _, V_root, dE_root, T_root, LP_root = rspt_eig(
                            spin_system, parameters, Hz, Hc, Hmw, reson_field
                        )

                        # Match root eigenvectors to the left knot
                        perm = _track_states(np.abs(V[n - 1].conj().T @ V_root))

                        # Reorder root quantities into left-knot labelling
                        dE_root = dE_root[perm]
                        T_root = T_root[np.ix_(perm, perm)]
                        LP_root = LP_root[perm]
                        tm_base = T_root[source[k], destin[k]]
                        pd_base = LP_root[source[k]] - LP_root[destin[k]]
                        jac_slope = dE_root[destin[k]] - dE_root[source[k]]

                    # Scale the field-sweep Jacobian to electron EPR order
                    if jac_slope == 0:
                        tj_base = np.inf
                    else:
                        tj_base = abs(gamma_e) / abs(jac_slope)

                    # Update the branch count for this level pair
                    pair_branch[source[k], destin[k]] = pair_branch[source[k], destin[k]] + 1

                    # Store interpolated transition moment
                    tm_list.append(tm_base)

                    # Store population difference
                    pd_list.append(pd_base)

                    # Store scaled field-sweep Jacobian
                    tj_list.append(tj_base)

                    # Store the transition field
                    tf_list.append(grid[n - 1] + alpha * dx)

                    # Get transition width (much to do here)
                    tw_list.append(fwhm)

                    # Store transition identity
                    # DIV: f69c91f1d12454e7b1ee0e
                    ti_list.append([int(source[k]), int(destin[k]), int(pair_branch[source[k], destin[k]])])

        # Collect the interval-by-interval accumulation
        tf = np.asarray(tf_list, dtype=float)
        tm = np.asarray(tm_list, dtype=float)
        tw = np.asarray(tw_list, dtype=float)
        pd = np.asarray(pd_list, dtype=float)
        tj = np.asarray(tj_list, dtype=float)
        ti = np.asarray(ti_list, dtype=int).reshape(-1, 3)

    # Liouville space formalism
    elif formalism in ('zeeman-liouv', 'sphten-liouv'):
        # Set up the generalised eigenfield pencil
        Hc_dense = Hc.toarray() if sps.issparse(Hc) else np.asarray(Hc)
        Hz_dense = Hz.toarray() if sps.issparse(Hz) else np.asarray(Hz)
        left_mat = omega * np.eye(Hc_dense.shape[0]) - Hc_dense
        right_mat = Hz_dense

        # Get all transitions
        # DIV: 1fa17326bd6726916e7238
        tf, uv = sla.eig(left_mat, right_mat)
        tf = tf.ravel()

        # The prunes below read the scale of each column
        # DIV: 4a4e9b2316a01f838ee5c6
        uv = _matlab_eig_scale(uv, left_mat, right_mat)

        # Prune out unphysical results
        # DIV: 579598659fb885b852e640
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            uv_norm = np.sqrt(np.sum(np.abs(uv) ** 2, axis=0))
            resid = np.linalg.norm(left_mat @ uv - right_mat @ (uv * tf), axis=0)
            resid_scale = np.linalg.norm(left_mat, 2) + np.linalg.norm(right_mat, 2) * np.maximum(1, np.abs(tf))
            complex_tf = np.abs(np.imag(tf)) > 1e-8 * np.maximum(1, np.abs(np.real(tf)))
            hit_list = (
                (~np.isfinite(np.real(tf)))
                | (~np.isfinite(np.imag(tf)))
                | complex_tf
                | (~np.isfinite(uv_norm))
                | (uv_norm < np.sqrt(np.finfo(float).eps))
                | (resid > 1e-8 * resid_scale)
            )
        tf = tf[~hit_list]
        uv = uv[:, ~hit_list]
        tf = np.real(tf)

        # Prune out-of-window transitions
        # DIV: cb66599bfdc1e0e1401fcd
        hit_list = (tf < np.nanmin(window)) | (tf > np.nanmax(window))
        uv = uv[:, ~hit_list]
        tf = tf[~hit_list]

        # Normalise dyadics
        uv_norm = np.sqrt(np.sum(np.abs(uv) ** 2, axis=0))
        uv = uv / uv_norm

        # Compute transition moments
        Hmw_dense = Hmw.toarray() if sps.issparse(Hmw) else np.asarray(Hmw)
        tm = (np.abs(Hmw_dense.conj().T @ uv) ** 2).ravel()

        # Compute scaled field-sweep Jacobians
        jac_slope = np.real(np.sum(np.conj(uv) * (right_mat @ uv), axis=0))
        # DIV: 579598659fb885b852e640
        with np.errstate(divide='ignore'):
            tj = abs(gamma_e) / np.abs(jac_slope)

        # Unit pop diffs for now
        pd = np.ones_like(tm)

        # Get transition widths (much to do here)
        tw = np.ones_like(tm) * fwhm

        # Use the generalised eigenvector ordinal as transition identity
        # DIV: c18d2fbd9e0569058ea1b2
        ti = np.arange(tf.size, dtype=int).reshape(-1, 1)

    else:
        # Complain and bomb out
        raise ValueError('unexpected formalism specification')

    # Prune insignificant transition moments
    hit_list = tm < tm_tol
    tf = tf[~hit_list]
    tm = tm[~hit_list]
    tw = tw[~hit_list]
    pd = pd[~hit_list]
    tj = tj[~hit_list]
    ti = ti[~hit_list, :]

    # Reshape into columns and sort
    idx = np.argsort(tf, kind='stable')
    tf = tf[idx]
    tm = tm[idx]
    tw = tw[idx]
    pd = pd[idx]
    tj = tj[idx]
    ti = ti[idx, :]

    # Blank coordinates for later
    xyz = np.full(3, np.nan)

    return {'tf': tf, 'tm': tm, 'tw': tw, 'pd': pd, 'tj': tj, 'ti': ti, 'xyz': xyz}


def _matlab_eig_scale(uv: np.ndarray, left_mat: np.ndarray, right_mat: np.ndarray) -> np.ndarray:
    """Scale the unit columns scipy.linalg.eig returns as MATLAB's eig(A,B) returns them.

    Parameters
    ----------
    uv : numpy.ndarray
        Right generalised eigenvectors of the pencil, one per column.
    left_mat, right_mat : numpy.ndarray
        The pencil, as A and B of eig(A,B).

    Returns
    -------
    numpy.ndarray
        The same columns, each with unit B-norm when the pencil is Hermitian with a
        positive definite right matrix, and otherwise with |re|+|im| of its largest
        element equal to one.
    """

    # A Hermitian pencil whose right matrix has a Cholesky factor
    if np.array_equal(left_mat, left_mat.conj().T) and np.array_equal(right_mat, right_mat.conj().T):
        try:
            np.linalg.cholesky(right_mat)
        except np.linalg.LinAlgError:
            pass
        else:
            return uv / np.sqrt(np.real(np.sum(np.conj(uv) * (right_mat @ uv), axis=0)))

    # Every other pencil
    return uv / np.max(np.abs(np.real(uv)) + np.abs(np.imag(uv)), axis=0)


# DIV: fef251d2820597a5508661
def _track_states(overlap: np.ndarray) -> np.ndarray:
    """Greedy one-to-one eigenstate assignment by maximum overlap.

    Parameters
    ----------
    overlap : numpy.ndarray
        Square non-negative matrix of eigenvector overlaps, left-knot
        states down the rows and right-knot states across the columns.

    Returns
    -------
    numpy.ndarray
        Permutation with one 0-based right-knot index per left-knot
        state, so that right-knot quantities indexed by it are in the
        left-knot labelling.

    Raises
    ------
    ValueError
        When the largest remaining overlap is below sqrt(eps), or when
        some left-knot state was left unassigned.
    """

    # The assignment consumes the overlap matrix
    overlap = np.array(overlap, dtype=float, copy=True)
    dim = overlap.shape[0]
    perm = np.zeros(dim, dtype=int)
    state_hit = np.zeros(dim, dtype=bool)
    for _ in range(dim):
        # Match the largest remaining eigenvector overlap
        left_idx, right_idx = _max_colmajor(overlap)
        if overlap[left_idx, right_idx] < np.sqrt(np.finfo(float).eps):
            raise ValueError('state tracking failed')
        perm[left_idx] = right_idx
        state_hit[left_idx] = True
        overlap[left_idx, :] = -np.inf
        overlap[:, right_idx] = -np.inf

    if np.any(~state_hit):
        raise ValueError('state tracking failed')

    return perm


def _max_colmajor(matrix: np.ndarray) -> tuple[int, int]:
    """Subscripts of the first column-major maximum of a matrix.

    Parameters
    ----------
    matrix : numpy.ndarray
        Real two-dimensional array.

    Returns
    -------
    tuple of int
        Zero-based row and column subscripts.
    """

    linear_idx = int(np.argmax(matrix.ravel(order='F')))
    return linear_idx % matrix.shape[0], linear_idx // matrix.shape[0]


def _find_colmajor(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row and column subscripts of the true elements, column-major.

    Parameters
    ----------
    mask : numpy.ndarray
        Two-dimensional boolean array.

    Returns
    -------
    tuple of numpy.ndarray
        Zero-based row and column subscript arrays, in column-major
        order.
    """

    cols, rows = np.nonzero(mask.T)
    return rows, cols


def _grumble(
    spin_system: dict,
    parameters: dict,
    Hz: np.ndarray | sps.spmatrix,
    Hc: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement for eigenfields inputs.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.
    parameters : dict
        Experiment parameters.
    Hz : ndarray or sparse matrix
        Field-dependent part of the laboratory frame Hamiltonian.
    Hc : ndarray or sparse matrix
        Field-independent part of the laboratory frame Hamiltonian.
    """

    Hc_arr = Hc if sps.issparse(Hc) else np.asarray(Hc)
    Hz_arr = Hz if sps.issparse(Hz) else np.asarray(Hz)
    if (
        (not _is_numeric(Hc_arr))
        or (Hc_arr.ndim != 2)
        or (Hc_arr.shape[0] != Hc_arr.shape[1])
        or (not _is_numeric(Hz_arr))
        or (Hz_arr.ndim != 2)
        or (Hz_arr.shape[0] != Hz_arr.shape[1])
        or (Hc_arr.shape[0] != Hz_arr.shape[0])
    ):
        raise ValueError('Hc and Hz must be square matrices of the same size.')
    # DIV: 30b70340570e5bd179255b
    if (not _is_hermitian(Hc_arr)) or (not _is_hermitian(Hz_arr)):
        raise ValueError('Hc and Hz must be Hermitian.')
    if 'mw_freq' not in parameters:
        raise ValueError("resonance frequency must be supplied in parameters['mw_freq'] field.")
    if 'window' not in parameters:
        raise ValueError("field window must be supplied in parameters['window'] field.")
    if 'pp_tol' not in parameters:
        raise ValueError("peak position tolerance must be supplied in parameters['pp_tol'] field.")
    if 'tm_tol' not in parameters:
        raise ValueError("transition moment tolerance must be supplied in parameters['tm_tol'] field.")
    if 'fwhm' not in parameters:
        raise ValueError("transition FWHM must be supplied in parameters['fwhm'] field.")
    if not _is_real_scalar(parameters['mw_freq']):
        raise ValueError("parameters['mw_freq'] must be a real scalar.")
    if not _is_real_scalar(parameters['pp_tol']):
        raise ValueError("parameters['pp_tol'] must be a real scalar.")
    if not _is_real_scalar(parameters['tm_tol']):
        raise ValueError("parameters['tm_tol'] must be a real scalar.")
    if (not _is_real_scalar(parameters['fwhm'])) or (np.asarray(parameters['fwhm']).ravel()[0] <= 0):
        raise ValueError("parameters['fwhm'] must be a positive real scalar.")
    window = np.asarray(parameters['window'])
    if (not _is_real_numeric(window)) or (window.size != 2):
        raise ValueError("parameters['window'] must have two real elements.")
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        if 'rspt_order' not in parameters:
            raise ValueError("perturbation theory order must be supplied in parameters['rspt_order'] field.")
        if not _is_real_scalar(parameters['rspt_order']):
            raise ValueError("parameters['rspt_order'] must be a non-negative integer or np.inf.")
        rspt_order = float(np.asarray(parameters['rspt_order']).ravel()[0])
        if (not (np.isinf(rspt_order) or (rspt_order % 1 == 0))) or (rspt_order < 0):
            raise ValueError("parameters['rspt_order'] must be a non-negative integer or np.inf.")


def _is_numeric(array: np.ndarray) -> bool:
    """True for a numeric array, complex dtypes included.

    Parameters
    ----------
    array : numpy.ndarray
        Array to inspect.

    Returns
    -------
    bool
        Whether the dtype is a numeric one.
    """

    return bool(np.issubdtype(array.dtype, np.number))


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    Parameters
    ----------
    array : numpy.ndarray
        Array to inspect.

    Returns
    -------
    bool
        Whether the array is numeric and real, both of which are
        properties of the dtype.
    """

    return _is_numeric(array) and not np.issubdtype(array.dtype, np.complexfloating)


def _is_real_scalar(value: object) -> bool:
    """True for a real scalar.

    Parameters
    ----------
    value : object
        Value to inspect.

    Returns
    -------
    bool
        Whether the value is real, numeric and has exactly one element,
        so that a size-one array qualifies.
    """

    array = np.asarray(value)
    return _is_real_numeric(array) and array.size == 1


def _is_hermitian(matrix: np.ndarray) -> bool:
    """True when a square matrix equals its own conjugate transpose.

    Sparse input is tested without densifying it.

    Parameters
    ----------
    matrix : numpy.ndarray or scipy.sparse matrix
        Square two-dimensional array.

    Returns
    -------
    bool
        Whether the matrix is Hermitian to within n*eps of its own
        largest element, n being the matrix dimension. That bound is
        the accumulation error of summing at most n terms, which is
        what assembling the Hamiltonian does.
    """

    if sps.issparse(matrix):
        scale = float(abs(matrix).max()) if matrix.nnz > 0 else 0.0
        if scale == 0:
            return True
        asymmetry = float(abs(matrix - matrix.conj().T).max())
    else:
        scale = float(np.max(np.abs(matrix))) if matrix.size > 0 else 0.0
        if scale == 0:
            return True
        asymmetry = float(np.max(np.abs(matrix - matrix.conj().T)))
    return bool(asymmetry <= matrix.shape[0] * np.finfo(float).eps * scale)
