"""
Adaptively recursed Voitlander integrator. Computes an approximation
of an integral of field-swept EPR transition over a spherical triang-
le. Unmatched transitions use vertex quadrature rather than being
omitted; matched transitions retain triangular interpolation. Syntax:

            spec = voitlander(spin_system, parameters,
                              triangle, Ic, Iz, Qc, Qz, Hmw)

Parameters:

    triangle[0:3]['xyz'] - Cartesian coordinates of the corners of the
                           spherical triangle, unit vectors

    triangle[0:3]['tf']  - transition fields at the corners of the
                           spherical triangle, real arrays, one
                           element per transition

    triangle[0:3]['tm']  - transition moments at the corners of the sphe-
                           rical triangle, positive arrays, one
                           element per transition

    triangle[0:3]['tw']  - transition widths at the corners of the sphe-
                           rical triangle, positive arrays, one
                           element per transition

    triangle[0:3]['pd']  - energy level population differences at the
                           triangle corners, real arrays, one element
                           per transition

    triangle[0:3]['ti']  - transition identity arrays at the triangle
                           corners, one row per transition

    triangle[0:3]['tj']  - scaled field-sweep Jacobians at the triangle
                           corners, real arrays, one element per
                           transition

    Ic          - isotropic part of the coupling Hamiltonian,
                  a Hermitian matrix (set retention to 'couplings'
                  in assume() and then call hamiltonian())

    Qc          - irreducible components of the anisotropic part
                  of the coupling Hamiltonian, a list returned
                  by hamiltonian()

    Iz          - isotropic part of the Zeeman Hamiltonian, a
                  Hermitian matrix (set retention to 'zeeman'
                  in assume() and then call hamiltonian()) nor-
                  malised to 1 Tesla

    Qz          - irreducible components of the anisotropic part
                  of the Zeeman Hamiltonian, a list returned by
                  hamiltonian(), normalised to 1 Tesla

    Hmw         - perturbation operator, a Hermitian matrix

    parameters['b_axis']  - a vector of magnetic field values, Tesla

    parameters['int_tol'] - integration accuracy tolerance

Outputs:

    spec        - ESR spectrum integral over the triangle, array
                  of the same dimension as parameters['b_axis']

Translated from voitlander.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=voitlander.m

"""

from __future__ import annotations

import operator

import numpy as np
import scipy.sparse as sps

from spintropy import eigenfields, lorentzcon, orientation, parfor, rootmatch, sphtarea, sphtrsubd

# The seven keys of an eigenset, in the order eigenfields() writes them
_EIGENSET_KEYS = ('xyz', 'tf', 'tm', 'tw', 'pd', 'ti', 'tj')


def voitlander(
    spin_system: dict,
    parameters: dict,
    triangle: list[dict],
    Ic: np.ndarray | sps.spmatrix,
    Iz: np.ndarray | sps.spmatrix,
    Qc: list,
    Qz: list,
    Hmw: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Adaptively recursed Voitlander integrator for field-swept EPR.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.
    parameters : dict
        Experiment parameters; see the module docstring.
    triangle : list of dict
        Three eigenset dictionaries, one per corner of the spherical
        triangle, each carrying the seven keys eigenfields() returns
        with 'xyz' filled in by the caller.
    Ic : ndarray or sparse matrix
        Isotropic part of the coupling Hamiltonian.
    Iz : ndarray or sparse matrix
        Isotropic part of the Zeeman Hamiltonian at 1 Tesla.
    Qc : list
        Irreducible components of the anisotropic coupling Hamiltonian.
    Qz : list
        Irreducible components of the anisotropic Zeeman Hamiltonian.
    Hmw : ndarray or sparse matrix
        Perturbation operator.

    Returns
    -------
    numpy.ndarray
        ESR spectrum integral over the triangle, complex array of the
        same shape as parameters['b_axis'].
    """

    # Check consistency
    _grumble(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)

    # The grumble validates copies, so normalise before the body indexes them
    triangle = [{**vertex, **{k: np.asarray(vertex[k]) for k in _EIGENSET_KEYS}} for vertex in triangle]

    # Get traingle subdivision midpoints
    r12, r23, r31 = sphtrsubd(triangle[0]['xyz'], triangle[1]['xyz'], triangle[2]['xyz'])

    # First subdivision midpoint eigenset
    phi, elev, _ = _cart2sph(r12[0], r12[1], r12[2])
    # DIV: 85e86d0bbc1769061ad737
    parameters12 = dict(parameters)
    parameters12['orientation'] = np.array([0.0, np.pi / 2 - elev, phi])
    Hz = Iz + orientation(Qz, parameters12['orientation'])
    Hc = Ic + orientation(Qc, parameters12['orientation'])
    eigenset12 = eigenfields(spin_system, parameters12, Hz, Hc, Hmw)
    eigenset12['xyz'] = np.array([r12[0], r12[1], r12[2]])

    # Second subdivision midpoint eigenset
    phi, elev, _ = _cart2sph(r23[0], r23[1], r23[2])
    parameters23 = dict(parameters)
    parameters23['orientation'] = np.array([0.0, np.pi / 2 - elev, phi])
    Hz = Iz + orientation(Qz, parameters23['orientation'])
    Hc = Ic + orientation(Qc, parameters23['orientation'])
    eigenset23 = eigenfields(spin_system, parameters23, Hz, Hc, Hmw)
    eigenset23['xyz'] = np.array([r23[0], r23[1], r23[2]])

    # Third subdivision midpoint eigenset
    phi, elev, _ = _cart2sph(r31[0], r31[1], r31[2])
    parameters31 = dict(parameters)
    parameters31['orientation'] = np.array([0.0, np.pi / 2 - elev, phi])
    Hz = Iz + orientation(Qz, parameters31['orientation'])
    Hc = Ic + orientation(Qc, parameters31['orientation'])
    eigenset31 = eigenfields(spin_system, parameters31, Hz, Hc, Hmw)
    eigenset31['xyz'] = np.array([r31[0], r31[1], r31[2]])

    # Eigensets for the vertices (three each) of the four subdivision traingles
    triangle_a = [triangle[0], eigenset12, eigenset31]
    triangle_b = [eigenset12, triangle[1], eigenset23]
    triangle_c = [eigenset31, eigenset23, triangle[2]]
    triangle_d = [eigenset12, eigenset23, eigenset31]

    # Compute the subdivided integral
    spec_sub = (
        _trint(parameters, triangle_a)
        + _trint(parameters, triangle_b)
        + _trint(parameters, triangle_c)
        + _trint(parameters, triangle_d)
    )

    # Compute the direct integral
    spec_dir = _trint(parameters, triangle)

    # Simpson-Richardson correction
    spec_sim = (4 * spec_sub - spec_dir) / 3

    # If the accuracy is insufficient, recurse
    int_tol = float(np.asarray(parameters['int_tol']).ravel()[0])
    if np.linalg.norm(np.ravel(spec_dir - spec_sub), 2) > int_tol:
        # Compute the four triangles of the subdivision via asynchronous recursion
        # DIV: be781c8c2763da0428d50e
        spec = parfor(
            _voitlander_algorithm,
            range(4),
            ([triangle_a, triangle_b, triangle_c, triangle_d], spin_system, parameters, Ic, Iz, Qc, Qz, Hmw),
            reduction=operator.add,
        )

    else:
        # Good enough
        spec = spec_sim

    return spec


def _voitlander_algorithm(
    n: int,
    subtriangles: list[list[dict]],
    spin_system: dict,
    parameters: dict,
    Ic: np.ndarray | sps.spmatrix,
    Iz: np.ndarray | sps.spmatrix,
    Qc: list,
    Qz: list,
    Hmw: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """One recursive descent into a subdivision triangle.

    Parameters
    ----------
    n : int
        Index of the subdivision triangle, 0 to 3.
    subtriangles : list of list of dict
        The four subdivision triangles, a/b/c/d in order.
    spin_system : dict
        Spinach spin system data structure.
    parameters : dict
        Experiment parameters; see the module docstring.
    Ic, Iz : ndarray or sparse matrix
        Isotropic parts of the coupling and Zeeman Hamiltonians.
    Qc, Qz : list
        Irreducible components of the two anisotropic Hamiltonians.
    Hmw : ndarray or sparse matrix
        Perturbation operator.

    Returns
    -------
    numpy.ndarray
        Spectrum integral over the subdivision triangle.
    """

    return voitlander(spin_system, parameters, subtriangles[n], Ic, Iz, Qc, Qz, Hmw)


def _trint(parameters: dict, triangle: list[dict]) -> np.ndarray:
    """Single-triangle Voitlander integrator.

    Parameters
    ----------
    parameters : dict
        Experiment parameters; only 'b_axis' is read.
    triangle : list of dict
        Three eigenset dictionaries, one per corner.

    Returns
    -------
    numpy.ndarray
        Complex spectrum array of the same shape as parameters['b_axis'].
    """

    b_axis = np.asarray(parameters['b_axis'], dtype=float)

    # Preallocate the spectrum
    spec = np.zeros(b_axis.shape, dtype=complex)

    # Skip triangles without transitions
    if triangle[0]['ti'].size == 0 and triangle[1]['ti'].size == 0 and triangle[2]['ti'].size == 0:
        return spec

    # Initialise transition index lists
    idx1: list[int] = []
    idx2: list[int] = []
    idx3: list[int] = []
    used1 = np.zeros(triangle[0]['tf'].size, dtype=bool)
    used2 = np.zeros(triangle[1]['tf'].size, dtype=bool)
    used3 = np.zeros(triangle[2]['tf'].size, dtype=bool)

    # Get spherical edge lengths
    xyz1 = np.asarray(triangle[0]['xyz'], dtype=float).ravel(order='F')
    xyz2 = np.asarray(triangle[1]['xyz'], dtype=float).ravel(order='F')
    xyz3 = np.asarray(triangle[2]['xyz'], dtype=float).ravel(order='F')
    eps = np.finfo(float).eps
    edge12 = max(np.arccos(max(-1.0, min(1.0, float(np.dot(xyz1, xyz2))))), eps)
    edge23 = max(np.arccos(max(-1.0, min(1.0, float(np.dot(xyz2, xyz3))))), eps)
    edge31 = max(np.arccos(max(-1.0, min(1.0, float(np.dot(xyz3, xyz1))))), eps)

    # Process level pairs
    if _ncols(triangle[0]['ti']) >= 2 and _ncols(triangle[1]['ti']) >= 2 and _ncols(triangle[2]['ti']) >= 2:
        # Find level pairs with roots at triangle vertices
        pair_list = _unique_rows_stable(
            np.vstack([triangle[0]['ti'][:, 0:2], triangle[1]['ti'][:, 0:2], triangle[2]['ti'][:, 0:2]])
        )

        # Match same-pair roots by
        # nearest field continuation
        for p in range(pair_list.shape[0]):
            # Get candidate roots for this level pair
            cand1 = np.flatnonzero(
                (~used1) & (triangle[0]['ti'][:, 0] == pair_list[p, 0]) & (triangle[0]['ti'][:, 1] == pair_list[p, 1])
            )
            cand2 = np.flatnonzero(
                (~used2) & (triangle[1]['ti'][:, 0] == pair_list[p, 0]) & (triangle[1]['ti'][:, 1] == pair_list[p, 1])
            )
            cand3 = np.flatnonzero(
                (~used3) & (triangle[2]['ti'][:, 0] == pair_list[p, 0]) & (triangle[2]['ti'][:, 1] == pair_list[p, 1])
            )
            if cand1.size == 0 or cand2.size == 0 or cand3.size == 0:
                continue

            # Match roots by global field-continuation cost
            root1, root2, root3 = rootmatch(
                triangle[0]['tf'][cand1],
                triangle[1]['tf'][cand2],
                triangle[2]['tf'][cand3],
                edge12,
                edge23,
                edge31,
            )

            # Index updates
            idx1.extend(cand1[root1].tolist())
            idx2.extend(cand2[root2].tolist())
            idx3.extend(cand3[root3].tolist())
            used1[cand1[root1]] = True
            used2[cand2[root2]] = True
            used3[cand3[root3]] = True

    # Match identity-poor leftovers by field continuation
    if _ncols(triangle[0]['ti']) < 2 or _ncols(triangle[1]['ti']) < 2 or _ncols(triangle[2]['ti']) < 2:
        # Get unused roots
        cand1 = np.flatnonzero(~used1)
        cand2 = np.flatnonzero(~used2)
        cand3 = np.flatnonzero(~used3)

        # Match roots by global field-continuation cost
        root1, root2, root3 = rootmatch(
            triangle[0]['tf'][cand1],
            triangle[1]['tf'][cand2],
            triangle[2]['tf'][cand3],
            edge12,
            edge23,
            edge31,
        )

        # Index updates
        idx1.extend(cand1[root1].tolist())
        idx2.extend(cand2[root2].tolist())
        idx3.extend(cand3[root3].tolist())

    # Transition count
    ntrans = len(idx1)

    # Get triangle area
    S = sphtarea(xyz1, xyz2, xyz3)

    # Preserve unmatched lines using vertex quadrature over their third of the area
    matched = [idx1, idx2, idx3]
    for k in range(3):
        unmatched = np.setdiff1d(np.arange(triangle[k]['tf'].size), np.asarray(matched[k], dtype=int))
        for n in unmatched:
            weight = triangle[k]['tm'][n] * triangle[k]['tj'][n] * triangle[k]['pd'][n]
            if np.isfinite(weight):
                field = triangle[k]['tf'][n]
                spec = spec + (S / 3) * lorentzcon(
                    np.array([field, field, field]), weight, triangle[k]['tw'][n], b_axis
                )

    # Build spectrum
    for n in range(ntrans):
        # Get transition indices
        idx_a = idx1[n]
        idx_b = idx2[n]
        idx_c = idx3[n]

        # Get signal information
        line_width = np.mean(
            [triangle[0]['tw'][idx_a], triangle[1]['tw'][idx_b], triangle[2]['tw'][idx_c]],
        )

        # Average finite vertex-wise intensity weights
        tran_prod = np.array(
            [
                triangle[0]['tm'][idx_a] * triangle[0]['tj'][idx_a] * triangle[0]['pd'][idx_a],
                triangle[1]['tm'][idx_b] * triangle[1]['tj'][idx_b] * triangle[1]['pd'][idx_b],
                triangle[2]['tm'][idx_c] * triangle[2]['tj'][idx_c] * triangle[2]['pd'][idx_c],
            ],
            dtype=float,
        )
        tran_prod = tran_prod[np.isfinite(tran_prod)]

        # Drop instabilities
        if tran_prod.size == 0:
            continue
        else:
            tran_amp = float(np.mean(tran_prod))

        # Convolutions of Lorentzians with triangles
        spec = spec + S * lorentzcon(
            np.array([triangle[0]['tf'][idx_a], triangle[1]['tf'][idx_b], triangle[2]['tf'][idx_c]]),
            tran_amp,
            line_width,
            b_axis,
        )

    return spec


# DIV: 4c8ee4aced0eee48f1d088
def _cart2sph(
    x: int | float | np.integer | np.floating,
    y: int | float | np.integer | np.floating,
    z: int | float | np.integer | np.floating,
) -> tuple[float, float, float]:
    """Transform Cartesian to spherical coordinates.

    Parameters
    ----------
    x, y, z : float
        Cartesian coordinates.

    Returns
    -------
    az : float
        Counterclockwise angle in the xy plane measured from the
        positive x axis, radians, on (-pi, pi].
    elev : float
        Elevation angle FROM THE XY PLANE, radians, not colatitude.
    r : float
        Radius.
    """

    hypotxy = float(np.hypot(x, y))
    r = float(np.hypot(hypotxy, z))
    elev = float(np.arctan2(z, hypotxy))
    az = float(np.arctan2(y, x))
    return az, elev, r


def _ncols(array: np.ndarray) -> int:
    """Number of columns.

    Parameters
    ----------
    array : numpy.ndarray
        Array to inspect.

    Returns
    -------
    int
        The second dimension; a one-dimensional array is a column
        vector and has exactly one column.
    """

    return int(array.shape[1]) if array.ndim >= 2 else 1


def _nrows(array: np.ndarray) -> int:
    """Number of rows.

    Parameters
    ----------
    array : numpy.ndarray
        Array to inspect.

    Returns
    -------
    int
        The first dimension; a bare scalar has exactly one row.
    """

    return int(array.shape[0]) if array.ndim >= 1 else 1


def _unique_rows_stable(rows: np.ndarray) -> np.ndarray:
    """Distinct rows in order of first appearance.

    Parameters
    ----------
    rows : numpy.ndarray
        Two-dimensional array whose rows are to be deduplicated.

    Returns
    -------
    numpy.ndarray
        The distinct rows, in the order in which they first appear.
    """

    seen: dict[tuple, None] = {}
    for row in rows:
        seen.setdefault(tuple(row.tolist()), None)
    return np.array(list(seen.keys()), dtype=rows.dtype).reshape(len(seen), rows.shape[1])


def _grumble(
    spin_system: dict,
    parameters: dict,
    triangle: list[dict],
    Ic: np.ndarray | sps.spmatrix,
    Iz: np.ndarray | sps.spmatrix,
    Qc: list,
    Qz: list,
    Hmw: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement for voitlander inputs.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.
    parameters : dict
        Experiment parameters.
    triangle : list of dict
        Three eigenset dictionaries, one per corner.
    Ic, Iz : ndarray or sparse matrix
        Isotropic parts of the coupling and Zeeman Hamiltonians.
    Qc, Qz : list
        Irreducible components of the two anisotropic Hamiltonians.
    Hmw : ndarray or sparse matrix
        Perturbation operator.
    """

    if (
        (not isinstance(spin_system, dict))
        or (not isinstance(spin_system.get('bas'), dict))
        or ('formalism' not in spin_system['bas'])
    ):
        raise ValueError('spin_system must be a Spinach data structure with basis information.')
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a dictionary.')
    if 'b_axis' not in parameters:
        raise ValueError("field sweep axis must be supplied in parameters['b_axis'] field.")
    if not _is_finite_real_vector(parameters['b_axis']):
        raise ValueError("parameters['b_axis'] must be a finite real vector.")
    if 'int_tol' not in parameters:
        raise ValueError("integration tolerance must be supplied in parameters['int_tol'] field.")
    if (not _is_real_scalar(parameters['int_tol'])) or (np.asarray(parameters['int_tol']).ravel()[0] <= 0):
        raise ValueError("parameters['int_tol'] must be a positive real scalar.")
    if 'mw_freq' not in parameters:
        raise ValueError("resonance frequency must be supplied in parameters['mw_freq'] field.")
    if not _is_real_scalar(parameters['mw_freq']):
        raise ValueError("parameters['mw_freq'] must be a real scalar.")
    if 'window' not in parameters:
        raise ValueError("field window must be supplied in parameters['window'] field.")
    window = np.asarray(parameters['window'])
    if (not _is_real_numeric(window)) or (window.size != 2):
        raise ValueError("parameters['window'] must have two real elements.")
    if 'pp_tol' not in parameters:
        raise ValueError("peak position tolerance must be supplied in parameters['pp_tol'] field.")
    if not _is_real_scalar(parameters['pp_tol']):
        raise ValueError("parameters['pp_tol'] must be a real scalar.")
    if 'tm_tol' not in parameters:
        raise ValueError("transition moment tolerance must be supplied in parameters['tm_tol'] field.")
    if not _is_real_scalar(parameters['tm_tol']):
        raise ValueError("parameters['tm_tol'] must be a real scalar.")
    if 'fwhm' not in parameters:
        raise ValueError("transition FWHM must be supplied in parameters['fwhm'] field.")
    fwhm = np.asarray(parameters['fwhm'])
    if (not _is_real_scalar(fwhm)) or (not np.isfinite(fwhm.ravel()[0])) or (fwhm.ravel()[0] <= 0):
        raise ValueError("parameters['fwhm'] must be a finite positive real scalar.")
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        if 'rspt_order' not in parameters:
            raise ValueError("perturbation theory order must be supplied in parameters['rspt_order'] field.")
        if not _is_real_scalar(parameters['rspt_order']):
            raise ValueError("parameters['rspt_order'] must be a non-negative integer or np.inf.")
        rspt_order = float(np.asarray(parameters['rspt_order']).ravel()[0])
        if ((rspt_order % 1 != 0) and (not np.isinf(rspt_order))) or (rspt_order < 0):
            raise ValueError("parameters['rspt_order'] must be a non-negative integer or np.inf.")
    if (not isinstance(triangle, (list, tuple))) or (len(triangle) != 3):
        raise ValueError('triangle must be a three-element list of eigenset dictionaries.')
    if not all(isinstance(vertex, dict) and all(key in vertex for key in _EIGENSET_KEYS) for vertex in triangle):
        raise ValueError('triangle vertices must contain xyz, tf, tm, tw, pd, ti, and tj fields.')
    for n in range(3):
        xyz = np.asarray(triangle[n]['xyz'])
        if (not _is_real_numeric(xyz)) or (xyz.size != 3) or (not np.all(np.isfinite(xyz))):
            raise ValueError('triangle vertex xyz fields must be three-element finite real vectors.')
        if abs(np.linalg.norm(np.asarray(xyz, dtype=float).ravel(order='F')) - 1) > np.sqrt(np.finfo(float).eps):
            raise ValueError('triangle vertex xyz fields must be unit vectors.')
        tf = np.asarray(triangle[n]['tf'])
        if (not _is_real_numeric(tf)) or (not _is_column(tf)) or (not np.all(np.isfinite(tf))):
            raise ValueError('triangle vertex tf fields must be finite real column vectors.')
        tm = np.asarray(triangle[n]['tm'])
        if (not _is_real_numeric(tm)) or (not _is_column(tm)) or (not np.all(np.isfinite(tm))) or bool(np.any(tm < 0)):
            raise ValueError('triangle vertex tm fields must be finite non-negative real column vectors.')
        tw = np.asarray(triangle[n]['tw'])
        if (not _is_real_numeric(tw)) or (not _is_column(tw)) or (not np.all(np.isfinite(tw))) or bool(np.any(tw <= 0)):
            raise ValueError('triangle vertex tw fields must be finite positive real column vectors.')
        pd = np.asarray(triangle[n]['pd'])
        if (not _is_real_numeric(pd)) or (not _is_column(pd)) or (not np.all(np.isfinite(pd))):
            raise ValueError('triangle vertex pd fields must be finite real column vectors.')
        tj = np.asarray(triangle[n]['tj'])
        if (not _is_real_numeric(tj)) or (not _is_column(tj)) or bool(np.any(np.isnan(tj))):
            raise ValueError('triangle vertex tj fields must be real column vectors without NaN elements.')
        ti = np.asarray(triangle[n]['ti'])
        # DIV: 36b254b586d058589de6a9
        if (
            (not _is_real_numeric(ti))
            or (not np.all(np.isfinite(ti)))
            or bool(np.any(np.mod(ti, 1) != 0))
            or bool(np.any(ti < 0))
        ):
            raise ValueError('triangle vertex ti fields must contain finite non-negative real integers.')
        if (
            (tf.size != tm.size)
            or (tf.size != tw.size)
            or (tf.size != pd.size)
            or (tf.size != tj.size)
            or (tf.size != _nrows(ti))
        ):
            raise ValueError('triangle vertex transition fields must have matching numbers of rows.')
    Ic_arr = Ic if sps.issparse(Ic) else np.asarray(Ic)
    Iz_arr = Iz if sps.issparse(Iz) else np.asarray(Iz)
    if (
        (not _is_numeric(Ic_arr))
        or (not _is_numeric(Iz_arr))
        or (Ic_arr.ndim != 2)
        or (Iz_arr.ndim != 2)
        or (Ic_arr.shape[0] != Ic_arr.shape[1])
        or (Iz_arr.shape[0] != Iz_arr.shape[1])
        or (Ic_arr.shape != Iz_arr.shape)
    ):
        raise ValueError('Ic and Iz must be square matrices of the same size.')
    if (not _is_hermitian(Ic_arr)) or (not _is_hermitian(Iz_arr)):
        raise ValueError('Ic and Iz must be Hermitian.')
    if (not isinstance(Qc, list)) or (not isinstance(Qz, list)):
        raise ValueError('Qc and Qz must be lists.')
    Hmw_arr = Hmw if sps.issparse(Hmw) else np.asarray(Hmw)
    if (not _is_numeric(Hmw_arr)) or (Hmw_arr.ndim > 2):
        raise ValueError('Hmw must be a matrix matching Ic and Iz or a column vector of matching dimension.')
    # scipy sparse .size counts STORED elements, so ask the shape instead
    n_hmw = int(np.prod(Hmw_arr.shape))
    if (Hmw_arr.shape != Ic_arr.shape) and not (_is_column(Hmw_arr) and n_hmw == Ic_arr.shape[0]):
        raise ValueError('Hmw must be a matrix matching Ic and Iz or a column vector of matching dimension.')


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


def _is_finite_real_vector(value: object) -> bool:
    """True for a finite real array that is vector-shaped.

    Parameters
    ----------
    value : object
        Value to inspect.

    Returns
    -------
    bool
        Whether the value is real, numeric, finite and vector-shaped;
        a bare scalar, of ndim 0, counts as a vector.
    """

    array = np.asarray(value)
    if not _is_real_numeric(array):
        return False
    if not (array.ndim <= 1 or (array.ndim == 2 and 1 in array.shape)):
        return False
    return bool(np.all(np.isfinite(array)))


# DIV: 8b55ab79d08d8effcd392d
def _is_column(array: np.ndarray) -> bool:
    """True for an array with exactly one column.

    Parameters
    ----------
    array : numpy.ndarray
        Array to inspect.

    Returns
    -------
    bool
        Whether the array is one-dimensional or a single-column matrix.
    """

    return array.ndim <= 1 or (array.ndim == 2 and array.shape[1] == 1)


def _is_hermitian(matrix: np.ndarray) -> bool:
    """True when a square matrix equals its own conjugate transpose.

    Sparse input is tested without densifying it. The bound is the
    sibling's, and must stay the sibling's: a matrix this
    accepts is handed straight to eigenfields, so a looser test here
    reports the failure from the wrong function.

    Parameters
    ----------
    matrix : numpy.ndarray or scipy.sparse matrix
        Square two-dimensional array.

    Returns
    -------
    bool
        Whether the matrix is Hermitian to within n*eps of its own
        largest element, n being the matrix dimension.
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
