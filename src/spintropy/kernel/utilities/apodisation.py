"""
Performs free induction decay apodisation. Supports free induction decays
of any dimension. To satisfy Fourier transform symmetry requirements, the
first elements of the FID in each dimension are divided by 2, except for
singleton dimensions and those the user designates inactive. Syntax:

    fid = apodisation(spin_system, fid, winfuns, fp_half=True)

Arguments:

    fid      - the free induction decay. The function expects a column
               vector in the case of 1D FID, a 2D matrix with the time
               origin located at the (0,0) corner point in the case of
               a 2D FID, a 3D matrix with the time origin located at
               the (0,0,0) corner point in the case of a 3D FID, etc.

    winfuns  - a list of window function specifications for each
               dimension of the FID in the format [[spec],[spec],...],
               omitting singleton dimensions. The following specifica-
               tions are supported:

        []           - do nothing in this dimension

        ['none']     - no window function, but divide the first
                       point by 2 to satisfy the Fourier trans-
                       form symmetry requirement

        ['crisp']    - multiplied by cos(x)^8 half-bell. First
                       point has x=0, last point has x=pi/2.

        ['exp', k]   - multiplied by exp(-k*x). First point has
                       x=0, last point has x=1.

        ['gauss', k] - multiplied by exp(-k*(x**2)). First point
                       has x=0, last point has x=1.

        ['cos']      - multiplied by cos(x) half-bell. First po-
                       int has x=0, last point has x=pi/2.

        ['sin']      - multiplied by sin(x) full bell. First po-
                       int has x=0, last point has x=pi.

        ['sqcos']    - multiplied by cos(x)**2 half-bell. First
                       point has x=0, last point has x=pi/2.

        ['sqsin']    - multiplied by sin(x)**2 full bell. First
                       point has x=0, last point has x=pi.

        ['kaiser', k] - multiplied by a Kaiser function with the
                        side lobe attenuation factor k. The peak
                        of the Kaiser function is in the middle
                        of the FID.

        ['bad-z1', k] - emulation of a misset Z1 shim, k is a di-
                        mensionless constant proportional to the
                        shim current, a good guess for 1H NMR at
                        600 MHz is 10.

        ['bad-z2', k] - emulation of a misset Z2 shim, k is a di-
                        mensionless constant proportional to the
                        shim current, a good guess for 1H NMR at
                        600 MHz is 40.

    fp_half  - set to False to disable dividing of the first points
               by 2, this is needed when multiple window functions are
               applied to the same dimension one after another

Outputs:

    fid   - apodised free induction decay

Translated from apodisation.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=apodisation.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.special import fresnel
from scipy.signal.windows import kaiser as kaiser_window

from spintropy import num2str, report


def apodisation(spin_system: dict, fid: np.ndarray, winfuns: list[list], fp_half: bool = True) -> np.ndarray:
    """Performs free induction decay apodisation.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.

    fid : np.ndarray
        Free induction decay array (any number of dimensions).

    winfuns : list of list
        A list of window function specifications, one per
        non-singleton dimension of the FID, in the order
        those dimensions appear. Empty lists mean "do
        nothing" in the corresponding dimension.

    fp_half : bool, optional
        If True (default), divide first points by 2 to
        satisfy Fourier transform symmetry requirements.

    Returns
    -------
    fid : np.ndarray
        The apodised free induction decay.
    """

    # Check consistency
    _grumble(fid, winfuns)

    # Take a private complex copy, so that the first-point halving never reaches the caller's array
    fid = np.array(fid, dtype=complex)

    # Find non-singleton dimensions
    rel_dims = [d for d in range(fid.ndim) if fid.shape[d] > 1]

    # Exclude inactive dimensions
    act_dims = [n for n in range(len(winfuns)) if len(winfuns[n]) > 0]
    winfuns = [winfuns[n] for n in act_dims]
    rel_dims = [rel_dims[n] for n in act_dims]

    # Factors of 2
    if fp_half:
        for dim in rel_dims:
            # Index first points along each dimension
            idx = [slice(None)] * fid.ndim
            idx[dim] = 0

            # FFT symmetry requirement
            fid[tuple(idx)] = fid[tuple(idx)] / 2

            # Report to the user
            report(spin_system, 'FID dimension ' + num2str(dim + 1) + ', all first points divided by 2')

    # Window functions
    for n in range(len(rel_dims)):
        # Get dimension and its point count
        dim = rel_dims[n]
        npts = fid.shape[dim]

        # Build window function
        wf_type = winfuns[n][0]

        if wf_type == 'none':
            wf = np.ones(npts)

        elif wf_type == 'crisp':
            x = np.linspace(0, np.pi / 2, npts)
            wf = np.cos(x) ** 8

        elif wf_type == 'exp':
            x = np.linspace(0, 1, npts)
            k = winfuns[n][1]
            wf = np.exp(-k * x)

        elif wf_type == 'gauss':
            x = np.linspace(0, 1, npts)
            k = winfuns[n][1]
            wf = np.exp(-k * (x**2))

        elif wf_type == 'cos':
            x = np.linspace(0, np.pi / 2, npts)
            wf = np.cos(x)

        elif wf_type == 'sin':
            x = np.linspace(0, np.pi, npts)
            wf = np.sin(x)

        elif wf_type == 'sqcos':
            x = np.linspace(0, np.pi / 2, npts)
            wf = np.cos(x) ** 2

        elif wf_type == 'sqsin':
            x = np.linspace(0, np.pi, npts)
            wf = np.sin(x) ** 2

        elif wf_type == 'kaiser':
            k = winfuns[n][1]
            wf = kaiser_window(npts, k)

        elif wf_type == 'bad-z1':
            # For all ye lazy PhD students out there
            x = np.linspace(0, 1, npts)
            x = x[1:]
            wf = np.sinc(x * winfuns[n][1])

            # Avoid the singularity
            wf = np.concatenate(([1.0], wf))

        elif wf_type == 'bad-z2':
            # Well burn my papers and call me a teaching fellow:
            # turns out we need this too, you sloppy muppets
            x = np.linspace(0, 1, npts)
            x = x[1:]
            # DIV: 86c36163188ba2d648f650
            shim_constant = winfuns[n][1]
            x = np.sqrt(np.abs(x * shim_constant))
            shim_sign = 1.0 if shim_constant >= 0 else -1.0
            wf = np.zeros(x.shape, dtype=complex)

            # scipy.special.fresnel returns (S, C)
            for k in range(len(x)):
                S_val, C_val = fresnel(x[k])
                wf[k] = (C_val + 1j * shim_sign * S_val) / x[k]

            # Avoid the singularity
            wf = np.concatenate(([1.0], wf))

        else:
            # Complain and bomb out
            raise ValueError('window function type ' + wf_type + ' is not implemented.')

        # Apply in the active dimension
        shape = [1] * fid.ndim
        shape[dim] = npts
        fid = fid * wf.reshape(shape)

        # Report to the user
        report(spin_system, 'FID dimension ' + num2str(dim + 1) + ', ' + wf_type + ' window function applied.')

    return fid


def _grumble(fid: np.ndarray, winfuns: list[list]) -> None:
    """Consistency enforcement for apodisation inputs."""

    if not (isinstance(fid, np.ndarray) or sps.issparse(fid) or np.issubdtype(type(fid), np.number)):
        raise ValueError('fid must be a numeric array.')

    if not isinstance(winfuns, list):
        raise ValueError('winfuns must be a list.')

    if len(winfuns) != sum(s > 1 for s in np.shape(fid)):
        raise ValueError('winfuns must have one element per non-singleton dimension of fid.')

    parametrised = ('exp', 'gauss', 'kaiser', 'bad-z1', 'bad-z2')
    for n in range(len(winfuns)):
        if not isinstance(winfuns[n], list):
            raise ValueError('elements of winfuns must be lists.')
        if not winfuns[n]:
            continue
        if not isinstance(winfuns[n][0], str) or winfuns[n][0] not in (
            'none',
            'crisp',
            'exp',
            'gauss',
            'cos',
            'sin',
            'sqcos',
            'sqsin',
            'kaiser',
            'bad-z1',
            'bad-z2',
        ):
            raise ValueError('window function type is not supported.')
        if winfuns[n][0] in parametrised:
            if (
                len(winfuns[n]) != 2
                or not isinstance(winfuns[n][1], (int, float, np.integer, np.floating))
                or not np.isreal(winfuns[n][1])
                or not np.isfinite(winfuns[n][1])
            ):
                raise ValueError('window function parameter must be a finite real scalar.')
        elif len(winfuns[n]) != 1:
            raise ValueError('this window function does not take parameters.')


# I have had my results for a long time, but I do not yet
# know how I am to arrive at them.
#
# Carl Friedrich Gauss
