"""
The function x, DM = fourdif(N, m) computes the m'th derivative
Fourier spectral differentiation matrix on grid with N equispa-
ced points in [0,2pi). Syntax:

    x, DM = fourdif(N, m, compute_dm=True)

Parameters:

    N          - dimension of differentiation matrix

    m          - derivative order

    compute_dm - keyword, whether to compute the differentiation
                 matrix, True by default

Outputs:

    x          - equispaced points 0, 2*pi/N, 4*pi/N, ... , (N-1)*2*pi/N

    DM         - m-th order differentiation matrix, None when
                 compute_dm is False

Explicit formulae are used to compute the matrices for m=1 and
m=2. A discrete Fourier approach is employed for m>2. The prog-
ram computes the first column and first row and then uses the
toeplitz() function to create the matrix.

For m=1 and 2 the code implements a "flipping trick" to improve
accuracy as suggested in http://dx.doi.org/10.1137/0916073

Translated from fourdif.m

MATLAB implementation author(s):

    S.C. Reddy
    J.A.C. Weideman

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fourdif.m

"""

from __future__ import annotations

import numpy as np
from scipy.linalg import toeplitz
from spintropy import add_citation


@add_citation('Don1995', 'Chebyshev collocation differentiation matrices')
def fourdif(
    N: int,
    m: int,
    *,
    compute_dm: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Returns Fourier spectral differentiation matrix and grid points."""

    # Check consistency
    _grumble(N, m, compute_dm)

    # The grumble admits whole-number floats, but array extents need integers
    N = int(N)
    m = int(m)

    # Gridpoints
    x = 2 * np.pi * np.arange(N) / N

    # The differentiation matrix, if required
    if not compute_dm:
        return x, None

    # Grid spacing
    h = 2 * np.pi / N

    # Index vector
    kk = np.arange(1, N)

    # Half-lengths of the column, floor((N-1)/2) and ceil((N-1)/2)
    n1 = (N - 1) // 2
    n2 = -(-N // 2)
    n2 = int(np.ceil((N - 1) / 2))

    if m == 0:
        # Compute first column of zeroth derivative matrix (identity)
        col1 = np.zeros(N)
        col1[0] = 1.0
        row1 = col1.copy()

    elif m == 1:
        # Compute first column of 1st derivative matrix
        if N % 2 == 0:
            topc = 1.0 / np.tan(np.arange(1, n2 + 1) * h / 2)
            col1 = np.zeros(N)
            col1[1:] = 0.5 * ((-1.0) ** kk) * np.concatenate([topc, -topc[:n1][::-1]])
        else:
            topc = 1.0 / np.sin(np.arange(1, n2 + 1) * h / 2)
            col1 = np.zeros(N)
            col1[1:] = 0.5 * ((-1.0) ** kk) * np.concatenate([topc, topc[:n1][::-1]])
        row1 = -col1.copy()

    elif m == 2:
        # Compute first column of 2nd derivative matrix
        if N % 2 == 0:
            topc = (1.0 / np.sin(np.arange(1, n2 + 1) * h / 2)) ** 2
            col1 = np.zeros(N)
            col1[0] = -(np.pi**2) / (3 * h**2) - 1.0 / 6
            col1[1:] = -0.5 * ((-1.0) ** kk) * np.concatenate([topc, topc[:n1][::-1]])
        else:
            topc = 1.0 / np.sin(np.arange(1, n2 + 1) * h / 2) * (1.0 / np.tan(np.arange(1, n2 + 1) * h / 2))
            col1 = np.zeros(N)
            col1[0] = -(np.pi**2) / (3 * h**2) + 1.0 / 12
            col1[1:] = -0.5 * ((-1.0) ** kk) * np.concatenate([topc, -topc[:n1][::-1]])
        row1 = col1.copy()

    else:
        # Employ FFT to compute 1st column of matrix for m>2
        N1 = (N - 1) // 2

        # When N is even, include the Nyquist element; its value is
        # -N/2 when m is even, 0 when m is odd. When N is odd, omit it.
        if N % 2 == 0:
            N2_val = np.array([(-N / 2) * ((m + 1) % 2)])
        else:
            N2_val = np.array([])

        mwave = 1j * np.concatenate([np.arange(0, N1 + 1), N2_val, np.arange(-N1, 0)])

        signal = np.zeros(N)
        signal[0] = 1.0
        col1 = np.real(np.fft.ifft((mwave**m) * np.fft.fft(signal)))

        # First row: the column for an even derivative, its negative for an odd one
        if m % 2 == 0:
            row1 = col1.copy()
        else:
            col1[0] = 0.0
            row1 = -col1.copy()

    DM = toeplitz(col1, row1)

    return x, DM


def _grumble(
    N: int,
    m: int,
    compute_dm: bool,
) -> None:
    """Input validation for fourdif."""

    if not np.isscalar(N) or not np.isreal(N) or N < 1 or N != int(N):
        raise ValueError('N must be a positive real integer')

    if not np.isscalar(m) or not np.isreal(m) or m < 1 or m != int(m):
        raise ValueError('m must be a positive real integer')

    if not isinstance(compute_dm, bool):
        raise ValueError('compute_dm must be True or False')


# When you first kissed me, the desire to kiss you back
# has only very narrowly overpowered the desire to slap
# you on the face.
#
# One of IK's girlfriends
