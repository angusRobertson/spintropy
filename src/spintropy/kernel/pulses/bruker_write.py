"""
Saves pulses in Bruker format. The result is a text file with a
list of amplitudes and phases, usable in TopSpin.

Syntax:

    bruker_write(X, Y, dt, file_name)

Parameters:

    X         - in-phase channel pulse amplitudes, a
                1D array in Hz

    Y         - in-phase channel pulse amplitudes, a
                1D array in Hz

    dt        - time slice duration, seconds

    file_name - name of output file with .txt exten-
                sion, a character string

Outputs:

    the function writes an ASCII text file

Translated from bruker_write.m

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bruker_write.m

"""

from __future__ import annotations

import numpy as np
from datetime import datetime
from spintropy import cartesian2polar


def bruker_write(X: np.ndarray, Y: np.ndarray, dt: int | float | np.integer | np.floating, file_name: str) -> None:
    """Saves pulses in Bruker JCAMP-DX format for TopSpin."""

    # Check consistency
    _grumble(X, Y, dt, file_name)

    # Get amplitudes and phases
    amp, phi, _, _, _, _, _, _ = cartesian2polar(X, Y)

    # Wrap phases to [0, 2*pi] and convert to degrees
    phi = np.rad2deg(phi % (2.0 * np.pi))

    # Bruker amplitude scale is 0 to 100
    if np.fmax.reduce(amp) > 0:
        amp = 100 * amp / np.fmax.reduce(amp)

    # Interval count, min and max
    n_ints = X.size
    T = n_ints * dt
    min_amp = np.fmin.reduce(amp)
    max_amp = np.fmax.reduce(amp)
    min_phi = np.fmin.reduce(phi)
    max_phi = np.fmax.reduce(phi)

    # Date and time
    now = datetime.now()
    date_str = now.strftime('%d/%m/%Y')
    time_str = now.strftime('%H:%M:%S')

    # Write shaped pulse header lines
    lines = [
        '##TITLE= Optimal control pulse',
        '##JCAMP-DX= 5.00 Bruker JCAMP library',
        '##DATA TYPE= Shape Data',
        '##ORIGIN= SPINACH',
        '##OWNER= <demo>',
        f'##DATE={date_str}',
        f'##TIME={time_str}',
        '##$SHAPE_PARAMETERS=',
        f'##MINX= {min_amp}',
        f'##MAXX= {max_amp}',
        f'##MINY= {min_phi}',
        f'##MAXY= {max_phi}',
        '##$SHAPE_EXMODE= Universal',
        '##$SHAPE_TOTROT=',
        '##$SHAPE_TYPE= Excitation',
        '##$SHAPE_USER_DEF=',
        '##$SHAPE_REPHFAC= ',
        '##$SHAPE_BWFAC=',
        '##$SHAPE_BWFAC50=',
        '##$SHAPE_INTEGFAC=',
        '##$SHAPE_MODE=',
        f'##$SHAPE_LENGTH={1e6 * T}',
        f'##NPOINTS={n_ints}',
        '##XYPOINTS= (XY..XY..)',
    ]

    # Write the file
    with open(file_name, 'w') as fh:
        # Write header lines
        for line in lines:
            fh.write(line + '\n')

        # Append amplitude-phase data
        for a, p in zip(amp.ravel(), phi.ravel()):
            fh.write(f'{a} {p}\n')

        # End marker
        fh.write('##END\n')


def _grumble(X: np.ndarray, Y: np.ndarray, dt: int | float | np.integer | np.floating, file_name: str) -> None:
    """Input validation for bruker_write."""

    if not isinstance(X, np.ndarray) or not np.isrealobj(X) or X.ndim != 1:
        raise ValueError('X must be a real 1D numpy array.')

    if not isinstance(Y, np.ndarray) or not np.isrealobj(Y) or Y.ndim != 1:
        raise ValueError('Y must be a real 1D numpy array.')

    if X.size != Y.size:
        raise ValueError('X and Y must have the same number of elements.')

    if not np.isscalar(dt) or not np.isreal(dt) or dt <= 0:
        raise ValueError('dt must be a positive real scalar.')

    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')
