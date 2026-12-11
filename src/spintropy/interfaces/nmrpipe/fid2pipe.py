"""
Exports phase-sensitive 2D Spinach free induction decays into native
NMRPipe time-domain files. Syntax:

    fid2pipe(spin_system, file_root, fid, parameters, nmrpipe_root)

Parameters:

    spin_system  - Spinach spin system structure

    file_root    - output file name root without shell metacharacters;
                   the function writes <file_root>_pos.fid and
                   <file_root>_neg.fid

    fid          - dictionary with fid['pos'] and fid['neg'] complex
                   matrices; rows are direct-dimension points, and
                   columns are indirect-dimension points

    parameters   - pulse sequence parameters dictionary with keys
                   sweep, npoints, offset, and spins

    nmrpipe_root - NMRPipe installation root containing com/txt2pipe.tcl
                   and nmrbin.linux212_64

Outputs:

    this function writes two NMRPipe files

Note: the exported files preserve the two Spinach echo/anti-echo
      components; recombination is done in the accompanying NMRPipe
      processing script after the direct-dimension Fourier transform

Note: the indirect dimension is written in the NMRPipe hypercomplex
      convention, two records per increment, and therefore declared
      with yN equal to twice yT

Translated from fid2pipe.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fid2pipe.m

"""

from __future__ import annotations

import os
import subprocess

import numpy as np

from spintropy import hz2ppm, num2str, spin


def fid2pipe(spin_system: dict, file_root: str, fid: dict, parameters: dict, nmrpipe_root: str) -> None:
    """Export a phase-sensitive 2D free induction decay into NMRPipe files.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system structure.
    file_root : str
        Output file name root without shell metacharacters.
    fid : dict
        Dictionary with 'pos' and 'neg' complex matrices, rows running
        along the direct dimension and columns along the indirect one.
    parameters : dict
        Pulse sequence parameters with 'sweep', 'npoints', 'offset'
        and 'spins' keys.
    nmrpipe_root : str
        NMRPipe installation root directory.
    """

    # Check consistency
    _grumble(spin_system, file_root, fid, parameters, nmrpipe_root)

    # Locate the NMRPipe program directories
    nmrbin = os.path.join(nmrpipe_root, 'nmrbin.linux212_64')
    nmrcom = os.path.join(nmrpipe_root, 'com')
    nmrtcl = os.path.join(nmrpipe_root, 'nmrtcl')

    # Set the NMRPipe runtime environment
    os.environ['PATH'] = nmrbin + os.pathsep + nmrcom + os.pathsep + os.environ.get('PATH', '')
    os.environ['LD_LIBRARY_PATH'] = os.path.join(nmrbin, 'lib') + os.pathsep + os.environ.get('LD_LIBRARY_PATH', '')
    os.environ['TCLPATH'] = nmrcom
    os.environ['TCL_LIBRARY'] = os.path.join(nmrtcl, 'tcl8.4')
    os.environ['TK_LIBRARY'] = os.path.join(nmrtcl, 'tk8.4')
    os.environ['BLT_LIBRARY'] = os.path.join(nmrtcl, 'blt2.4')
    os.environ['NMRBASE'] = nmrpipe_root
    os.environ['NMRBIN'] = nmrbin
    os.environ['NMRTXT'] = os.path.join(nmrpipe_root, 'nmrtxt')

    # Set the OpenWindows path if it is present
    if os.path.isdir(os.path.join(nmrbin, 'openwin')):
        os.environ['OPENWINHOME'] = os.path.join(nmrbin, 'openwin')

    # Take the magnet induction, the sweep widths and the carrier offsets as
    # plain doubles, so that a size-one array never reaches the formatting
    # DIV: d2cb7b789fbeb30c894d93
    magnet = float(np.asarray(spin_system['inter']['magnet']).item())
    sweep = np.asarray(parameters['sweep'], dtype=float).ravel()
    offset = np.asarray(parameters['offset'], dtype=float).ravel()

    # Convert spectrometer frequencies into MHz
    _, gamma_f2, _ = spin(parameters['spins'][1])
    _, gamma_f1, _ = spin(parameters['spins'][0])
    obs_f2 = abs(gamma_f2 * magnet / (2 * np.pi)) * 1e-6
    obs_f1 = abs(gamma_f1 * magnet / (2 * np.pi)) * 1e-6

    # Convert carrier offsets into signed ppm
    car_f2 = hz2ppm(offset[1], magnet, parameters['spins'][1])
    car_f1 = hz2ppm(offset[0], magnet, parameters['spins'][0])

    # Get acquisition dimensions, a one-dimensional array being read as a row
    npts_f2, npts_f1 = np.atleast_2d(fid['pos']).shape

    # Export echo and anti-echo components separately
    branches = ['pos', 'neg']
    quad_rots = [-1j, +1j]
    for branch, quad_rot in zip(branches, quad_rots):
        # Select the current component
        data = np.atleast_2d(fid[branch])

        # Interleave the quadrature partner records NMRPipe expects in F1
        data = np.reshape(np.vstack([data, quad_rot * data]), (npts_f2, 2 * npts_f1), order='F')

        # Write the text input for txt2pipe
        txt_file = file_root + '_' + branch + '.txt'
        try:
            file_handle = open(txt_file, 'w', newline='\n')
        except OSError as open_failure:
            raise RuntimeError('could not open the temporary text file.') from open_failure

        # One line per point, with the direct dimension running fastest
        with file_handle:
            for k in range(2 * npts_f1):
                for m in range(npts_f2):
                    point = data[m, k]
                    file_handle.write(f'{m + 1} {k + 1} {float(point.real):24.16E} {float(point.imag):24.16E}\n')

        # Convert the text file into NMRPipe format
        pipe_file = file_root + '_' + branch + '.fid'
        command = (
            os.path.join(nmrcom, 'txt2pipe.tcl')
            + ' -in '
            + txt_file
            + ' -xy -complex -time -xN '
            + num2str(2 * npts_f2)
            + ' -xT '
            + num2str(npts_f2)
            + ' -xMODE Complex'
            + ' -xSW '
            + num2str(sweep[1], 16)
            + ' -xOBS '
            + num2str(obs_f2, 16)
            + ' -xCAR '
            + num2str(car_f2, 16)
            + ' -xLAB '
            + parameters['spins'][1]
            + ' -yN '
            + num2str(2 * npts_f1)
            + ' -yT '
            + num2str(npts_f1)
            + ' -yMODE Complex'
            + ' -ySW '
            + num2str(sweep[0], 16)
            + ' -yOBS '
            + num2str(obs_f1, 16)
            + ' -yCAR '
            + num2str(car_f1, 16)
            + ' -yLAB '
            + parameters['spins'][0]
            + ' -ndim 2 -aq2D States > '
            + pipe_file
        )

        # Run the command through the shell, with its stdout and stderr merged into one string
        # DIV: a53b1d43157f5e608194aa
        result = subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        status = result.returncode
        cmdout = result.stdout

        # Remove the temporary text file
        os.remove(txt_file)

        # Report NMRPipe conversion failures
        if status != 0:
            raise RuntimeError('NMRPipe conversion failed: ' + cmdout)


def _grumble(spin_system: dict, file_root: str, fid: dict, parameters: dict, nmrpipe_root: str) -> None:
    """Consistency enforcement for fid2pipe inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a Spinach spin system structure.')

    # The magnet induction must be present, in an inter dict
    inter = spin_system.get('inter')
    if (not isinstance(inter, dict)) or ('magnet' not in inter):
        raise ValueError('spin_system.inter.magnet must be a non-zero real scalar.')

    # The magnet induction must be a non-zero finite real scalar, and a size-one array qualifies
    magnet = np.asarray(inter['magnet'])
    if (
        (not _is_real_numeric(magnet))
        or (magnet.size != 1)
        or (not bool(np.all(np.isfinite(magnet))))
        or (magnet.ravel()[0] == 0)
    ):
        raise ValueError('spin_system.inter.magnet must be a non-zero real scalar.')

    # The isotope list must be a list
    comp = spin_system.get('comp')
    if (not isinstance(comp, dict)) or ('isotopes' not in comp) or (not isinstance(comp['isotopes'], list)):
        raise ValueError('spin_system.comp.isotopes must be a cell array.')

    # The output file name root must be a non-empty string built only from
    # alphanumerics and the four characters that carry no meaning to the shell
    if (
        (not isinstance(file_root, str))
        or (len(file_root) == 0)
        or any(character.isspace() for character in file_root)
        or any((not character.isalnum()) and (character not in '/_.-') for character in file_root)
    ):
        raise ValueError('file_root must be a non-empty character string without shell metacharacters.')

    # The directory the file name root points into must exist
    out_dir = os.path.dirname(file_root)
    if (len(out_dir) > 0) and (not os.path.isdir(out_dir)):
        raise ValueError('file_root directory must exist.')

    # The two echo components must be finite numeric matrices of the same size
    if (
        (not isinstance(fid, dict))
        or ('pos' not in fid)
        or ('neg' not in fid)
        or (not _is_finite_numeric_matrix(fid['pos']))
        or (not _is_finite_numeric_matrix(fid['neg']))
        or (np.atleast_2d(fid['pos']).shape != np.atleast_2d(fid['neg']).shape)
    ):
        raise ValueError('fid must contain finite numeric fid.pos and fid.neg matrices of the same size.')

    # The parameter dict must carry the four required fields
    if (
        (not isinstance(parameters, dict))
        or ('sweep' not in parameters)
        or ('npoints' not in parameters)
        or ('offset' not in parameters)
        or ('spins' not in parameters)
    ):
        raise ValueError('parameters must contain sweep, npoints, offset, and spins fields.')

    # The two sweep widths must be positive finite real numbers
    sweep = np.asarray(parameters['sweep'])
    if (
        (not _is_real_numeric(sweep))
        or (sweep.size != 2)
        or (not bool(np.all(np.isfinite(sweep))))
        or bool(np.any(sweep <= 0))
    ):
        raise ValueError('parameters.sweep must contain two positive real numbers.')

    # The two point counts must be positive whole numbers, checked by value and not by dtype
    npoints = np.asarray(parameters['npoints'])
    if (
        (not _is_real_numeric(npoints))
        or (npoints.size != 2)
        or (not bool(np.all(np.isfinite(npoints))))
        or bool(np.any(npoints < 1))
        or bool(np.any(np.mod(npoints, 1) != 0))
    ):
        raise ValueError('parameters.npoints must contain two positive integers.')

    # The first point count is the indirect dimension and the second the direct one
    npoints_flat = npoints.ravel()
    fid_shape = np.atleast_2d(fid['pos']).shape
    if (npoints_flat[0] != fid_shape[1]) or (npoints_flat[1] != fid_shape[0]):
        raise ValueError('parameters.npoints must match the fid.pos and fid.neg dimensions.')

    # The two carrier offsets must be finite real numbers
    offset = np.asarray(parameters['offset'])
    if (not _is_real_numeric(offset)) or (offset.size != 2) or (not bool(np.all(np.isfinite(offset)))):
        raise ValueError('parameters.offset must contain two finite real numbers.')

    # The two isotope names must be strings that the spin system knows about
    spins = parameters['spins']
    if (
        (not isinstance(spins, list))
        or (len(spins) != 2)
        or (not isinstance(spins[0], str))
        or (not isinstance(spins[1], str))
        or any(isotope not in comp['isotopes'] for isotope in spins)
    ):
        raise ValueError('parameters.spins must contain two isotope names present in spin_system.')

    # The NMRPipe root must be a shell-safe path to a valid installation
    if (
        (not isinstance(nmrpipe_root, str))
        or (len(nmrpipe_root) == 0)
        or any(character.isspace() for character in nmrpipe_root)
        or any((not character.isalnum()) and (character not in '/_.-') for character in nmrpipe_root)
        or (not os.path.isdir(nmrpipe_root))
        or (not os.path.isfile(os.path.join(nmrpipe_root, 'com', 'txt2pipe.tcl')))
        or (not os.path.isfile(os.path.join(nmrpipe_root, 'nmrbin.linux212_64', 'nmrPipe')))
    ):
        raise ValueError('nmrpipe_root must be a valid NMRPipe installation root without shell metacharacters.')


def _is_finite_numeric_matrix(value: object) -> bool:
    """True for a finite numeric array of at most two dimensions, real or complex."""

    # A free induction decay is an array, never a list
    # DIV: 172c217961bd4bc939fc3c
    if not isinstance(value, np.ndarray):
        return False

    # The dtype must be numeric, which a boolean dtype is not
    if not bool(np.issubdtype(value.dtype, np.number)):
        return False

    # Three dimensions and above are refused
    if value.ndim > 2:
        return False

    # Inf and NaN are refused wherever they occur, in either part of a complex number
    return bool(np.all(np.isfinite(value)))


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    Realness is a property of the dtype, so a complex array with zero
    imaginary parts is not real, and a boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
