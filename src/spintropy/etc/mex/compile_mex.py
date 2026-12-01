"""
MEX compilation utility. Rebuilds all C++ MEX binaries of
the Spinach installation that contains this file, placing
each binary next to its source. Syntax:

    compile_mex()

Note: Spintropy ships no compiled extensions. The five MEX
      functions this utility rebuilds -- lorentzcon, gauss-
      con, cubic_roots, spsortrows and spunicols -- are all
      pure Python here, and are the only implementations of
      those functions rather than fast paths beside slower
      ones, so there is nothing to build. The five compiler
      calls are kept, with their argument lists unchanged,
      and are routed to the stand-in for the MEX compiler
      command defined at the bottom of this file, which re-
      ports the build it was asked for and produces nothing.

Note: the paths handed to the compiler name .cpp sources
      that exist in the Spinach tree and not in this one.
      They are reported, never opened, so no path here is
      required to resolve.

Translated from compile_mex.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=compile_mex.m

"""

from __future__ import annotations

import os


def compile_mex() -> None:
    """Rebuilds the C++ MEX binaries of the surrounding Spinach tree.

    Locates the installation from the path of this file, then hands
    five C++ sources to the MEX compiler, asking for each binary to be
    written back into the directory its source came from. Spintropy
    has no MEX layer for them to reach, so nothing is compiled and
    nothing is written.

    Returns
    -------
    None
        The function is called for its effect, and here that effect is
        five reports.
    """

    # Get own location, less the trailing '/etc/mex/compile_mex'
    P = os.path.splitext(os.path.abspath(__file__))[0]
    P = P[:-20]

    # Lorentzian convolution
    mex(
        '-R2018a',
        '-O',
        '-DNDEBUG',
        'COMPFLAGS=$COMPFLAGS',
        'LINKFLAGS=$LINKFLAGS',
        P + '/kernel/line_shapes/lorentzcon.cpp',
        '-outdir',
        P + '/kernel/line_shapes',
    )

    # Gaussian convolution
    mex(
        '-R2018a',
        '-O',
        '-DNDEBUG',
        'COMPFLAGS=$COMPFLAGS',
        'LINKFLAGS=$LINKFLAGS',
        P + '/kernel/line_shapes/gausscon.cpp',
        '-outdir',
        P + '/kernel/line_shapes',
    )

    # Cubic polynomial roots
    mex(
        '-R2018a',
        '-O',
        '-DNDEBUG',
        'COMPFLAGS=$COMPFLAGS',
        'LINKFLAGS=$LINKFLAGS',
        P + '/kernel/eigenfields/cubic_roots.cpp',
        '-outdir',
        P + '/kernel/eigenfields',
    )

    # Sparse double row sorter
    mex(
        '-R2018a',
        '-O',
        '-DNDEBUG',
        P + '/kernel/indexing/spsortrows.cpp',
        '-outdir',
        P + '/kernel/indexing',
    )

    # Sparse double unique columns
    mex(
        '-R2018a',
        '-O',
        '-DNDEBUG',
        P + '/kernel/indexing/spunicols.cpp',
        '-outdir',
        P + '/kernel/indexing',
    )


def mex(*varargin: str) -> None:
    """Stand-in for the MEX compiler command, MATLAB's mex.

    The MEX compiler drives the platform C++ compiler and writes a
    loadable binary into the folder its -outdir switch names, or into
    the current folder when there is none. Spintropy has no compiled
    extensions and no build step, so this reports the request and
    returns having produced nothing. It sits at module level so that a
    caller can substitute a real builder for it.

    Parameters
    ----------
    *varargin : str
        Compiler switches, source paths and output directories, in the
        order the MEX compiler accepts them.

    Returns
    -------
    None
        Nothing is compiled and nothing is written.
    """

    # Report the requested build
    print('mex: Spintropy has no MEX layer, nothing compiled: ' + ' '.join(varargin))
