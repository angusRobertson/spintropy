"""
Returns true if executed inside a parallel worker process.
This function is used in the internal decision making of the
Spinach kernel: certain algorithms are switched to their serial
versions if the calculation is already running inside some
parallel loop.

Syntax:

    answer = isworkernode()

Parameters:

    none

Outputs:

    answer - True if running on a parallel worker process

Note: worker processes are branded by an environment variable,
      which this function reads.

Translated from isworkernode.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=isworkernode.m

"""

from __future__ import annotations

import os


def isworkernode() -> bool:
    """Returns True if running on a parallel worker process.

    The pool initializer brands every worker with
    ``SPINTROPY_WORKER=1``, and this function is the one place
    that brand is read.

    Returns
    -------
    bool
        True if running on a parallel worker process.
    """

    # Read the brand the pool initializer sets
    return os.environ.get('SPINTROPY_WORKER', '0') == '1'
