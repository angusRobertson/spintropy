"""
Plots the sparsity pattern of an RCV matrix. Syntax:

    spy(a)

Parameters:

    a   - RCV sparse matrix

Outputs:

    produces a sparsity plot

Note: the pattern is drawn into the current matplotlib axes and
      nothing is returned. The figure is not shown here; no module
      under kernel/ calls plt.show(), that being the caller's job.

Note: the conversion goes through sparse(), so duplicate (row,col)
      entries are summed and a cancelling pair vanishes before
      anything is drawn. Passing full() here would densify.

Note: the pattern is drawn as MATLAB's spy draws it, with each mark
      at its row and column counted from one and the number of
      non-zeroes under the x axis. Stored NaN entries are drawn as
      markers.

Translated from @rcv/spy.m

MATLAB implementation author(s):

    m.keitel@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rcv/spy.m

"""

from __future__ import annotations

from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.sparse import sparse as _sparse
from spintropy.matlab.spy import spy as _matlab_spy


def spy(a: Rcv) -> None:
    """Plot the sparsity pattern of an RCV sparse matrix.

    Parameters
    ----------
    a : Rcv
        An RCV sparse matrix.

    Returns
    -------
    None
        The sparsity pattern is drawn into the current matplotlib
        axes.
    """

    # Check consistency
    _grumble(a)

    # Delegate to MATLAB's spy
    # KEEP: ae1a63ba6b1ba1b96e32a1
    _matlab_spy(_sparse(a))


def _grumble(a: Rcv) -> None:
    """Consistency enforcement for spy.

    Parameters
    ----------
    a : Rcv
        Must be an RCV sparse matrix.
    """

    # The input must be an RCV sparse matrix
    if not isinstance(a, Rcv):
        raise ValueError('the input must be an RCV sparse matrix.')
