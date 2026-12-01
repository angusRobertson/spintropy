"""
An include that starts profiling infrastructure around parallel
stages. Should be invoked just before a parallel loop.

Translated from parallel_profiler_start.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=parallel_profiler_start.m

"""

from __future__ import annotations

import time

from spintropy import isworkernode


def parallel_profiler_start(spin_system: dict) -> dict:
    """Starts profiling infrastructure for parallel stages.

    Only wall-clock timing is started. With 'dafuq' in sys.enable,
    the state also flags that a detailed profile was requested.

    Parameters
    ----------
    spin_system : dict
        The Spinach data structure.

    Returns
    -------
    dict
        A profiler state dictionary containing the start time.
        Pass this to parallel_profiler_report when the parallel
        stage completes.
    """

    profiler_state = {}

    # Brief parallel profiler start (timing)
    profiler_state['start_time'] = time.time()

    # Detailed parallel profiler start, which only flags the request
    # DIV: 2953ef21ee37d4c2558f1d
    enable_list = spin_system.get('sys', {}).get('enable', [])
    if not isworkernode() and 'dafuq' in enable_list:
        profiler_state['detailed'] = True
    else:
        profiler_state['detailed'] = False

    return profiler_state


# #NHEAD #NGRUM
