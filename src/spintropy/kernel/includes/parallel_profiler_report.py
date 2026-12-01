"""
An include that writes the report of the profiling infrastructure
around parallel stages. Should be invoked just after a parallel loop
for which parallel_profiler_start was previously called.

Translated from parallel_profiler_report.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=parallel_profiler_report.m

"""

from __future__ import annotations

import os
import time
import pickle

import numpy as np

from spintropy import isworkernode, num2str, report


def parallel_profiler_report(spin_system: dict, profiler_state: dict) -> None:
    """Writes the report of the profiling infrastructure around
    parallel stages.

    Only the wall-clock elapsed time is measured; the worker byte
    counters are not instrumented and read zero. With 'dafuq' in
    sys.enable and a detailed profile requested, the profiler state
    is saved to the scratch directory.

    Parameters
    ----------
    spin_system : dict
        The Spinach data structure.
    profiler_state : dict
        The profiler state dictionary returned by
        parallel_profiler_start.
    """

    # Brief parallel profiler report
    if not isworkernode():
        # DIV: 7d3c0be4a9128f5061cad3
        nbytes = np.zeros(2)
        walltime = time.time() - profiler_state.get('start_time', 0.0)
        profiler_state['nbytes'] = nbytes
        profiler_state['walltime'] = walltime
        report(spin_system, 'worker byte transfer is not instrumented in this port, counters read zero')
        report(spin_system, 'parallel stage run time: ' + num2str(walltime) + ' seconds')

    # Detailed parallel profiler report
    if not isworkernode() and profiler_state.get('detailed', False):
        enable_list = spin_system.get('sys', {}).get('enable', [])
        if 'dafuq' in enable_list:
            # Save the profiler state to the scratch directory
            scratch = spin_system.get('sys', {}).get('scratch', '.')
            timestamp = time.strftime('%Y%m%dT%H%M%S')
            filename = os.path.join(scratch, f'{timestamp}_parallel_profile.pkl')
            with open(filename, 'wb') as f:
                pickle.dump(profiler_state, f)
            report(spin_system, f'dafuq saved as {filename}')


# #NHEAD #NGRUM
