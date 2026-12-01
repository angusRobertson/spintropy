"""
Cache management heuristics. Looks after the scratch folder and
prevents it from filling up the disk. Do not call directly.

The function inspects the scratch folder and deletes any files
that are older than the threshold (default is 365 days) speci-
fied in spin_system['tols']['cache_mem'] field.

Translated from cacheman.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cacheman.m

"""

from __future__ import annotations

import os
import time
import shutil
import tempfile

from spintropy import report


def cacheman(spin_system: dict) -> None:
    """Manages the Spinach scratch/cache directory by deleting files
    and directories that are older than the configured threshold.

    Parameters
    ----------
    spin_system : dict
        Spinach data object containing scratch directory location
        in spin_system['sys']['scratch'] and cache memory horizon
        in spin_system['tols']['cache_mem'] (in days).
    """

    # Check consistency
    _grumble(spin_system)

    # Calculate the time horizon (cache_mem is in days)
    cache_mem_days = spin_system['tols']['cache_mem']
    time_horizon = time.time() - cache_mem_days * 86400.0

    # Enforce the ability to write into the scratch directory
    scratch = spin_system['sys']['scratch']
    # DIV: 3d81f0b45c7ae692418cd7
    try:
        handle, test_file = tempfile.mkstemp(suffix='.tmp', dir=scratch)
        with os.fdopen(handle, 'w') as f:
            f.write('test')
        os.remove(test_file)
    except OSError:
        raise ValueError(f'Unable to write into {scratch}')

    # Look into the scratch directory for spinach-specific files
    dir_contents = []
    for entry in os.scandir(scratch):
        if entry.name.startswith('spinach_'):
            dir_contents.append(entry)

    # Check if any files need cleaning
    needs_cleaning = any(entry.stat().st_mtime < time_horizon for entry in dir_contents)
    if needs_cleaning:
        report(spin_system, 'cleaning up disk cache, this can take a few seconds...')

    # Delete anything that is out of date
    n_files_gone = 0
    n_dirs_gone = 0
    for entry in dir_contents:
        if entry.stat().st_mtime < time_horizon:
            if entry.is_dir(follow_symlinks=False):
                try:
                    shutil.rmtree(entry.path)
                    n_dirs_gone += 1
                except OSError:
                    # Fail quietly
                    pass
            else:
                try:
                    os.remove(entry.path)
                    n_files_gone += 1
                except OSError:
                    # Fail quietly
                    pass

    # Report to the user
    if n_files_gone > 0:
        report(spin_system, f'{n_files_gone} out-of-date cache files deleted')
    if n_dirs_gone > 0:
        report(spin_system, f'{n_dirs_gone} out-of-date cache directories deleted')


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for cacheman.

    Parameters
    ----------
    spin_system : dict
        Must contain spin_system['sys']['scratch'] pointing to
        an existing directory.
    """
    import math

    if 'sys' not in spin_system or 'scratch' not in spin_system.get('sys', {}):
        raise ValueError('the spin_system object does not specify scratch location.')
    if not isinstance(spin_system['sys']['scratch'], str) or not spin_system['sys']['scratch']:
        raise ValueError('scratch location must be a character string.')
    if (
        'tols' not in spin_system
        or 'cache_mem' not in spin_system.get('tols', {})
        or not isinstance(spin_system['tols']['cache_mem'], (int, float))
        or not math.isfinite(spin_system['tols']['cache_mem'])
        or spin_system['tols']['cache_mem'] < 0
    ):
        raise ValueError("spin_system['tols']['cache_mem'] must be a finite non-negative real scalar.")
    if not os.path.isdir(spin_system['sys']['scratch']):
        report(spin_system, 'expected scratch directory location:')
        report(spin_system, spin_system['sys']['scratch'])
        raise ValueError('the scratch directory does not appear to exist.')
