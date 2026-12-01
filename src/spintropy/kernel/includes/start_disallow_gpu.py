"""
Forces GPU arithmetic to be turned off even if the user had
requested it in sys.enable setting; restore previous state
using end_disallow_gpu command.

Translated from start_disallow_gpu.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=start_disallow_gpu.m

"""

from __future__ import annotations

from spintropy import report


def start_disallow_gpu(spin_system: dict) -> bool:
    """Disables GPU arithmetic in spin_system and returns the
    previous GPU enable state so it can be restored later by
    end_disallow_gpu.

    Parameters
    ----------
    spin_system : dict
        The Spinach data structure.

    Returns
    -------
    bool
        True if the user had GPU enabled before disallowing,
        False otherwise.
    """

    # Check if GPU is currently enabled
    enable_list = spin_system.get('sys', {}).get('enable', [])
    user_wanted_gpu = 'gpu' in enable_list

    # Report the action
    report(spin_system, 'WARNING: GPU disallowed by programmer request.')

    # Disable GPU if it had been enabled
    if user_wanted_gpu:
        spin_system['sys']['enable'] = [x for x in spin_system['sys']['enable'] if x != 'gpu']

    return user_wanted_gpu


# #NHEAD #NGRUM
