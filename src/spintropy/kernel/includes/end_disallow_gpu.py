"""
Reinstates GPU arithmetic setting to the previous state after
the start_disallow_gpu command had been issued.

Translated from end_disallow_gpu.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=end_disallow_gpu.m

"""

from __future__ import annotations


def end_disallow_gpu(spin_system: dict, user_wanted_gpu: bool | None) -> None:
    """Reinstates the GPU arithmetic setting to its previous state
    after start_disallow_gpu had been called.

    Parameters
    ----------
    spin_system : dict
        The Spinach data structure.
    user_wanted_gpu : bool
        The return value from the prior start_disallow_gpu call.
        If True, 'gpu' is added back to the enable list.
    """

    # Check that a disallow command had been called
    if user_wanted_gpu is None:
        raise ValueError('end_disallow_gpu must be preceded by start_disallow_gpu command.')

    # Return GPU policy to its previous state
    if user_wanted_gpu:
        spin_system['sys']['enable'].append('gpu')


# #NHEAD #NGRUM
