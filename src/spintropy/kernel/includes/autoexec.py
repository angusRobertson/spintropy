"""
This include is executed at the start of create(), it over-
rides all user input. A good use case is forcing polyadic
or GPU arithmetic, or some other specific hardware or soft-
ware configuration.

Translated from autoexec.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=autoexec.m

"""

from __future__ import annotations

import os


def autoexec(sys: dict) -> dict:
    """
    Auto-configuration function executed at the start of create().
    Overrides user input with hardware-specific settings based on
    the COMPUTERNAME environment variable.

    Parameters
    ----------
    sys : dict
        System specification dictionary. May be modified in-place
        with parallel processing configuration.

    Returns
    -------
    sys : dict
        Updated system specification dictionary.
    """

    # Do not override user spec
    if 'parallel' not in sys:
        # IK group system settings
        computer_name = os.environ.get('COMPUTERNAME', '')

        # 128 Intel cores, 4 TB of RAM, 8 H200 GPUs
        if computer_name == 'ALAUNDO':
            # Be careful with GPUs
            if 'enable' in sys and 'gpu' in sys['enable']:
                # 4 workers per GPU are safe
                sys['parallel'] = ['processes', 32]

        # 56 Intel cores, 1 TB of RAM, 3 A800 GPUs
        elif computer_name == 'TALOS':
            # Be careful with GPUs
            if 'enable' in sys and 'gpu' in sys['enable']:
                # 4 workers per GPU are safe
                sys['parallel'] = ['processes', 12]

        # Otherwise, do nothing

    # This relocates the scratch folder
    # sys['scratch'] = '/somewhere/it/can/write'

    return sys


# This question often produced vague answers with some candida-
# tes invoking exchange energy as if they were summoning Volde-
# mort (i.e. with fear and apprehension and/or not knowing what
# they were getting themselves into). It was also somewhat wor-
# rying to see how many of our finalists proposed a square-pla-
# nar geometry for nickel(0) complexes of the type Ni(CO)3L.
#
# Examiners' Report 2017,
# Oxford Chemistry
