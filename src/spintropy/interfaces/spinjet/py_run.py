"""
Runs a python script from /interfaces/spinjet/Xepr_python/
folder of Bruker Xepr installation. Variable inputs and output can be
passed to and from the script. Syntax:

    arg_out = py_run(spin_system, pyscript, arg_in)

Parameters:

    spin_system   - spin_system created by spinach, with
                    spin_system['sys']['root_dir'] defined

    pyscript      - name of the python script to run, in the form
                    of a string without the .py extension

    arg_in        - list containing the inputs to the script

Outputs:

    arg_out       - list of outputs from the script, split at
                    every space character (only if no error
                    exception has occurred - in that case the
                    error message would be returned)

Translated from py_run.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=py_run.m

"""

from __future__ import annotations

import os
import subprocess

from spintropy import int2str, num2str


def py_run(spin_system: dict, pyscript: str, arg_in: list | None = None) -> list[str]:
    """Runs a Python script via subprocess for Bruker Xepr control."""

    # Initialise arg_in if not an input
    if arg_in is None:
        arg_in = []

    # Check consistency
    _grumble(spin_system, pyscript, arg_in)

    # Initialise output as an empty list
    arg_out = []

    # Build the path to the python script
    script_path = os.path.join(spin_system['sys']['root_dir'], 'interfaces', 'spinjet', 'Xepr_python', pyscript + '.py')

    # Build the command
    command_parts = ['python', script_path]

    # Process extra argument list, if needed
    for item in arg_in:
        # Ensure input as characters
        if not isinstance(item, str):
            item = num2str(item)

        # Strip pre-existing surrounding quotes
        if len(item) > 1 and item[0] == '"' and item[-1] == '"':
            item = item[1:-1]

        # Append the command string
        command_parts.append(item)

    # Run Xepr python script with subprocess
    result = subprocess.run(command_parts, capture_output=True, text=True)

    # Detect error exception within python script
    if result.returncode != 0:
        raise RuntimeError(
            'Exception with error code (' + int2str(result.returncode) + ') in '
            f'{pyscript}.py, python script returned with error > '
            f'{result.stderr}{result.stdout}'
        )
    elif result.stdout:
        arg_out = result.stdout.strip().split() or ['']

    return arg_out


def _grumble(spin_system: dict, pyscript: str, arg_in: list) -> None:
    """Input validation for py_run."""
    if (
        not spin_system
        or 'sys' not in spin_system
        or 'root_dir' not in spin_system['sys']
        or not isinstance(spin_system['sys']['root_dir'], str)
    ):
        raise ValueError("spinach root directory must be supplied within spin_system['sys']['root_dir'].")
    if not pyscript or not isinstance(pyscript, str):
        raise ValueError('pyscript must be a non-empty character string.')
    script_path = os.path.join(spin_system['sys']['root_dir'], 'interfaces', 'spinjet', 'Xepr_python', pyscript + '.py')
    if not os.path.isfile(script_path):
        raise ValueError(f'{script_path} does not exist.')
    if not isinstance(arg_in, list):
        raise ValueError(f'arg_in should be a list of all inputs to python script {pyscript}.py.')
