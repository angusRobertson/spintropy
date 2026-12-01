"""
Interface to the Bruker SpinJet AWG, calling a library
of Python scripts that interface with the Bruker Xepr API. Syntax:

    data = awg_interface(spin_system, awg_cmd, cmd_input)

Parameters:

    spin_system     - should contain spinach root directory
                      in spin_system['sys']['root_dir']

    awg_cmd         - switch between available commands:
                            'reset_pspel'
                            'compile_pspel_shp'
                            'compile_pspel_def'
                            'compile_pspel_exp'
                            'modify_pspel_defs'
                            'acquire_data'

    cmd_input       - list of inputs to be passed to python
                      scripts

Outputs:

    data['X']       - abscissa values from the acquired signal

    data['rY']      - real ordinate values from the acquired signal

    data['iY']      - imaginary ordinate values from the acquired
                      signal

Translated from awg_interface.m

MATLAB implementation author(s):

    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=awg_interface.m

"""

from __future__ import annotations

import os
import numpy as np

from spintropy import num2str, py_run, report


def awg_interface(spin_system: dict, awg_cmd: str, cmd_input: list | None = None) -> dict | None:
    """Interface to the Bruker SpinJet AWG."""

    # Bootstrap cmd_input if not supplied
    if cmd_input is None:
        cmd_input = []

    # Check consistency
    _grumble(spin_system, awg_cmd, cmd_input)

    # Initialise data structure
    data = None

    # Switch between defined routines
    if awg_cmd == 'reset_pspel':
        # Reset pulse-spel by connecting with Xepr
        py_run(spin_system, 'Xepr_resetexpt')

        # Instruct user to hide then show the PulseSPEL window (Bruker bug)
        report(spin_system, '<<user: 1) button press hide PulseSPEL window>>')
        report(spin_system, '<<user: 2) button press show PulseSPEL window>>')
        report(spin_system, '...pausing... keypress to continue (or "ctrl+c" to end simulation)...')
        input()

    elif awg_cmd == 'compile_pspel_shp':
        # Compile the shape file defined in cmd_input
        py_run(spin_system, 'Xepr_plsspel_shpfile', cmd_input)

    elif awg_cmd == 'compile_pspel_def':
        # Compile the definitions file defined in cmd_input
        py_run(spin_system, 'Xepr_plsspel_deffile', cmd_input)

    elif awg_cmd == 'compile_pspel_exp':
        # Compile the experiment file defined in cmd_input
        py_run(spin_system, 'Xepr_plsspel_expfile', cmd_input)

    elif awg_cmd == 'modify_pspel_defs':
        # Run command to modify definitions in definitions file
        py_run(spin_system, 'Xepr_plsspel_moddefs', cmd_input)

    elif awg_cmd == 'acquire_data':
        # Acquire data from spectrometer
        py_run(spin_system, 'Xepr_getdata', cmd_input)

        # Match the numeric-to-string conversion that py_run applies internally
        prefix = cmd_input[2] if isinstance(cmd_input[2], str) else num2str(cmd_input[2])

        # Save x axis, imaginary, and real parts of the signal
        data = {}
        data['X'] = np.loadtxt(prefix + '_X.txt')
        data['rY'] = np.loadtxt(prefix + '_rY.txt')
        data['iY'] = np.loadtxt(prefix + '_iY.txt')

        # Delete temporary files of results
        os.remove(prefix + '_X.txt')
        os.remove(prefix + '_rY.txt')
        os.remove(prefix + '_iY.txt')

    return data


def _grumble(spin_system: dict, awg_cmd: str, cmd_input: list) -> None:
    """Input validation for awg_interface."""
    if 'sys' not in spin_system or 'root_dir' not in spin_system['sys']:
        raise ValueError("spin_system['sys']['root_dir'] must be supplied.")
    if not os.path.isdir(spin_system['sys']['root_dir']):
        raise ValueError("spin_system['sys']['root_dir'] should be a path to a directory.")
    valid_cmds = {
        'reset_pspel',
        'compile_pspel_shp',
        'compile_pspel_def',
        'compile_pspel_exp',
        'modify_pspel_defs',
        'acquire_data',
    }
    if not isinstance(awg_cmd, str) or awg_cmd not in valid_cmds:
        raise ValueError('unknown awg_cmd command.')
    if not isinstance(cmd_input, list):
        raise ValueError('cmd_input should be supplied as a list of python script inputs.')
    if awg_cmd == 'acquire_data' and len(cmd_input) != 3:
        raise ValueError('cmd_input should contain 3 strings when acquire_data is used.')
    if awg_cmd == 'modify_pspel_defs' and (len(cmd_input) < 2 or len(cmd_input) % 2 != 0):
        raise ValueError('must provide input list of even number of elements to modify definitions.')
    if awg_cmd == 'compile_pspel_exp' and len(cmd_input) != 1:
        raise ValueError('exp_file should be supplied in cmd_input.')
    if awg_cmd == 'compile_pspel_def' and len(cmd_input) != 1:
        raise ValueError('def_file should be supplied in cmd_input.')
    if awg_cmd == 'compile_pspel_shp' and len(cmd_input) != 1:
        raise ValueError('shp_file should be supplied in cmd_input.')
    elif awg_cmd == 'compile_pspel_shp':
        file_size = os.path.getsize(cmd_input[0])
        if file_size >= 262144:
            raise ValueError(f'shape file too large on disk ({file_size} bytes) - maximum 262144 bytes.')
