"""
Reads GISSMO files and forms Spinach data structures. Syntax:

    sys, inter = gissmo2spinach(filename, subsystem)

Parameters:

    filename   -  character string with the name of
                  the GISSMO XML file

    subsystem  -  which of the coupling matrices to
                  to import

Outputs:

    sys, inter -  Spinach data structures, ready for
                  calling create()

Note: GISSMO only provides chemical shifts, J-couplings, the
      non-selective line width, and the magnet field. You may
      want to add further parameters by editing sys and inter
      data structures manually.

Translated from gissmo2spinach.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=gissmo2spinach.m

"""

from __future__ import annotations


import os
import re
import xml.etree.ElementTree as ET

import numpy as np

from spintropy import fwhm2rlx, spin


def _grumble(filename: str) -> None:
    """Consistency enforcement."""
    if not isinstance(filename, str) or not filename:
        raise ValueError('filename must be a non-empty character string.')
    if not os.path.isfile(filename):
        raise ValueError('the file specified was not found.')


# The real numbers str2double reads, once its thousands separators are gone
_STR2DOUBLE_REAL_RE = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def _index_attribute(text: str) -> int:
    """An index attribute as an int: an integer literal, or real-number text with a positive whole value."""
    try:
        return int(text)
    except ValueError:
        pass

    # Otherwise any real-number text, thousands commas dropped, must have a positive whole value
    plain_text = text.strip().replace(',', '')
    value = float(plain_text) if _STR2DOUBLE_REAL_RE.fullmatch(plain_text) else np.nan
    if not (value >= 1 and value % 1 == 0):
        raise ValueError('Array indices must be positive integers or logical values.')
    return int(value)


def gissmo2spinach(filename: str, subsystem: int = 1) -> tuple[dict, dict]:
    """Import a GISSMO XML file into Spinach data structures.

    Parameters
    ----------
    filename : str
        Path to the GISSMO XML file.
    subsystem : int
        Which coupling matrix (1-based) to import from
        the file. Defaults to 1.

    Returns
    -------
    sys : dict
        Spinach system data structure with isotopes, labels,
        and magnet field.
    inter : dict
        Spinach interaction data structure with chemical shifts,
        J-couplings, and relaxation parameters.
    """

    # Check consistency
    _grumble(filename)

    # Parse the XML
    print('parsing GISSMO xml...')
    tree = ET.parse(filename)
    root = tree.getroot()

    # Set essential flags
    found_magnet = False
    found_lw = False
    found_shifts = False
    found_jc = False

    sys: dict = {}
    inter: dict = {}
    current_subsystem = 1

    # Accumulators for spin labels and chemical shifts, at function scope
    # KEEP: 1fdbd13bcce84d70027812
    labels: dict = {}
    shifts: dict = {}

    # Look inside
    for child in root:
        tag = child.tag.lower()

        # Look for magnetic induction
        if tag == 'field_strength':
            if child.text is None:
                raise ValueError('gissmo2spinach: <field_strength> element has no text content.')
            freq_mhz = float(child.text.strip())
            _, gamma_h, _ = spin('1H')
            sys['magnet'] = 2 * np.pi * 1e6 * freq_mhz / gamma_h
            print('found magnet induction')
            found_magnet = True

        # Look for a coupling matrix
        if tag == 'coupling_matrix' and current_subsystem == subsystem:
            cm = child

            for elem in cm:
                elem_tag = elem.tag.lower()

                # Look for line width
                if elem_tag == 'lw':
                    if elem.text is None:
                        raise ValueError('gissmo2spinach: <lw> element has no text content.')
                    inter['relaxation'] = ['damp']
                    inter['rlx_keep'] = 'labframe'
                    inter['equilibrium'] = 'zero'
                    inter['damp_rate'] = fwhm2rlx(float(elem.text.strip()))
                    print('found line width')
                    found_lw = True

                # Look for the spin list
                if elem_tag == 'spin_names':
                    for spin_elem in elem:
                        if spin_elem.tag.lower() == 'spin':
                            idx = _index_attribute(spin_elem.attrib['index'])
                            lab = spin_elem.attrib['name']
                            labels[idx] = f'Atom {lab}'
                    # Convert to list
                    max_idx = max(labels.keys())
                    sys['labels'] = [labels.get(i, '') for i in range(1, max_idx + 1)]
                    print('found atom labels')

                # Look for the shift list
                if elem_tag == 'chemical_shifts_ppm':
                    for cs_elem in elem:
                        if cs_elem.tag.lower() == 'cs':
                            idx = _index_attribute(cs_elem.attrib['index'])
                            ppm = float(cs_elem.attrib['ppm'])
                            shifts[idx] = ppm
                    # Convert to list
                    max_idx = max(shifts.keys())
                    inter['zeeman'] = {'scalar': [shifts.get(i, 0.0) for i in range(1, max_idx + 1)]}
                    print('found chemical shifts')
                    found_shifts = True

                # Look for the coupling list
                if elem_tag == 'couplings_hz':
                    nspins = len(inter['zeeman']['scalar'])
                    coupling_matrix = [[0.0] * nspins for _ in range(nspins)]
                    for jc_elem in elem:
                        if jc_elem.tag.lower() == 'coupling':
                            source = _index_attribute(jc_elem.attrib['from_index']) - 1
                            destin = _index_attribute(jc_elem.attrib['to_index']) - 1
                            value = float(jc_elem.attrib['value'])
                            coupling_matrix[source][destin] = value
                    inter['coupling'] = {'scalar': coupling_matrix}
                    print('found scalar couplings')
                    found_jc = True

        # Count coupling matrices seen so far
        if tag == 'coupling_matrix':
            # KEEP: 68626dcc8eac6e520a756c
            current_subsystem += 1

    # Make sure the data is in place
    if not (found_magnet and found_lw and found_shifts and found_jc):
        raise ValueError('essential information is missing from the XML file.')

    # Set isotopes to protons
    nspins = len(inter['zeeman']['scalar'])
    sys['isotopes'] = ['1H'] * nspins

    return sys, inter
