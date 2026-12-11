"""
Reads SpinXML files and forms Spinach data structures. Syntax:

    sys, inter = x2spinach(filename, shielding_refs)

Parameters:

    shielding_refs - when absolute shielding is provided, this
                     list must give absolute shielding of the
                     corresponding nuclei in the reference sub-
                     stance, e.g. [['1H', 31.5], ['13C', 189.7]].
                     This is necessary because Spinach requires
                     chemical shifts rather than shieldings.
                     If chemical shifts are provided, use an
                     empty list.

Outputs:

    sys, inter     - Spinach spin system input structures

WARNING: this function assumes that the SpinXML file has passed
         the validation against the schema, which may be obtain-
         ed from http://spindynamics.org/SpinXML.php

Translated from x2spinach.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=x2spinach.m

"""

from __future__ import annotations

import os
import warnings

import numpy as np

from spintropy import (
    parsexml,
    anas2mat,
    anax2dcm,
    axrh2mat,
    euler2dcm,
    gauss2mhz,
    iselectron,
    isnucleus,
    qter2dcm,
    spsk2mat,
    spin,
)


def x2spinach(filename: str, shielding_refs: list) -> tuple[dict, dict]:
    """Reads SpinXML files and forms Spinach data structures."""

    # Check consistency
    _grumble(filename, shielding_refs)

    # Get the data structures started
    spin_ids = []
    sys: dict = {'isotopes': [], 'labels': []}
    inter: dict = {'coordinates': []}

    # Parse the XML
    xml = parsexml(filename)

    # First pass - discover spins
    for n in range(len(xml['children'])):
        # Look for spin elements
        if xml['children'][n]['name'].lower() == 'spin':
            # Labels and coordinates are optional
            current_spin_label = ''
            xyz: list = []

            # Look for spin attributes
            for k in range(len(xml['children'][n]['attributes'])):
                # Get attribute name and value
                attr_name = xml['children'][n]['attributes'][k]['name'].lower()
                attr_value = xml['children'][n]['attributes'][k]['value']

                # Process attributes
                if attr_name == 'id':
                    # Process spin id number
                    current_spin_id = int(float(attr_value))

                    # Check for zero-base indexing
                    if current_spin_id == 0:
                        raise ValueError('zero-base indexing detected - renumber your spins from 1.')

                elif attr_name == 'isotope':
                    # Process isotope specifications
                    current_spin_isotope = attr_value

                elif attr_name == 'label':
                    # Process text labels
                    current_spin_label = attr_value

            # Look for coordinate information
            for k in range(len(xml['children'][n]['children'])):
                # Parse coordinate information
                if xml['children'][n]['children'][k]['name'].lower() == 'coordinates':
                    # Initialise coordinate array
                    xyz = np.zeros(3)

                    # Process Cartesian vector components
                    for m in range(len(xml['children'][n]['children'][k]['attributes'])):
                        # Get coordinate attribute
                        coord_name = xml['children'][n]['children'][k]['attributes'][m]['name'].lower()
                        coord_value = xml['children'][n]['children'][k]['attributes'][m]['value']

                        if coord_name == 'x':
                            xyz[0] = float(coord_value)
                        elif coord_name == 'y':
                            xyz[1] = float(coord_value)
                        elif coord_name == 'z':
                            xyz[2] = float(coord_value)

            # Form Spinach structures
            spin_ids.append(current_spin_id)
            sys['isotopes'].append(current_spin_isotope)
            sys['labels'].append(current_spin_label)
            inter['coordinates'].append(xyz if len(xyz) > 0 else [])

            # Clear temporary variables
            del current_spin_id, current_spin_isotope

    # Sort arrays by spin index number
    sort_idx = np.argsort(spin_ids)
    spin_ids = [spin_ids[s] for s in sort_idx]
    sys['isotopes'] = [sys['isotopes'][s] for s in sort_idx]
    sys['labels'] = [sys['labels'][s] for s in sort_idx]
    inter['coordinates'] = [inter['coordinates'][s] for s in sort_idx]

    # Check for missing spin ids
    if not np.array_equal(np.ravel(spin_ids), np.arange(1, len(spin_ids) + 1)):
        raise ValueError('spin id numbers must be sequential integers starting from 1.')

    # Get the number of spins
    n_spins = len(sys['isotopes'])

    # Preallocate interaction arrays
    inter['zeeman'] = {
        'matrix': [None] * n_spins,
        'reference': [''] * n_spins,
        'label': [''] * n_spins,
    }
    inter['coupling'] = {
        'matrix': [[None] * n_spins for _ in range(n_spins)],
        'label': [['' for _ in range(n_spins)] for _ in range(n_spins)],
    }
    inter['spinrot'] = {
        'matrix': [None] * n_spins,
        'label': [''] * n_spins,
    }

    # Get the id list started
    interaction_ids = []

    # Second pass - discover interactions
    for n in range(len(xml['children'])):
        # Locate an interaction
        if xml['children'][n]['name'].lower() == 'interaction':
            # Some attributes are optional
            inter_spin_b = None
            inter_label = ''
            inter_reference = ''
            dcm = np.eye(3)

            # Process interaction attributes
            for k in range(len(xml['children'][n]['attributes'])):
                # Get attribute name and value
                attr_name = xml['children'][n]['attributes'][k]['name'].lower()
                attr_value = xml['children'][n]['attributes'][k]['value']

                # Match attributes
                if attr_name == 'kind':
                    # Process interaction type
                    inter_kind = attr_value

                elif attr_name == 'id':
                    # Process interaction id
                    inter_id = int(float(attr_value))

                    # Check for zero-base indexing
                    if inter_id == 0:
                        raise ValueError('zero-base indexing detected - renumber your interactions from 1.')

                elif attr_name == 'spin_a':
                    # Process first spin
                    inter_spin_a = int(float(attr_value))

                elif attr_name == 'spin_b':
                    # Process second spin
                    inter_spin_b = int(float(attr_value))

                elif attr_name == 'units':
                    # Process units
                    inter_units = attr_value

                elif attr_name == 'label':
                    # Process the label
                    inter_label = attr_value

                elif attr_name == 'reference':
                    # Process the reference
                    inter_reference = attr_value

            # No interaction matrix until the specification makes one
            mat_a: np.ndarray | None = None

            # Process interaction specification
            for k in range(len(xml['children'][n]['children'])):
                # Get the child element name
                child_name = xml['children'][n]['children'][k]['name'].lower()
                child_attrs = xml['children'][n]['children'][k]['attributes']

                # Match specification type
                if child_name == 'tensor':
                    # Loop over attributes to get the full tensor
                    for m in range(len(child_attrs)):
                        # Get tensor element name and value
                        tens_name = child_attrs[m]['name'].lower()
                        tens_value = float(child_attrs[m]['value'])

                        # Get the eigenframe matrix
                        if tens_name == 'xx':
                            mat_a = _set_element(mat_a, 0, 0, tens_value)
                        elif tens_name == 'xy':
                            mat_a = _set_element(mat_a, 0, 1, tens_value)
                        elif tens_name == 'xz':
                            mat_a = _set_element(mat_a, 0, 2, tens_value)
                        elif tens_name == 'yx':
                            mat_a = _set_element(mat_a, 1, 0, tens_value)
                        elif tens_name == 'yy':
                            mat_a = _set_element(mat_a, 1, 1, tens_value)
                        elif tens_name == 'yz':
                            mat_a = _set_element(mat_a, 1, 2, tens_value)
                        elif tens_name == 'zx':
                            mat_a = _set_element(mat_a, 2, 0, tens_value)
                        elif tens_name == 'zy':
                            mat_a = _set_element(mat_a, 2, 1, tens_value)
                        elif tens_name == 'zz':
                            mat_a = _set_element(mat_a, 2, 2, tens_value)

                elif child_name == 'scalar':
                    # Loop over attributes
                    for m in range(len(child_attrs)):
                        # Get the scalar value
                        if child_attrs[m]['name'].lower() == 'iso':
                            mat_a = np.eye(3) * float(child_attrs[m]['value'])

                elif child_name == 'eigenvalues':
                    # Loop over attributes to get diagonal elements
                    for m in range(len(child_attrs)):
                        # Get eigenvalue name and value
                        eig_name = child_attrs[m]['name'].lower()
                        eig_value = float(child_attrs[m]['value'])

                        if eig_name == 'xx':
                            mat_a = _set_element(mat_a, 0, 0, eig_value)
                        elif eig_name == 'yy':
                            mat_a = _set_element(mat_a, 1, 1, eig_value)
                        elif eig_name == 'zz':
                            mat_a = _set_element(mat_a, 2, 2, eig_value)

                elif child_name == 'aniso_asymm':
                    # Loop over attributes
                    for m in range(len(child_attrs)):
                        # Extract amplitude parameters
                        param_name = child_attrs[m]['name'].lower()
                        param_value = float(child_attrs[m]['value'])

                        if param_name == 'iso':
                            iso_val = param_value
                        elif param_name == 'aniso':
                            an_val = param_value
                        elif param_name == 'asymm':
                            as_val = param_value

                    # Get the eigenframe matrix
                    mat_a = anas2mat(iso_val, an_val, as_val, 0, 0, 0)

                    # Clear temporary variables
                    del iso_val, an_val, as_val

                elif child_name == 'axiality_rhombicity':
                    # Loop over attributes
                    for m in range(len(child_attrs)):
                        # Extract amplitude parameters
                        param_name = child_attrs[m]['name'].lower()
                        param_value = float(child_attrs[m]['value'])

                        if param_name == 'iso':
                            iso_val = param_value
                        elif param_name == 'ax':
                            ax_val = param_value
                        elif param_name == 'rh':
                            rh_val = param_value

                    # Get the eigenframe matrix
                    mat_a = axrh2mat(iso_val, ax_val, rh_val, 0, 0, 0)

                    # Clear temporary variables
                    del iso_val, ax_val, rh_val

                elif child_name == 'span_skew':
                    # Loop over attributes
                    for m in range(len(child_attrs)):
                        # Extract amplitude parameters
                        param_name = child_attrs[m]['name'].lower()
                        param_value = float(child_attrs[m]['value'])

                        if param_name == 'iso':
                            iso_val = param_value
                        elif param_name == 'span':
                            sp_val = param_value
                        elif param_name == 'skew':
                            sk_val = param_value

                    # Get the eigenframe matrix
                    mat_a = spsk2mat(iso_val, sp_val, sk_val, 0, 0, 0)

                    # Clear temporary variables
                    del iso_val, sp_val, sk_val

                elif child_name == 'orientation':
                    # Get the orientation children
                    orient_children = xml['children'][n]['children'][k]['children']

                    # Process rotation specifications
                    for m in range(len(orient_children)):
                        # Get rotation type
                        rot_name = orient_children[m]['name'].lower()
                        rot_attrs = orient_children[m]['attributes']

                        # Match specification type
                        if rot_name == 'euler_angles':
                            # Loop over attributes
                            for h in range(len(rot_attrs)):
                                # Extract Euler angles
                                euler_name = rot_attrs[h]['name'].lower()
                                euler_value = float(rot_attrs[h]['value'])

                                if euler_name == 'alpha':
                                    alp = euler_value
                                elif euler_name == 'beta':
                                    bet = euler_value
                                elif euler_name == 'gamma':
                                    gam = euler_value

                            # Get the DCM
                            dcm = euler2dcm(alp, bet, gam)

                            # Clear temporary variables
                            del alp, bet, gam

                        elif rot_name == 'quaternion':
                            # The quaternion has only the components the record gives
                            quat: dict[str, float] = {}

                            # Loop over attributes
                            for h in range(len(rot_attrs)):
                                # Extract the quaternion
                                quat_name = rot_attrs[h]['name'].lower()
                                quat_value = float(rot_attrs[h]['value'])

                                if quat_name == 're':
                                    quat['u'] = quat_value
                                elif quat_name == 'i':
                                    quat['i'] = quat_value
                                elif quat_name == 'j':
                                    quat['j'] = quat_value
                                elif quat_name == 'k':
                                    quat['k'] = quat_value

                            # Get the DCM
                            dcm = qter2dcm(quat)

                        elif rot_name == 'dcm':
                            # Initialise DCM
                            dcm = np.eye(3)

                            # Loop over attributes
                            for h in range(len(rot_attrs)):
                                # Extract the DCM elements
                                dcm_name = rot_attrs[h]['name'].lower()
                                dcm_value = float(rot_attrs[h]['value'])

                                if dcm_name == 'xx':
                                    dcm[0, 0] = dcm_value
                                elif dcm_name == 'xy':
                                    dcm[0, 1] = dcm_value
                                elif dcm_name == 'xz':
                                    dcm[0, 2] = dcm_value
                                elif dcm_name == 'yx':
                                    dcm[1, 0] = dcm_value
                                elif dcm_name == 'yy':
                                    dcm[1, 1] = dcm_value
                                elif dcm_name == 'yz':
                                    dcm[1, 2] = dcm_value
                                elif dcm_name == 'zx':
                                    dcm[2, 0] = dcm_value
                                elif dcm_name == 'zy':
                                    dcm[2, 1] = dcm_value
                                elif dcm_name == 'zz':
                                    dcm[2, 2] = dcm_value

                        elif rot_name == 'angle_axis':
                            # Process angle-axis specification
                            aa_children = orient_children[m]['children']
                            for h in range(len(aa_children)):
                                # Get child name
                                aa_name = aa_children[h]['name'].lower()
                                aa_attrs = aa_children[h]['attributes']

                                # Match children
                                if aa_name == 'angle':
                                    # Loop over attributes
                                    for j in range(len(aa_attrs)):
                                        # Get the phi angle
                                        if aa_attrs[j]['name'].lower() == 'phi':
                                            phi = float(aa_attrs[j]['value'])

                                elif aa_name == 'axis':
                                    # Loop over attributes
                                    for j in range(len(aa_attrs)):
                                        # Get the rotation axis
                                        axis_name = aa_attrs[j]['name'].lower()
                                        axis_value = float(aa_attrs[j]['value'])

                                        if axis_name == 'x':
                                            rx = axis_value
                                        elif axis_name == 'y':
                                            ry = axis_value
                                        elif axis_name == 'z':
                                            rz = axis_value

                            # Get the DCM
                            dcm = anax2dcm(np.array([rx, ry, rz]), phi)

                            # Clear temporary variables
                            del rx, ry, rz, phi

            # Check the DCM
            if np.linalg.norm(dcm.T @ dcm - np.eye(3), 'fro') > 1e-2:
                raise ValueError('the DCM specified is not an orthogonal matrix.')
            if abs(np.linalg.det(dcm) - 1) > 1e-2:
                raise ValueError('the DCM specified has a non-unit determinant.')

            # A record that never made a tensor cannot rotate one
            if mat_a is None:
                raise NameError("Unrecognized function or variable 'A'.")

            # Rotate the tensor, a 1x1 matrix multiplying as a scalar does
            if mat_a.shape == (1, 1):
                mat_a = mat_a[0, 0] * (dcm @ dcm.T)
            else:
                mat_a = dcm @ mat_a @ dcm.T

            # The file numbers spins from one; convert the numbers to indices
            spin_a_idx = inter_spin_a - 1
            spin_b_idx = (inter_spin_b - 1) if inter_spin_b is not None else None

            # Classify the first particle
            spin_a_electron = iselectron(sys['isotopes'][spin_a_idx])
            spin_a_nucleus = isnucleus(sys['isotopes'][spin_a_idx])

            # Classify the second particle if present
            if spin_b_idx is not None:
                spin_b_electron = iselectron(sys['isotopes'][spin_b_idx])
                spin_b_nucleus = isnucleus(sys['isotopes'][spin_b_idx])
            else:
                spin_b_electron = False
                spin_b_nucleus = False

            # Process interaction type
            if inter_kind == 'hfc':
                # Make sure hyperfine coupling joins an electron and a nucleus
                if not ((spin_a_electron and spin_b_nucleus) or (spin_a_nucleus and spin_b_electron)):
                    raise ValueError('hyperfine coupling must connect one electron and one nucleus.')

                # Make sure coordinates are not specified for both spins
                if len(inter['coordinates'][spin_a_idx]) > 0 and len(inter['coordinates'][spin_b_idx]) > 0:
                    warnings.warn(
                        'both particles have coordinates, you might be counting the hyperfine coupling twice.'
                    )

                # Make sure spins are different
                if inter_spin_a == inter_spin_b:
                    raise ValueError('hyperfine coupling specified between a spin and itself.')

                # Start with zero if previously empty
                if inter['coupling']['matrix'][spin_a_idx][spin_b_idx] is None:
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] = np.zeros((3, 3))

                # Assign hyperfine coupling
                if inter_units == 'Hz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += mat_a
                elif inter_units == 'kHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e3 * mat_a
                elif inter_units == 'MHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e6 * mat_a
                elif inter_units == 'GHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e9 * mat_a
                elif inter_units == 'gauss':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e6 * gauss2mhz(mat_a)
                else:
                    raise ValueError('unknown hyperfine coupling units.')

                # Assign label
                inter['coupling']['label'][spin_a_idx][spin_b_idx] = inter_label

            elif inter_kind == 'shielding':
                # Only accept ppm
                if inter_units != 'ppm':
                    raise ValueError('unknown chemical shielding units.')

                # Make sure this is a nuclear Zeeman interaction
                if not spin_a_nucleus:
                    raise ValueError('chemical shielding specified for something that is not a nucleus.')

                # Catch double spec
                if inter['zeeman']['matrix'][spin_a_idx] is not None:
                    raise ValueError('chemical shielding specified twice.')

                # Catch non-empty B spin
                if inter_spin_b is not None:
                    raise ValueError('B spin specified for a Zeeman interaction.')

                # Translate shielding into shift
                isotope = sys['isotopes'][spin_a_idx]
                ref_found = False
                for ref in shielding_refs:
                    if isotope == ref[0]:
                        mat_a = np.eye(3) * ref[1] - mat_a
                        ref_found = True

                # Catch a missing shielding reference
                if not ref_found:
                    raise ValueError('no shielding reference supplied for ' + isotope + '.')

                # Assign chemical shift
                inter['zeeman']['matrix'][spin_a_idx] = mat_a

                # Assign label
                inter['zeeman']['label'][spin_a_idx] = inter_label

                # Assign reference
                inter['zeeman']['reference'][spin_a_idx] = inter_reference

            elif inter_kind == 'shift':
                # Only accept ppm
                if inter_units != 'ppm':
                    raise ValueError('unknown chemical shift units.')

                # Make sure this is a nuclear Zeeman interaction
                if not spin_a_nucleus:
                    raise ValueError('chemical shift specified for something that is not a nucleus.')

                # Catch double spec
                if inter['zeeman']['matrix'][spin_a_idx] is not None:
                    raise ValueError('chemical shift specified twice.')

                # Catch non-empty B spin
                if inter_spin_b is not None:
                    raise ValueError('B spin specified for a Zeeman interaction.')

                # Assign chemical shift
                inter['zeeman']['matrix'][spin_a_idx] = mat_a

                # Assign label
                inter['zeeman']['label'][spin_a_idx] = inter_label

                # Assign reference
                inter['zeeman']['reference'][spin_a_idx] = inter_reference

            elif inter_kind == 'dipolar':
                # Make sure coordinates are not specified for both spins
                if len(inter['coordinates'][spin_a_idx]) > 0 and len(inter['coordinates'][spin_b_idx]) > 0:
                    warnings.warn('both particles have coordinates, you might be counting the dipolar coupling twice.')

                # Make sure spins are different
                if inter_spin_a == inter_spin_b:
                    raise ValueError('dipolar coupling specified between a spin and itself.')

                # Make sure the matrix is traceless
                if abs(np.trace(mat_a)) > 1e-2:
                    raise ValueError('coupling declared to be dipolar is not traceless.')

                # Start with zero if previously empty
                if inter['coupling']['matrix'][spin_a_idx][spin_b_idx] is None:
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] = np.zeros((3, 3))

                # Assign the dipolar coupling
                if inter_units == 'Hz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += mat_a
                elif inter_units == 'kHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e3 * mat_a
                elif inter_units == 'MHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e6 * mat_a
                elif inter_units == 'GHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e9 * mat_a
                else:
                    raise ValueError('unknown dipolar coupling units.')

                # Assign label
                inter['coupling']['label'][spin_a_idx][spin_b_idx] = inter_label

            elif inter_kind == 'quadrupolar':
                # Make sure this is a nuclear quadrupolar interaction
                if not spin_a_nucleus:
                    raise ValueError('quadrupolar interaction specified for something that is not a nucleus.')

                # Make sure the spin is big enough
                mult, _, _ = spin(sys['isotopes'][spin_a_idx])
                if mult < 3:
                    raise ValueError('quadratic coupling specified for a spin-1/2 particle.')

                # Catch double spec
                if inter['coupling']['matrix'][spin_a_idx][spin_a_idx] is not None:
                    raise ValueError('quadrupolar interaction specified twice.')

                # Catch non-empty B spin
                if inter_spin_b is not None:
                    raise ValueError('B spin specified for a quadrupolar coupling.')

                # Make sure the matrix is traceless
                if abs(np.trace(mat_a)) > 1e-2:
                    raise ValueError('coupling declared to be quadrupolar is not traceless.')

                # Assign the quadrupolar coupling
                if inter_units == 'Hz':
                    inter['coupling']['matrix'][spin_a_idx][spin_a_idx] = mat_a
                elif inter_units == 'kHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_a_idx] = 1e3 * mat_a
                elif inter_units == 'MHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_a_idx] = 1e6 * mat_a
                elif inter_units == 'GHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_a_idx] = 1e9 * mat_a
                else:
                    raise ValueError('unknown quadrupolar coupling units.')

                # Assign label
                inter['coupling']['label'][spin_a_idx][spin_a_idx] = inter_label

            elif inter_kind == 'jcoupling':
                # Make sure J-coupling joins two nuclei
                if (not spin_a_nucleus) or (not spin_b_nucleus):
                    raise ValueError('J-coupling must connect two nuclei.')

                # Make sure spins are different
                if inter_spin_a == inter_spin_b:
                    raise ValueError('J-coupling specified between a spin and itself.')

                # Start with zero if previously empty
                if inter['coupling']['matrix'][spin_a_idx][spin_b_idx] is None:
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] = np.zeros((3, 3))

                # Assign the J-coupling
                if inter_units == 'Hz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += mat_a
                else:
                    raise ValueError('unknown J-coupling units.')

                # Assign label
                inter['coupling']['label'][spin_a_idx][spin_b_idx] = inter_label

            elif inter_kind == 'gtensor':
                # Make sure the particle is an electron
                if not spin_a_electron:
                    raise ValueError('g-tensor specified for something that is not an electron.')

                # Catch double spec
                if inter['zeeman']['matrix'][spin_a_idx] is not None:
                    raise ValueError('g-tensor specified twice.')

                # Catch non-empty B spin
                if inter_spin_b is not None:
                    raise ValueError('B spin specified for a Zeeman interaction.')

                # Assign the g-tensor
                if inter_units == 'bohr':
                    inter['zeeman']['matrix'][spin_a_idx] = mat_a
                else:
                    raise ValueError('unknown g-tensor units.')

                # Assign label
                inter['zeeman']['label'][spin_a_idx] = inter_label

            elif inter_kind == 'zfs':
                # Make sure the particle is an electron
                if not spin_a_electron:
                    raise ValueError('ZFS specified for something that is not an electron.')

                # Make sure the spin is big enough
                mult, _, _ = spin(sys['isotopes'][spin_a_idx])
                if mult < 3:
                    raise ValueError('quadratic coupling specified for a spin-1/2 particle.')

                # Catch double spec
                if inter['coupling']['matrix'][spin_a_idx][spin_a_idx] is not None:
                    raise ValueError('ZFS specified twice.')

                # Catch non-empty B spin
                if inter_spin_b is not None:
                    raise ValueError('B spin specified for a zero-field splitting.')

                # Make sure the matrix is traceless
                if abs(np.trace(mat_a)) > 1e-2:
                    raise ValueError('coupling declared to be ZFS is not traceless.')

                # Assign ZFS
                if inter_units == 'Hz':
                    inter['coupling']['matrix'][spin_a_idx][spin_a_idx] = mat_a
                elif inter_units == 'kHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_a_idx] = 1e3 * mat_a
                elif inter_units == 'MHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_a_idx] = 1e6 * mat_a
                elif inter_units == 'GHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_a_idx] = 1e9 * mat_a
                else:
                    raise ValueError('unknown ZFS units.')

                # Assign label
                inter['coupling']['label'][spin_a_idx][spin_a_idx] = inter_label

            elif inter_kind == 'exchange':
                # Make sure both particles are electrons
                if (not spin_a_electron) or (not spin_b_electron):
                    raise ValueError('exchange coupling specified for something that is not an electron.')

                # Make sure spins are different
                if inter_spin_a == inter_spin_b:
                    raise ValueError('exchange coupling specified between a spin and itself.')

                # Start with zero if previously empty
                if inter['coupling']['matrix'][spin_a_idx][spin_b_idx] is None:
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] = np.zeros((3, 3))

                # Assign the exchange coupling
                if inter_units == 'Hz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += mat_a
                elif inter_units == 'kHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e3 * mat_a
                elif inter_units == 'MHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e6 * mat_a
                elif inter_units == 'GHz':
                    inter['coupling']['matrix'][spin_a_idx][spin_b_idx] += 1e9 * mat_a
                else:
                    raise ValueError('unknown exchange coupling units.')

                # Assign label
                inter['coupling']['label'][spin_a_idx][spin_b_idx] = inter_label

            elif inter_kind == 'spinrotation':
                # Make sure this is a nuclear spin-rotation interaction
                if not spin_a_nucleus:
                    raise ValueError('spin-rotation tensor specified for something that is not a nucleus.')

                # Catch double spec
                if inter['spinrot']['matrix'][spin_a_idx] is not None:
                    raise ValueError('spin-rotation tensor specified twice.')

                # Catch non-empty B spin
                if inter_spin_b is not None:
                    raise ValueError('B spin specified for a spin-rotation coupling.')

                # Assign the spin-rotation tensor
                if inter_units == 'Hz':
                    inter['spinrot']['matrix'][spin_a_idx] = mat_a
                elif inter_units == 'kHz':
                    inter['spinrot']['matrix'][spin_a_idx] = 1e3 * mat_a
                elif inter_units == 'MHz':
                    inter['spinrot']['matrix'][spin_a_idx] = 1e6 * mat_a
                elif inter_units == 'GHz':
                    inter['spinrot']['matrix'][spin_a_idx] = 1e9 * mat_a
                else:
                    raise ValueError('unknown spin-rotation tensor units.')

            else:
                # Complain and bomb out
                raise ValueError('unrecognized spin interaction.')

            # Add the id to the list
            interaction_ids.append(inter_id)

            # Clear temporary variables
            del inter_kind, inter_id, inter_units, inter_spin_a

        # Check for missing interaction ids
        if len(interaction_ids) > 0:
            sorted_ids = sorted(interaction_ids)
            diffs = np.diff(sorted_ids)
            if len(diffs) > 1 and np.linalg.norm(np.diff(diffs)) > 1e-6:
                warnings.warn('interaction id numbers are not sequential integers.')

    return sys, inter


def _set_element(mat_a: np.ndarray | None, row: int, col: int, value: float) -> np.ndarray:
    """Assign one element, creating the matrix or growing it and padding it with zeros.

    Parameters
    ----------
    mat_a : ndarray or None
        The matrix so far, None when there is none yet.

    row, col : int
        Zero-based position of the element.

    value : float
        The value to assign.

    Returns
    -------
    mat_a : ndarray
        The matrix holding the element, at least as large as the position needs.
    """

    # Pad to the size this element needs
    old_shape = (0, 0) if mat_a is None else mat_a.shape
    grown = np.zeros((max(old_shape[0], row + 1), max(old_shape[1], col + 1)))
    if mat_a is not None:
        grown[: old_shape[0], : old_shape[1]] = mat_a

    # Assign the element
    grown[row, col] = value

    return grown


def _grumble(filename: str, shielding_refs: list) -> None:
    """Input validation for x2spinach."""
    if not os.path.isfile(filename):
        raise ValueError('the specified file was not found.')
    if not isinstance(shielding_refs, list):
        raise ValueError('shielding_refs must be a list.')
    for n in range(len(shielding_refs)):
        if not isinstance(shielding_refs[n], (list, tuple)):
            raise ValueError('elements of shielding_refs must be lists.')
        if len(shielding_refs[n]) != 2:
            raise ValueError('elements of shielding_refs must have exactly two sub-elements each.')
        if not isinstance(shielding_refs[n][0], str):
            raise ValueError('the first part of each element of shielding_refs must be a character string.')
        # DIV: f7d6320f6dac63b5fd2cb0
        if not isinstance(shielding_refs[n][1], (int, float)):
            raise ValueError('the second part of each element of shielding_refs must be a number.')
    # DIV: c770280d68e83d71c26f3c
    isotope_list = [ref[0] for ref in shielding_refs]
    if len(set(isotope_list)) < len(isotope_list):
        raise ValueError('shielding_refs contains a duplicate isotope entry.')
