"""
Merges multiple sys and inter structures into one. Useful for
setting up chemical kinetics simulations where the molecules
come from different DFT calculations. Syntax:

    sys, inter = merge_inp(sys_parts, inter_parts)

Parameters:

    sys_parts   - a list of sys dicts to be merged

    inter_parts - a list of inter dicts to be merged

Outputs:

    sys         - resulting sys dict

    inter       - resulting inter dict

Note: extensive fields are concatenated with spin and chemical
      subsystem indices offset as appropriate; non-extensive
      fields (magnet, temperature, relaxation settings, etc.)
      must be identical in all subsystems that supply them, and
      any difference is treated as an error. Nested groups
      (zeeman, coupling, giant, suscept, chem) and every field
      must be present in all subsystems or in none. An error is
      thrown for unhandled subfields. Coordinates and suscepti-
      bility centres from all subsystems are assumed to refer
      to one common frame of reference; spin index lists are
      returned as row vectors.

Translated from merge_inp.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.acharya@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=merge_inp.m

"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps


def merge_inp(
    sys_parts: list[dict],
    inter_parts: list[dict],
) -> tuple[dict, dict]:
    """Merges multiple sys and inter dicts into one.

    Parameters
    ----------
    sys_parts : list of dict
        List of sys dictionaries to merge.
    inter_parts : list of dict
        List of inter dictionaries to merge.

    Returns
    -------
    tuple of (dict, dict)
        Merged (sys, inter) dictionaries.
    """

    # Check consistency
    _grumble(sys_parts, inter_parts)

    # Work on deep copies to avoid mutating input
    sys_parts = [copy.deepcopy(s) for s in sys_parts]
    inter_parts = [copy.deepcopy(i) for i in inter_parts]

    # Count the spins in each subsystem
    part_sizes = [len(s['isotopes']) for s in sys_parts]

    # Create structure stubs
    sys: dict = {}
    inter: dict = {}

    # Fields containing common values that must be equal
    sys_common = ['magnet', 'output', 'scratch', 'enable', 'disable', 'tols', 'parallel', 'parprops']
    for field_name in sys_common:
        sys, sys_parts = _merge_like_magnet(sys, sys_parts, field_name)

    # Fields containing lists
    sys, sys_parts = _merge_like_isotopes(sys, sys_parts, 'isotopes')
    sys, sys_parts = _merge_like_isotopes(sys, sys_parts, 'labels')

    # Fields containing common values that must be equal
    inter_common = [
        'relaxation',
        'rlx_keep',
        'rlx_dfs',
        'equilibrium',
        'temperature',
        'damp_rate',
        'srfk_tau_c',
        'nz_shift',
        'nz_onshell',
        'weiz_r1e',
        'weiz_r2e',
        'weiz_r1n',
        'weiz_r2n',
        'nott_r1e',
        'nott_r2e',
        'nott_r1n',
        'nott_r2n',
        'pbc',
    ]
    for field_name in inter_common:
        inter, inter_parts = _merge_like_magnet(inter, inter_parts, field_name)

    # Fields that are per chemical species when a species split is present
    if _group_check(inter_parts, 'chem') and all('parts' in x['chem'] for x in inter_parts):
        inter, inter_parts = _merge_like_isotopes(inter, inter_parts, 'tau_c')
        inter, inter_parts = _merge_like_isotopes(inter, inter_parts, 'order_matrix')
    else:
        inter, inter_parts = _merge_like_magnet(inter, inter_parts, 'tau_c')
        inter, inter_parts = _merge_like_magnet(inter, inter_parts, 'order_matrix')

    # Fields containing lists of coordinates
    inter, inter_parts = _merge_like_coords(inter, inter_parts, 'coordinates')

    # Fields containing per-spin relaxation rates
    for field_name in ['r1_rates', 'r2_rates', 'lind_r1_rates', 'lind_r2_rates']:
        inter, inter_parts = _merge_like_rates(inter, inter_parts, field_name)

    # Fields containing square arrays over spin pairs
    for field_name in ['srfk_mdepth', 'weiz_r1d', 'weiz_r2d']:
        inter, inter_parts = _merge_like_couplings(inter, inter_parts, field_name)

    # Fields containing spin index vectors
    inter, inter_parts = _merge_like_sources(inter, inter_parts, 'srsk_sources', part_sizes)

    # Fields containing lists of spin index vectors
    inter, inter_parts = _merge_like_parts(inter, inter_parts, 'ignore', part_sizes)

    # Zeeman interaction specifications
    if _group_check(inter_parts, 'zeeman'):
        zeeman_parts = _strip(inter_parts, 'zeeman')
        zeeman: dict = {}
        zeeman, zeeman_parts = _merge_like_isotopes(zeeman, zeeman_parts, 'matrix')
        zeeman, zeeman_parts = _merge_like_isotopes(zeeman, zeeman_parts, 'scalar')
        zeeman, zeeman_parts = _merge_like_isotopes(zeeman, zeeman_parts, 'eigs')
        zeeman, zeeman_parts = _merge_like_isotopes(zeeman, zeeman_parts, 'euler')
        _group_gate(zeeman_parts, 'zeeman')
        inter['zeeman'] = zeeman
        for n in range(len(inter_parts)):
            del inter_parts[n]['zeeman']

    # Coupling specifications
    if _group_check(inter_parts, 'coupling'):
        coupling_parts = _strip(inter_parts, 'coupling')
        coupling: dict = {}
        coupling, coupling_parts = _merge_like_couplings(coupling, coupling_parts, 'matrix')
        coupling, coupling_parts = _merge_like_couplings(coupling, coupling_parts, 'scalar')
        coupling, coupling_parts = _merge_like_couplings(coupling, coupling_parts, 'eigs')
        coupling, coupling_parts = _merge_like_couplings(coupling, coupling_parts, 'euler')
        _group_gate(coupling_parts, 'coupling')
        inter['coupling'] = coupling
        for n in range(len(inter_parts)):
            del inter_parts[n]['coupling']

    # Giant spin interaction specifications
    if _group_check(inter_parts, 'giant'):
        giant_parts = _strip(inter_parts, 'giant')
        giant: dict = {}
        giant, giant_parts = _merge_like_isotopes(giant, giant_parts, 'coeff')
        giant, giant_parts = _merge_like_isotopes(giant, giant_parts, 'euler')
        _group_gate(giant_parts, 'giant')
        inter['giant'] = giant
        for n in range(len(inter_parts)):
            del inter_parts[n]['giant']

    # Magnetic susceptibility centre specifications
    if _group_check(inter_parts, 'suscept'):
        suscept_parts = _strip(inter_parts, 'suscept')
        suscept: dict = {}
        suscept, suscept_parts = _merge_like_isotopes(suscept, suscept_parts, 'chi')
        suscept, suscept_parts = _merge_like_isotopes(suscept, suscept_parts, 'xyz')
        _group_gate(suscept_parts, 'suscept')
        inter['suscept'] = suscept
        for n in range(len(inter_parts)):
            del inter_parts[n]['suscept']

    # Chemical process specifications
    if _group_check(inter_parts, 'chem'):
        chem_parts = _strip(inter_parts, 'chem')
        chem: dict = {}
        chem, chem_parts = _merge_like_parts(chem, chem_parts, 'parts', part_sizes)
        chem, chem_parts = _merge_like_couplings(chem, chem_parts, 'rates')
        chem, chem_parts = _merge_like_isotopes(chem, chem_parts, 'concs')
        chem, chem_parts = _merge_like_couplings(chem, chem_parts, 'flux_rate')
        chem, chem_parts = _merge_like_magnet(chem, chem_parts, 'flux_type')
        chem, chem_parts = _merge_like_magnet(chem, chem_parts, 'rp_theory')
        chem, chem_parts = _merge_like_sources(chem, chem_parts, 'rp_electrons', part_sizes)
        chem, chem_parts = _merge_like_magnet(chem, chem_parts, 'rp_rates')
        _group_gate(chem_parts, 'chem')
        inter['chem'] = chem
        for n in range(len(inter_parts)):
            del inter_parts[n]['chem']

    # Catch unhandled subfields
    for n in range(len(sys_parts)):
        if sys_parts[n]:
            raise ValueError('unhandled subfield in sys.')
    for n in range(len(inter_parts)):
        if inter_parts[n]:
            raise ValueError('unhandled subfield in inter.')

    return sys, inter


def _group_check(parts_array: list[dict], group_name: str) -> bool:
    """Check that a nested group is present in all subsystems or none."""

    present = [group_name in x for x in parts_array]
    if any(present) and not all(present):
        raise ValueError(f'{group_name} specification must be present in all subsystems or none.')

    return all(present)


def _group_gate(group_parts: list[dict], group_name: str) -> None:
    """Catch unhandled subfields inside a nested group."""

    for n in range(len(group_parts)):
        if group_parts[n]:
            raise ValueError(f'unhandled subfield in inter.{group_name}.')


def _strip(parts_array: list[dict], field_name: str) -> list[dict]:
    """Strip a common field from a list of dicts."""
    return [dict(x[field_name]) for x in parts_array]


def _isequal(first: Any, second: Any) -> bool:
    """Equality of two values of the container types a sys/inter field can hold."""

    # DIV: 9fb266155898eedd48f5d4

    # Arrays compare by shape and content
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        first_array = np.asarray(first)
        second_array = np.asarray(second)
        return first_array.shape == second_array.shape and bool(np.array_equal(first_array, second_array))

    # Lists compare element by element
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(_isequal(a, b) for a, b in zip(first, second))

    # Dicts compare by key set and by value
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(_isequal(first[k], second[k]) for k in first)

    return bool(first == second)


def _seq(value: Any) -> Any:
    """Copy a list-valued field, leaving anything else alone."""
    return list(value) if isinstance(value, list) else value


def _flat(value: Any) -> Any:
    """A copy of a list-valued field, or anything else flattened in column-major order."""
    return list(value) if isinstance(value, list) else np.asarray(value).reshape(-1, order='F')


def _concat(first: Any, second: Any) -> Any:
    """Concatenation of two merged field values: lists as lists, anything else as flat arrays."""

    # DIV: 57d6c598162ded68ca1b85

    # Lists concatenate as lists
    if isinstance(first, list) or isinstance(second, list):
        return list(first) + list(second)

    # Numeric arrays concatenate as flattened arrays
    return np.concatenate([np.atleast_1d(np.asarray(first)).reshape(-1), np.atleast_1d(np.asarray(second)).reshape(-1)])


def _offsets(part_sizes: list[int]) -> np.ndarray:
    """Cumulative spin counts preceding each subsystem."""
    return np.cumsum([0] + list(part_sizes[:-1]))


def _shift_index_cells(cells: Any, offset: int) -> list[list[int]]:
    """Offset every index vector in a list of spin index vectors."""
    # DIV: be10729fc942d116419656
    return [[int(k) + int(offset) for k in np.atleast_1d(np.asarray(cell)).reshape(-1)] for cell in cells]


def _merge_like_magnet(
    spec: dict,
    spec_parts: list[dict],
    field_name: str,
) -> tuple[dict, list[dict]]:
    """Merge subsystem fields assuming they hold an optional common value."""

    if field_name in spec_parts[0]:
        spec[field_name] = spec_parts[0][field_name]
        del spec_parts[0][field_name]
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                if field_name not in spec or not _isequal(spec_parts[n][field_name], spec[field_name]):
                    raise ValueError(f'values of {field_name} are not present or not the same in all subsystems.')
                else:
                    del spec_parts[n][field_name]
            else:
                if field_name in spec:
                    raise ValueError(f'values of {field_name} are not present or not the same in all subsystems.')
    else:
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                raise ValueError(f'values of {field_name} are not present or not the same in all subsystems.')

    return spec, spec_parts


def _merge_like_isotopes(
    spec: dict,
    spec_parts: list[dict],
    field_name: str,
) -> tuple[dict, list[dict]]:
    """Merge subsystem fields assuming optional lists."""

    if field_name in spec_parts[0]:
        spec[field_name] = _seq(spec_parts[0][field_name])
        del spec_parts[0][field_name]
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                if field_name not in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
                else:
                    spec[field_name] = _concat(spec[field_name], spec_parts[n][field_name])
                    del spec_parts[n][field_name]
            else:
                if field_name in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
    else:
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                raise ValueError(f'{field_name} is not present in all subsystems.')

    return spec, spec_parts


def _merge_like_coords(
    spec: dict,
    spec_parts: list[dict],
    field_name: str,
) -> tuple[dict, list[dict]]:
    """Merge subsystem fields assuming optional lists of coordinates."""

    if field_name in spec_parts[0]:
        spec[field_name] = _seq(spec_parts[0][field_name])
        del spec_parts[0][field_name]
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                if field_name not in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
                else:
                    spec[field_name] = _concat(spec[field_name], spec_parts[n][field_name])
                    del spec_parts[n][field_name]
            else:
                if field_name in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
    else:
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                raise ValueError(f'{field_name} is not present in all subsystems.')

    return spec, spec_parts


def _merge_like_rates(
    spec: dict,
    spec_parts: list[dict],
    field_name: str,
) -> tuple[dict, list[dict]]:
    """Merge subsystem fields assuming optional per-spin rate arrays."""

    if field_name in spec_parts[0]:
        spec[field_name] = _flat(spec_parts[0][field_name])
        del spec_parts[0][field_name]
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                if field_name not in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
                else:
                    spec[field_name] = _concat(spec[field_name], _flat(spec_parts[n][field_name]))
                    del spec_parts[n][field_name]
            else:
                if field_name in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
    else:
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                raise ValueError(f'{field_name} is not present in all subsystems.')

    return spec, spec_parts


def _merge_like_couplings(
    spec: dict,
    spec_parts: list[dict],
    field_name: str,
) -> tuple[dict, list[dict]]:
    """Merge subsystem fields assuming optional square arrays (block-diagonal merge)."""

    if field_name in spec_parts[0]:
        spec[field_name] = spec_parts[0][field_name]
        del spec_parts[0][field_name]
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                if field_name not in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
                elif isinstance(spec[field_name], list) != isinstance(spec_parts[n][field_name], list):
                    raise ValueError(f'{field_name} must be of the same type in all subsystems.')
                elif isinstance(spec[field_name], list):
                    spec[field_name] = _blkdiag_cells(spec[field_name], spec_parts[n][field_name])
                    del spec_parts[n][field_name]
                else:
                    spec[field_name] = _blkdiag(spec[field_name], spec_parts[n][field_name])
                    del spec_parts[n][field_name]
            else:
                if field_name in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
    else:
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                raise ValueError(f'{field_name} is not present in all subsystems.')

    return spec, spec_parts


def _merge_like_sources(
    spec: dict,
    spec_parts: list[dict],
    field_name: str,
    part_sizes: list[int],
) -> tuple[dict, list[dict]]:
    """Merge subsystem fields assuming optional spin index vectors."""

    offsets = _offsets(part_sizes)
    if field_name in spec_parts[0]:
        spec[field_name] = np.asarray(spec_parts[0][field_name]).reshape(-1)
        del spec_parts[0][field_name]
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                if field_name not in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
                else:
                    shifted = np.asarray(spec_parts[n][field_name]).reshape(-1) + offsets[n]
                    spec[field_name] = np.concatenate([spec[field_name], shifted])
                    del spec_parts[n][field_name]
            else:
                if field_name in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
    else:
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                raise ValueError(f'{field_name} is not present in all subsystems.')

    return spec, spec_parts


def _merge_like_parts(
    spec: dict,
    spec_parts: list[dict],
    field_name: str,
    part_sizes: list[int],
) -> tuple[dict, list[dict]]:
    """Merge subsystem fields assuming optional lists of spin index vectors."""

    offsets = _offsets(part_sizes)
    if field_name in spec_parts[0]:
        spec[field_name] = _shift_index_cells(spec_parts[0][field_name], 0)
        del spec_parts[0][field_name]
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                if field_name not in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
                else:
                    shifted = _shift_index_cells(spec_parts[n][field_name], offsets[n])
                    spec[field_name] = spec[field_name] + shifted
                    del spec_parts[n][field_name]
            else:
                if field_name in spec:
                    raise ValueError(f'{field_name} is not present in all subsystems.')
    else:
        for n in range(1, len(spec_parts)):
            if field_name in spec_parts[n]:
                raise ValueError(f'{field_name} is not present in all subsystems.')

    return spec, spec_parts


def _blkdiag(block_a: Any, block_b: Any) -> Any:
    """Block-diagonal concatenation of two numeric blocks, keeping sparse operands sparse."""

    # DIV: 3079d4716573d9138c6e05

    # Sparse operands take the sparse constructor
    if sps.issparse(block_a) or sps.issparse(block_b):
        return sps.block_diag([block_a, block_b], format='csc')

    # Everything else is dense
    return sla.block_diag(block_a, block_b)


def _blkdiag_cells(cell_a: list[list], cell_b: list[list]) -> list[list]:
    """Block-diagonal merge for lists-of-lists of coupling data.

    For coupling matrices stored as list-of-lists (NxN), this expands
    the block-diagonal structure, leaving the off-diagonal blocks unset.
    """
    # Determine sizes
    na = len(cell_a)
    nb = len(cell_b)
    n_total = na + nb

    # Build the merged list-of-lists, off-diagonal blocks unset
    # DIV: b2f43bf44835fcd9bc3515
    result: list[list] = [[None] * n_total for _ in range(n_total)]

    # Fill in existing blocks from cell_a (top-left)
    for i in range(na):
        for j in range(na):
            result[i][j] = cell_a[i][j]

    # Fill in existing blocks from cell_b (bottom-right)
    for i in range(nb):
        for j in range(nb):
            result[na + i][na + j] = cell_b[i][j]

    return result


def _grumble(sys_parts: list[dict], inter_parts: list[dict]) -> None:
    """Consistency enforcement for merge_inp inputs."""
    if not isinstance(sys_parts, list) or not isinstance(inter_parts, list):
        raise ValueError('both inputs must be lists of data structures.')
    if len(sys_parts) != len(inter_parts):
        raise ValueError('sys_parts and inter_parts must have the same number of elements.')
    if len(sys_parts) == 0:
        raise ValueError('at least one subsystem must be supplied.')
    if any(not isinstance(x, dict) for x in sys_parts) or any(not isinstance(x, dict) for x in inter_parts):
        raise ValueError('all elements of sys_parts and inter_parts must be structures.')
    if any('isotopes' not in x for x in sys_parts):
        raise ValueError('every sys structure must contain an isotopes subfield.')


# Dicebant ergo Pilato pontifices Judaeorum: "Noli scribere
# 'Rex Judaeorum' sed quia ipse dixit 'Rex sum Judaeorum'."
# Respondit Pilatus: "Quod scripsi, scripsi."
#
# Ioannes 19:21-22
