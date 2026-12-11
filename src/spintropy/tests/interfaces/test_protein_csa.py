"""
Tests canonical protein CSA import and peptide N/H overrides. Syntax:

    test_protein_csa()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks full non-symmetric tensors, PDB serial matching, BMRB
shifts, selection, and validation.

The two-residue fixture has non-consecutive serials, a removed oxygen,
repeated CA labels, and one unassigned proton. Each tensor is traceless
and non-symmetric, so transposition and symmetrisation cannot pass.

Translated from test_protein_csa.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spintropy import guess_csa_pro, protein
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics

# The message protein() warns with when nh_csa overrides imported amide anisotropy
OVERRIDE_WARNING = "options['nh_csa'] overrides imported amide N/H anisotropy; isotropic shifts are unchanged."


def test_protein_csa(tmp_path_factory: pytest.TempPathFactory) -> None:
    """imported anisotropy preserves Gaussian rows and BMRB isotropic shifts."""

    # Create disposable input files
    # DIV: ad99092d0fd416e7b0e055
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('protein_csa')
    work_dir = tempfile.mkdtemp(dir=scratch_root)
    try:
        pdb_file = os.path.join(work_dir, 'fixture.pdb')
        bmrb_file = os.path.join(work_dir, 'fixture.bmrb')
        csa_file = os.path.join(work_dir, 'fixture.txt')

        # Specify a non-collinear peptide bond with an unassigned proton
        serials = np.array([10, 20, 25, 30, 40, 50, 60], dtype=float)
        labels = ['CA', 'C', 'O', 'N', 'H', 'CA', 'HA2']
        resnums = np.array([1, 1, 1, 2, 2, 2, 2], dtype=float)
        # fmt: off
        coords = np.array([[-1, 0, 0], [0, 0, 0], [0, -1, 0], [0, 1.3, 0],
                           [0, 1.3, 1], [1.4, 1.3, 0], [1.4, 2.3, 0]], dtype=float)
        # fmt: on
        pdb_lines = [''] * 7
        bmrb_lines = [''] * 6
        for n in range(7):
            # Write records in the formats accepted by the production readers
            pdb_lines[n] = 'ATOM %d %s GLY A %d %.3f %.3f %.3f 1.00 0.00' % (
                serials[n],
                labels[n],
                resnums[n],
                *coords[n, :],
            )
            if n < 6:
                bmrb_lines[n] = '%d %d GLY %s X %.4f 0 1' % (n + 1, resnums[n], labels[n], n + 1 + 0.125)
        local_writelines(pdb_lines, pdb_file)
        local_writelines(bmrb_lines, bmrb_file)

        # Supply distinct tensors in reverse order to rule out positional mapping
        csa_lines = ['# canonical CSA fixture'] * 33
        tensor = np.array([[1, 2, 3], [4, -3, 5], [6, 7, 2]], dtype=float)
        for n in range(1, 8):
            # Keep each full Gaussian row exactly as printed
            atom = 8 - n
            csa_lines[4 * n + 1] = '%d %s GLY %d' % (serials[atom - 1], labels[atom - 1], resnums[atom - 1])
            for k in range(1, 4):
                csa_lines[4 * n + 1 + k] = '%12.4f %12.4f %12.4f' % tuple(atom * tensor[k - 1, :])
        local_writelines(csa_lines, csa_file)

        # Compare the legacy path directly with the existing CSA estimator
        # DIV: 6978a4e1adba6ac8d9b9b8
        options: dict[str, Any] = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep'}
        options['deuterate'] = []
        sys_out, legacy, _ = protein(pdb_file, bmrb_file, options)
        retained = np.array([1, 2, 4, 5, 6, 7])
        guessed = local_guess(resnums, labels, coords, retained, options)
        test_true(
            'legacy guessing',
            local_isequal(legacy['zeeman']['matrix'], guessed, equal_nan=True),
            'without csa_file, the existing estimator still supplies the tensors',
        )

        # Import every retained carbon, nitrogen, and proton without guessing
        options['csa_file'] = csa_file
        imported, inter, _ = protein(pdb_file, bmrb_file, options)
        test_true(
            'unchanged system',
            local_isequal(sys_out, imported),
            'CSA import does not change spin labels or isotopes',
        )
        test_close(
            'BMRB and missing shifts',
            np.array(inter['zeeman']['scalar']),
            np.array([1.125, 2.125, 4.125, 5.125, 6.125, 0]),
            0,
            0,
            'assigned shifts come from BMRB and the unassigned spin keeps its legacy shift',
        )
        for n in range(len(retained)):
            # Compare all nine components including the antisymmetric part
            test_close(
                'Gaussian rows ' + str(n + 1),
                inter['zeeman']['matrix'][n],
                retained[n] * tensor,
                0,
                0,
                'serial and all labels identify the tensor, not table order',
            )

        # Retain BMRB isotropy and imported carbons under each explicit N/H override
        for mode in ['tcb', 'bax', 'pol']:
            # Capture the warning without suppressing or leaking it into the runner log
            # DIV: e10fc9e32a3a45bf20f270
            options['nh_csa'] = mode
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always')
                _, overridden, _ = protein(pdb_file, bmrb_file, options)
            warn_text = str(seen[-1].message) if seen else ''
            guessed = local_guess(resnums, labels, coords, retained, options)
            test_true(
                'override warning ' + mode,
                warn_text == OVERRIDE_WARNING,
                'explicit nh_csa warns that imported amide N/H anisotropy is overridden',
            )
            test_close(
                'override N ' + mode,
                overridden['zeeman']['matrix'][2],
                guessed[2],
                0,
                0,
                'amide nitrogen uses the existing estimator',
            )
            test_close(
                'override H ' + mode,
                overridden['zeeman']['matrix'][3],
                guessed[3],
                0,
                0,
                'amide proton uses the existing estimator',
            )
            test_true(
                'override remainder ' + mode,
                local_isequal(
                    [overridden['zeeman']['matrix'][n] for n in [0, 1, 4, 5]],
                    [inter['zeeman']['matrix'][n] for n in [0, 1, 4, 5]],
                )
                and local_isequal(overridden['zeeman']['scalar'], inter['zeeman']['scalar']),
                'carbon and non-amide proton tensors and all isotropic shifts are unchanged',
            )
        del options['nh_csa']

        # Select PDB serials rather than post-filter indices and deuterate after matching
        options['select'] = [40, 50]
        options['deuterate'] = ['H']
        selected, selected_inter, _ = protein(pdb_file, bmrb_file, options)
        test_true(
            'selection and deuteration',
            local_isequal(selected['labels'], ['D', 'CA'])
            and local_isequal(selected['isotopes'], ['2H', '13C'])
            and local_isequal(selected_inter['zeeman']['matrix'], [inter['zeeman']['matrix'][n] for n in [3, 4]]),
            'matching precedes isotope replacement and selection uses the original PDB serials',
        )

        # Missing entries for deleted or unselected atoms do not block the import
        options['select'] = 'all'
        options['deuterate'] = []
        options['noshift'] = 'delete'
        local_writelines(csa_lines[0:5] + csa_lines[9:], csa_file)
        selected, selected_inter, _ = protein(pdb_file, bmrb_file, options)
        test_true(
            'unassigned deletion',
            len(selected['labels']) == 5
            and local_isequal(selected_inter['zeeman']['matrix'], inter['zeeman']['matrix'][0:5]),
            'an unassigned deleted atom does not require a CSA record',
        )
        options['select'] = [10, 20]
        options['noshift'] = 'keep'
        local_writelines(csa_lines[0:5] + csa_lines[25:], csa_file)
        _, selected_inter, _ = protein(pdb_file, bmrb_file, options)
        test_true(
            'selected-only table',
            local_isequal(selected_inter['zeeman']['matrix'], inter['zeeman']['matrix'][0:2]),
            'only retained PDB atoms require matching records',
        )

        # Reject malformed blocks, ambiguous identifiers, and incomplete retained data
        options['select'] = 'all'
        invalids = [list(csa_lines) for _ in range(13)]
        invalids[0][0] = 'not a comment'
        del invalids[1][-1]
        invalids[2][6] = '1 2'
        invalids[3][6] = '1 2 3 4'
        invalids[4][6] = 'NaN 2 3'
        invalids[5][6] = 'Inf 2 3'
        invalids[6][5] = '50 CA GLY 2'
        invalids[7] = csa_lines[0:5] + csa_lines[9:]
        invalids[8][5] = '60 HA3 GLY 2'
        invalids[9][6] = '8 14 21'
        invalids[10][5] = '60 HA2 GLY'
        invalids[11][5] = '60.5 HA2 GLY 2'
        invalids[12][6] = '7i 14 21'
        # fmt: off
        messages = ['five #', 'four-line', 'three finite', 'three finite', 'three finite',
                    'three finite', 'duplicate', 'missing', 'labels do not match', 'traceless',
                    'atom header', 'finite integers', 'three finite']
        # fmt: on
        for n in range(len(invalids)):
            # Require an informative production error for each malformed input
            local_writelines(invalids[n], csa_file)
            caught = False
            try:
                protein(pdb_file, bmrb_file, options)
            except Exception as exception:
                caught = messages[n] in str(exception)
            test_true(
                'invalid table ' + str(n + 1),
                caught,
                'invalid or missing CSA data cannot silently become guessed tensors',
            )

        # Reject invalid file options at the input boundary
        # DIV: e5d5223c37d7ce6acd58ab
        for invalid in [17.0, b'filename', '', os.path.join(work_dir, 'absent.txt')]:
            # Exercise the character row-vector and file existence contract
            options['csa_file'] = invalid
            caught = False
            try:
                protein(pdb_file, bmrb_file, options)
            except Exception as exception:
                caught = "options['csa_file']" in str(exception)
            test_true(
                'invalid file option',
                caught,
                'csa_file must be a non-empty character row vector naming an existing file',
            )

    finally:
        # Remove the disposable input files
        shutil.rmtree(work_dir)


def local_guess(
    resnums: np.ndarray, labels: list[str], coords: np.ndarray, retained: np.ndarray, options: dict[str, Any]
) -> list[np.ndarray | None]:
    """guess_csa_pro on the retained atoms, as the .m calls it.

    Parameters
    ----------
    resnums : np.ndarray
        Residue number of every fixture atom.

    labels : list of str
        Atom label of every fixture atom.

    coords : np.ndarray
        One row of coordinates per fixture atom.

    retained : np.ndarray
        The atoms the import keeps, counted from one.

    options : dict
        The options protein() was given.

    Returns
    -------
    guessed : list
        One tensor, or None, per retained atom.
    """

    # The retained atoms, counted from zero
    atoms = retained - 1

    # Residue numbers, labels and one coordinate row per retained atom
    return guess_csa_pro(resnums[atoms], [labels[n] for n in atoms], [coords[n, :] for n in atoms], options)


def local_writelines(lines: list[str], file_name: str) -> None:
    """MATLAB's writelines: each line followed by a line feed."""

    # The file is written as given, with no newline translation
    with open(file_name, 'w', encoding='utf-8', newline='') as file_handle:
        file_handle.write(''.join(line + '\n' for line in lines))


def local_isequal(first: Any, second: Any, equal_nan: bool = False) -> bool:
    """MATLAB's isequal, or isequaln with equal_nan, for what protein() returns.

    Parameters
    ----------
    first, second : object
        Dicts, lists, strings, None (an empty cell), numbers and arrays.

    equal_nan : bool
        True to count NaN equal to NaN, as isequaln does.

    Returns
    -------
    equal : bool
        True when the two have the same keys, sizes and values.
    """

    # Dicts compare key sets, then every value
    if isinstance(first, dict):
        return (
            isinstance(second, dict)
            and first.keys() == second.keys()
            and all(local_isequal(first[key], second[key], equal_nan) for key in first)
        )

    # Lists compare lengths, then every element
    if isinstance(first, (list, tuple)):
        return (
            isinstance(second, (list, tuple))
            and len(first) == len(second)
            and all(local_isequal(one, other, equal_nan) for one, other in zip(first, second))
        )

    # An empty cell equals only another empty cell
    if first is None or second is None:
        return first is second

    # Strings compare as text
    if isinstance(first, str) or isinstance(second, str):
        return isinstance(first, str) and isinstance(second, str) and first == second

    # Numbers compare size and values
    first_array = np.asarray(first)
    second_array = np.asarray(second)
    return first_array.shape == second_array.shape and bool(
        np.array_equal(first_array, second_array, equal_nan=equal_nan and first_array.dtype.kind in 'fc')
    )
