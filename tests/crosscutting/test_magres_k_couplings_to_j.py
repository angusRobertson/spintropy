"""A known J-coupling survives magres K record -> c2spinach -> g2spinach.

Target: ``src/spintropy/interfaces/castep/c2spinach.py`` (the ``k_couplings``
        field) and ``src/spintropy/interfaces/g2spinach.py`` (its conversion)

``c2spinach`` turns the ``isc`` records of a magres file into ``k_couplings``
with ``1e19 * mu_N**2 / h``, and ``g2spinach`` turns those into J-couplings
with ``gamma_A * gamma_B / (2 pi mu_N/h)**2 / 2`` per half. Both factors come
from the code under test, so a test that compares ``k_couplings`` against
that code's own arithmetic would confirm any mistake in it.

This test checks the chain against the textbook identity instead,

    J = h gamma_A gamma_B K / (4 pi^2),    K in T^2 J^-1,

which involves neither nuclear magneton. A J of 140 Hz between 1H and 13C is
turned into a reduced coupling in the magres unit of 1e19 T^2 J^-1 by that
identity alone, written into a synthetic file, and must come back out of
``g2spinach`` as 140 Hz. The two magneton values (``5.0507837461e-27`` J/T in
``c2spinach``, ``7.6225932291e6`` Hz/T in ``g2spinach``) cancel only if they
agree with each other and with the SI Planck constant; they do to ~1e-12.

The two records of the pair carry DIFFERENT isotropic parts, 0.8 K and 1.2 K,
whose mean is K, and anisotropic diagonals and non-zero off-diagonals whose
traces are the stated isotropic parts. So first-record-wins, last-record-wins,
summing instead of averaging, a missing division by three, the wrong three
tokens as the diagonal, an unsquared magneton and a wrong power of ten each
move the result by far more than the tolerance.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from spintropy import c2spinach, g2spinach, spin

#: Repo root, derived from this file's position (tests/crosscutting/<file> -> two levels up).
_REPO_ROOT = Path(__file__).resolve().parents[2]

#: Repo-local scratch. The project keeps scratch files out of /tmp.
_SCRATCH = _REPO_ROOT / 'tmp'

#: The SI Planck constant, exact since 2019, J s.
_PLANCK = 6.62607015e-34

#: The magres unit of a reduced coupling, T^2 J^-1.
_MAGRES_K_UNIT = 1e19


def _isc_record(first: str, second: str, k_iso: float) -> str:
    """An isc record whose tensor has isotropic part k_iso, an anisotropic diagonal and off-diagonals."""
    tensor = np.array(
        [
            [0.5 * k_iso, 0.3 * k_iso, -0.2 * k_iso],
            [0.1 * k_iso, 1.0 * k_iso, 0.4 * k_iso],
            [-0.6 * k_iso, 0.7 * k_iso, 1.5 * k_iso],
        ]
    )
    return f'isc {first} {second} ' + ' '.join(f'{value:.17e}' for value in tensor.reshape(-1))


def test_known_j_coupling_comes_back_from_a_magres_k_record():
    """140 Hz in, through K(H,C) = 0.8 K and K(C,H) = 1.2 K, 140 Hz out."""

    # The reduced coupling that the textbook identity assigns to 140 Hz, in magres units
    j_in = 140.0
    gamma_h = spin('1H')[1]
    gamma_c = spin('13C')[1]
    k_mean = 4 * np.pi**2 * j_in / (_PLANCK * gamma_h * gamma_c) / _MAGRES_K_UNIT

    # A magres file with the two records of the pair, their isotropic parts 0.8 K and 1.2 K
    lines = [
        '[atoms]',
        'units atom Angstrom',
        'atom H H 1 0.0 0.0 0.0',
        'atom C C 1 1.1 0.0 0.0',
        '[/atoms]',
        '[magres]',
        'units isc 10^19.T^2.J^-1',
        _isc_record('H 1', 'C 1', 0.8 * k_mean),
        _isc_record('C 1', 'H 1', 1.2 * k_mean),
        '[/magres]',
    ]
    _SCRATCH.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(_SCRATCH)) as workdir:
        path = Path(workdir) / 'k_couplings.magres'
        path.write_text(''.join(line + '\n' for line in lines))
        props = c2spinach(str(path))

    # g2spinach splits J over the two off-diagonal halves of the scalar coupling matrix
    sys, inter = g2spinach(props, [['H', '1H'], ['C', '13C']], np.array([0.0, 0.0]), None)
    assert sys['isotopes'] == ['1H', '13C']
    scalar = np.array(inter['coupling']['scalar'])
    np.testing.assert_allclose(scalar[0, 1] + scalar[1, 0], j_in, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(scalar[0, 1], scalar[1, 0], rtol=1e-12, atol=0.0)
    assert np.all(np.diag(scalar) == 0)
