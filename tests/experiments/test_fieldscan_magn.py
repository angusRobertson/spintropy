"""Tests for experiments/fieldscan_magn.py. SCOPE31-PARTIAL

Target: src/spintropy/experiments/fieldscan_magn.py

Spinach starts the sweep from the thermal equilibrium at the first field,
`equilibrium(spin_system,fields(1)*Hz+Hc,fields(1)*Qz+Qc,...)`. Qz and Qc are
cell arrays, so MATLAB scales and adds them one matrix at a time, through the
`@cell/mtimes` and `@cell/plus` overloads. Here they are nested Python lists, on
which `fields[0] * Qz + Qc` would be list repetition followed by concatenation,
so fieldscan_magn must scale and add them rank by rank.

The claims pinned here, against physics that does not go through the code
under test:

- **A lone S=1/2 electron holds its Brillouin magnetisation through the sweep.**
  At zero Euler angles, H(B) = (muB*B/hbar)*b.S with b the z row of the g-tensor.
  Every field has the same axis b, and mz = -b.S commutes with every H(B), so
  z_magn stays at its starting value (|b|/2)*tanh(|b|*muB*B0/(2*kB*T)) at every
  point. That is the textbook two-level result. The Zeeman anisotropy is not
  small here: at B0 = -1 T, leaving Qz out of the start state gives -0.15639,
  where the right answer is -0.15110.
- **An S=3/2 with ZFS and an anisotropic g starts from the full equilibrium.**
  At non-zero Euler angles, z_magn[0] must equal Tr(exp(-hbar*H0/kT)*mz)/Z,
  where H0 = B0*(muB/hbar)*(R*g*R')(3,:).S + 2*pi*S.(R*D*R').S is built by hand
  here from spin matrices. That H0 contains both Qz and Qc. The test checks its
  own oracle first, by asserting that the hand-built H at 1 T equals the
  package's lab-frame Hamiltonian at the same orientation.

muB is CODATA 2022, as in `tolerances()`, and h and kB are exact. The package's
Zeeman frequency is |gamma_e|*B/freeg, which differs from muB*B/hbar by 6.5e-12
relative: `spin('E')` carries CODATA 2022's published electron gamma, as
Spinach's isotope table does, and muB and `tolerances()`'s freeg are CODATA
2022's, whose product over hbar falls 6.5e-12 below it. The magnetisation
checks below allow 1e-8 relative, and the Hamiltonian check 1e-8 of its largest
element.

MATLAB has one numeric type, so the grumbler admits `npoints` and `nstates` written as
`1e3` or `2.0`, and `linspace`, the `1:npoints` loop and `eigs` then run. A whole-number
float count must give exactly the integer count's answer, element for element, and the
caller's parameters stay as given.

Coverage: the starting equilibrium, the sweep for a system with a conserved
observable, the returned field grid, and the whole-number float counts. The values of
the `nstates` projection and `_grumble` are not pinned here. The `nstates` projection is
exercised by the corpus examples `giant_spin/quartet_magn` and `giant_spin/triple_dy_magn`.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sps

from spintropy import assume, basis, create, euler2dcm, fieldscan_magn, hamiltonian, orientation

HBAR = 6.62607015e-34 / (2 * np.pi)
KBOL = 1.380649e-23
MUB = 9.2740100657e-24

# fmt: off
G_USER = np.array([[2.10, 0.05, 0.08],
                   [0.05, 2.02, 0.03],
                   [0.08, 0.03, 1.95]])
ZFS_HZ = 1e9 * np.array([[ 1.0, 0.3, -0.2],
                         [ 0.3, 2.0,  0.1],
                         [-0.2, 0.1, -3.0]])
# fmt: on


def _spin_matrices(mult: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sx, Sy, Sz for one spin, basis ordered from m=+S down to m=-S."""
    s = (mult - 1) / 2
    m = s - np.arange(mult)
    Sp = np.zeros((mult, mult), dtype=complex)
    for i in range(1, mult):
        Sp[i - 1, i] = np.sqrt(s * (s + 1) - m[i] * (m[i] + 1))
    return (Sp + Sp.conj().T) / 2, (Sp - Sp.conj().T) / 2j, np.diag(m).astype(complex)


def _hand_hamiltonian(mult: int, g_rot: np.ndarray, zfs_rot: np.ndarray, field: float) -> np.ndarray:
    """Lab-frame Hamiltonian in rad/s: Zeeman along z at the given field, plus ZFS."""
    S = _spin_matrices(mult)
    zeeman = (MUB * field / HBAR) * sum(g_rot[2, j] * S[j] for j in range(3))
    zfs = 2 * np.pi * sum(zfs_rot[i, j] * S[i] @ S[j] for i in range(3) for j in range(3))
    return zeeman + zfs


def _equilibrium_z_magnetisation(mult, g_rot, zfs_rot, field, temperature) -> float:
    """Thermal expectation of mz = -(g_rot row 3).S, by direct exponentiation."""
    S = _spin_matrices(mult)
    rho = scipy.linalg.expm(-HBAR * _hand_hamiltonian(mult, g_rot, zfs_rot, field) / (KBOL * temperature))
    mz = -sum(g_rot[2, j] * S[j] for j in range(3))
    return float(np.real(np.trace(rho @ mz) / np.trace(rho)))


def _lone_electron(isotope: str, inter: dict) -> dict:
    """A single-electron zeeman-hilb system at 1 T, as fieldscan_magn requires."""
    spin_system = create({'magnet': 1.0, 'isotopes': [isotope], 'output': 'hush'}, inter)
    return basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})


START_FIELDS = [
    pytest.param([0.3, 0.4], id='float'),
    pytest.param(np.array([0.3, 0.4]), id='float64-array'),
    pytest.param([-1, 1], id='negative-int'),
    pytest.param([1, 2], id='positive-int'),
    pytest.param([0, 1], id='int-zero'),
]


@pytest.mark.parametrize('fields', START_FIELDS)
def test_a_lone_electron_holds_its_brillouin_magnetisation(fields):
    temperature = 4.2
    spin_system = _lone_electron('E', {'zeeman': {'matrix': [G_USER]}, 'temperature': temperature})
    parameters = {'fields': fields, 'npoints': 5, 'sweep_time': 1e-9, 'orientation': [0, 0, 0]}
    b = np.linalg.norm(G_USER[2, :])
    expected = (b / 2) * np.tanh(b * MUB * fields[0] / (2 * KBOL * temperature))

    swept_fields, z_magn = fieldscan_magn(spin_system, parameters)

    np.testing.assert_allclose(swept_fields, np.linspace(fields[0], fields[1], 5), rtol=1e-15, atol=0)
    np.testing.assert_allclose(z_magn, np.full(5, expected), rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize('fields', [pytest.param([0.3, 0.4], id='float'), pytest.param([-1, 1], id='negative-int')])
def test_zfs_and_anisotropic_g_start_from_the_full_equilibrium(fields):
    temperature = 2.0
    euler_angles = [0.4, 1.1, -0.7]
    spin_system = _lone_electron(
        'E4', {'zeeman': {'matrix': [G_USER]}, 'coupling': {'matrix': [[ZFS_HZ]]}, 'temperature': temperature}
    )
    R = euler2dcm(euler_angles)
    g_rot = R @ G_USER @ R.T
    zfs_rot = R @ ZFS_HZ @ R.T

    # The oracle must be the package's Hamiltonian at 1 T before it can judge the sweep
    H, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
    H = H + orientation(Q, euler_angles)
    H = H.toarray() if sps.issparse(H) else np.asarray(H)
    H_hand = _hand_hamiltonian(4, g_rot, zfs_rot, 1.0)
    np.testing.assert_allclose(H, H_hand, rtol=0, atol=1e-8 * np.max(np.abs(H_hand)))

    parameters = {'fields': fields, 'npoints': 3, 'sweep_time': 1e-9, 'orientation': euler_angles}
    expected = _equilibrium_z_magnetisation(4, g_rot, zfs_rot, fields[0], temperature)

    _, z_magn = fieldscan_magn(spin_system, parameters)

    np.testing.assert_allclose(z_magn[0], expected, rtol=1e-8, atol=0)


COUNT_SPELLINGS = [
    pytest.param(float, id='float'),
    pytest.param(np.float64, id='numpy-float'),
    pytest.param(lambda value: np.array(float(value)), id='zero-d-float-array'),
    pytest.param(np.int64, id='numpy-int'),
]


@pytest.mark.parametrize('spell', COUNT_SPELLINGS)
def test_a_whole_number_float_npoints_gives_the_integer_answer(spell):
    spin_system = _lone_electron('E', {'zeeman': {'matrix': [G_USER]}, 'temperature': 4.2})
    parameters = {'fields': [0.3, 0.4], 'npoints': 5, 'sweep_time': 1e-9, 'orientation': [0, 0, 0]}
    reference_fields, reference_z_magn = fieldscan_magn(spin_system, dict(parameters))

    swept_fields, z_magn = fieldscan_magn(spin_system, dict(parameters, npoints=spell(5)))

    assert swept_fields.shape == (5,)
    np.testing.assert_array_equal(swept_fields, reference_fields)
    np.testing.assert_array_equal(z_magn, reference_z_magn)


@pytest.mark.parametrize('spell', COUNT_SPELLINGS)
def test_a_whole_number_float_nstates_gives_the_integer_answer(spell):
    spin_system = _lone_electron(
        'E4', {'zeeman': {'matrix': [G_USER]}, 'coupling': {'matrix': [[ZFS_HZ]]}, 'temperature': 2.0}
    )
    parameters = {
        'fields': [0.3, 0.4],
        'npoints': 3,
        'sweep_time': 1e-9,
        'orientation': [0.4, 1.1, -0.7],
        'nstates': 2,
    }
    reference_fields, reference_z_magn = fieldscan_magn(spin_system, dict(parameters))

    swept_fields, z_magn = fieldscan_magn(spin_system, dict(parameters, nstates=spell(2), npoints=spell(3)))

    np.testing.assert_array_equal(swept_fields, reference_fields)
    np.testing.assert_array_equal(z_magn, reference_z_magn)


def test_the_callers_counts_are_left_as_given():
    spin_system = _lone_electron('E', {'zeeman': {'matrix': [G_USER]}, 'temperature': 4.2})
    parameters = {'fields': [0.3, 0.4], 'npoints': 5.0, 'sweep_time': 1e-9, 'orientation': [0, 0, 0]}
    fieldscan_magn(spin_system, parameters)
    assert isinstance(parameters['npoints'], float)


def test_a_fractional_npoints_is_still_refused():
    spin_system = _lone_electron('E', {'zeeman': {'matrix': [G_USER]}, 'temperature': 4.2})
    parameters = {'fields': [0.3, 0.4], 'npoints': 5.5, 'sweep_time': 1e-9, 'orientation': [0, 0, 0]}
    with pytest.raises(ValueError, match='npoints'):
        fieldscan_magn(spin_system, parameters)
