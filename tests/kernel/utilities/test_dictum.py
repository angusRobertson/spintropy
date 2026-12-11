"""Tests for kernel/utilities/dictum.py.

Ground truth is MATLAB Spinach's `kernel/utilities/dictum.m`. Every expected
value below is read off that file but one, which MATLAB R2025b measured: what
is left of the Hamiltonian once the J term has gone is not zero. With zero
shifts, the proton's `trace(M)/3-basefrqs` at 14.1 T is one unit in the last
place of its Larmor frequency, and `hamiltonian.m` leaves 2.384e-07 rad/s of it
on the diagonal of the pair, as the port does.

The load-bearing case is that both coupling branches write the transposed cell
as well as the forward one --

    spin_system.inter.coupling.strength{spins(1),spins(2)}=strength;
    spin_system.inter.coupling.strength{spins(2),spins(1)}=strength;
    ...
    spin_system.inter.coupling.strength{n,k}=strength;
    spin_system.inter.coupling.strength{k,n}=strength;

-- because `hamiltonian()` reads `strength[L][S]` at every non-zero
off-diagonal coupling cell, so a coupling stored in the triangle opposite to
dictum's argument order would otherwise ignore the override entirely. The
tests therefore check the cells AND the Hamiltonian that
consumes them: a scalar coupling entered at [1][0], an isotope pair named in the
reverse order of the isotope list, and a dipolar coupling from coordinates,
which lands in both triangles.

The remaining tests pin the rest of the contract: the two Zeeman branches, the
isotope loop over every matching pair (the diagonal included, as the `.m`'s
double `for` does), and each `grumble` refusal.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, dictum, hamiltonian

# A 1H-13C J-coupling in Hz, entered in one triangle only
J_HZ = 140.0

# MATLAB R2025b, max(abs(H(:))) of the uncoupled 1H-13C pair in either order, J ignored or never entered
MATLAB_ZEEMAN_RESIDUE = 2.3840000000000002e-07


def build(isotopes, scalar=None, coordinates=None):
    """A spin system with zero chemical shifts, through create() and basis()."""

    inter = {'zeeman': {'scalar': [0.0] * len(isotopes)}}
    if scalar is not None:
        inter['coupling'] = {'scalar': scalar}
    if coordinates is not None:
        inter['coordinates'] = coordinates
    spin_system = create({'magnet': 14.1, 'isotopes': list(isotopes), 'output': 'hush'}, inter)
    return basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})


def dense(matrix):
    """A dense copy of a sparse or dense operator."""

    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def isotropic_h(spin_system):
    """The rotationally invariant Hamiltonian, in Hilbert space."""

    h, _ = hamiltonian(spin_system, 'left')
    return dense(h)


def anisotropic_q(spin_system):
    """Every irreducible component of the anisotropic part, flattened to a list."""

    _, q = hamiltonian(spin_system, 'left', True)
    return [dense(q[r][k][m]) for r in range(len(q)) for k in range(len(q[r])) for m in range(len(q[r][k]))]


def test_numeric_pair_sets_both_cells():
    """dictum.m's numeric pair branch writes {s1,s2} and {s2,s1}."""

    spin_system = assume(build(['1H', '13C'], scalar=[[0.0, 0.0], [J_HZ, 0.0]]), 'nmr')
    assert spin_system['inter']['coupling']['strength'][1][0] == 'zz'

    spin_system = dictum(spin_system, [0, 1], 'ignore')

    assert spin_system['inter']['coupling']['strength'][0][1] == 'ignore'
    assert spin_system['inter']['coupling']['strength'][1][0] == 'ignore'


def test_numeric_pair_reaches_a_coupling_in_the_lower_triangle():
    """A J-coupling entered at [1][0] must leave the Hamiltonian under 'ignore'.

    Without the transposed write, hamiltonian() reads the untouched 'zz' at
    [1][0] and keeps 2*pi*J*LzSz, whose diagonal is +-2*pi*J/4.
    """

    coupled = assume(build(['1H', '13C'], scalar=[[0.0, 0.0], [J_HZ, 0.0]]), 'nmr')
    uncoupled = assume(build(['1H', '13C']), 'nmr')

    h_ignored = isotropic_h(dictum(coupled, [0, 1], 'ignore'))
    h_reference = isotropic_h(uncoupled)

    np.testing.assert_allclose(h_ignored, h_reference, rtol=0, atol=1e-9)
    assert np.abs(h_ignored).max() == MATLAB_ZEEMAN_RESIDUE


def test_numeric_pair_in_reverse_order_sets_both_cells():
    """dictum(ss,[2 1],...) is dictum(ss,[1 2],...) as far as the cells go."""

    spin_system = assume(build(['1H', '13C'], scalar=[[0.0, J_HZ], [0.0, 0.0]]), 'nmr')

    spin_system = dictum(spin_system, [1, 0], 'strong')

    assert spin_system['inter']['coupling']['strength'][0][1] == 'strong'
    assert spin_system['inter']['coupling']['strength'][1][0] == 'strong'


def test_isotope_pair_named_in_reverse_order_sets_both_cells():
    """dictum.m's isotope loop writes {n,k} and {k,n}.

    Isotopes ['13C','1H'] with the coupling at [0][1]; the call names 1H first,
    so n=1 and k=0, and the forward write alone lands on [1][0].
    """

    spin_system = assume(build(['13C', '1H'], scalar=[[0.0, J_HZ], [0.0, 0.0]]), 'nmr')

    spin_system = dictum(spin_system, ['1H', '13C'], 'ignore')

    assert spin_system['inter']['coupling']['strength'][1][0] == 'ignore'
    assert spin_system['inter']['coupling']['strength'][0][1] == 'ignore'


def test_isotope_pair_named_in_reverse_order_reaches_the_hamiltonian():
    """The same reversed isotope pair must remove the J term from H."""

    coupled = assume(build(['13C', '1H'], scalar=[[0.0, J_HZ], [0.0, 0.0]]), 'nmr')
    uncoupled = assume(build(['13C', '1H']), 'nmr')

    h_ignored = isotropic_h(dictum(coupled, ['1H', '13C'], 'ignore'))

    np.testing.assert_allclose(h_ignored, isotropic_h(uncoupled), rtol=0, atol=1e-9)
    assert np.abs(h_ignored).max() == MATLAB_ZEEMAN_RESIDUE


def test_dipolar_coupling_from_coordinates_is_removed_whole():
    """A coordinate-derived dipolar coupling occupies [0][1] and [1][0].

    'ignore' on the pair must clear the anisotropic part from both, so every
    irreducible component of Q vanishes. With only the forward cell switched,
    the [1][0] half keeps its 'zz' assumption and leaves a rank-2 residue.
    """

    coordinates = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.1])]
    spin_system = assume(build(['1H', '13C'], coordinates=coordinates), 'nmr')
    matrices = spin_system['inter']['coupling']['matrix']
    assert np.abs(np.asarray(matrices[0][1])).max() > 0
    assert np.abs(np.asarray(matrices[1][0])).max() > 0

    # The coupling is live before the override
    assert max(np.abs(component).max() for component in anisotropic_q(spin_system)) > 0

    ignored = dictum(spin_system, [0, 1], 'ignore')

    assert max(np.abs(component).max() for component in anisotropic_q(ignored)) == 0.0


def test_isotope_pair_covers_every_matching_pair_including_the_diagonal():
    """The .m's double loop visits every (n,k) with n in spins{1}, k in spins{2}."""

    spin_system = assume(build(['1H', '1H', '13C']), 'nmr')

    spin_system = dictum(spin_system, ['1H', '1H'], 'ignore')

    strength = spin_system['inter']['coupling']['strength']
    for n in (0, 1):
        for k in (0, 1):
            assert strength[n][k] == 'ignore'
    assert strength[0][2] != 'ignore'
    assert strength[2][0] != 'ignore'
    assert strength[2][2] != 'ignore'


def test_numeric_zeeman_sets_one_spin():
    """dictum.m's Zeeman branch: a scalar spin index rewrites that Zeeman strength only."""

    spin_system = assume(build(['1H', '1H', '13C']), 'nmr')

    spin_system = dictum(spin_system, [1], 'full')

    assert spin_system['inter']['zeeman']['strength'] == ['secular', 'full', 'secular']


def test_isotope_zeeman_sets_every_matching_spin():
    """dictum.m's isotope Zeeman loop: an isotope name rewrites every spin of that isotope."""

    spin_system = assume(build(['1H', '13C', '1H']), 'nmr')

    spin_system = dictum(spin_system, ['1H'], 'ignore')

    assert spin_system['inter']['zeeman']['strength'] == ['ignore', 'secular', 'ignore']


def test_grumble_requires_assume():
    """dictum.m's grumble: assumption information must be present."""

    spin_system = build(['1H', '13C'])
    with pytest.raises(ValueError, match='assumption information is missing'):
        dictum(spin_system, [0], 'full')


@pytest.mark.parametrize(
    ('spins', 'strength', 'message'),
    [
        ([0], 1, 'strength must be a character string'),
        ([0, 1, 1], 'full', 'one or two positive integers'),
        ([0.5], 'full', 'one or two non-negative integers'),
        ([-1], 'full', 'one or two non-negative integers'),
        ([2], 'full', 'exceeds the number of spins'),
        (['1H', '13C', '1H'], 'full', 'one or two elements'),
        (['15N'], 'full', 'isotope is not present'),
        ([0, '1H'], 'full', 'either a list of integers or a list of strings'),
        ('1H', 'full', 'either a list of integers or a list of strings'),
    ],
)
def test_grumble_refuses_bad_input(spins, strength, message):
    """dictum.m's grumble: every refusal the consistency check makes."""

    spin_system = assume(build(['1H', '13C']), 'nmr')
    with pytest.raises(ValueError, match=message):
        dictum(spin_system, spins, strength)


@pytest.mark.parametrize(
    ('spins', 'expected'),
    [
        ([0, 1], 'spins 1 (1H), 2 (13C) coupling assumption: '),
        ([1, 0], 'spins 2 (13C), 1 (1H) coupling assumption: '),
        ([1], 'spin 2 (13C), Zeeman assumption: '),
        (['1H', '13C'], 'spins 1 (1H), 2 (13C) coupling assumption: '),
        (['13C'], 'spin 2 (13C), Zeeman assumption: '),
    ],
)
def test_every_report_prints_the_number_matlab_prints(spins, expected, capsys):
    """dictum.m prints a spin's 1-based number in all four reports, whichever way the spins were named."""

    # The first spin of the system is number 1 on the console, and index 0 in the call
    spin_system = assume(build(['1H', '13C']), 'nmr')
    spin_system['sys']['output'] = 1
    capsys.readouterr()
    dictum(spin_system, spins, 'ignore')
    assert expected in capsys.readouterr().out
