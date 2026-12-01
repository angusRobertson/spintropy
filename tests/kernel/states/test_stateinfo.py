"""Tests for kernel/states/stateinfo.py: what is printed, and where it goes.

The per-state lines of stateinfo.m go through report(), so they are silenced by a
'hush' output and carry the call-stack prefix, and a complex coefficient prints
its real and imaginary parts as num2str(x,'%+5.3e') does.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import stateinfo


def _spin_system(output) -> dict:
    """A one-spin sphten-liouv system with the four basis states of spin 1/2 coherences."""
    return {
        'bas': {'formalism': 'sphten-liouv', 'basis': np.array([[0], [1], [2], [3]])},
        'comp': {'nspins': 1},
        'sys': {'output': output},
    }


def test_a_hushed_system_prints_nothing(capsys):
    """report() returns at once under 'hush', so the per-state lines vanish with the others."""
    rho = np.array([[0.0], [0.5], [0.25], [0.125]])
    stateinfo(_spin_system('hush'), rho, 3)
    assert capsys.readouterr().out == ''


def test_a_console_system_prefixes_every_state_line_with_the_call_stack(capsys):
    """Each per-state line starts with report()'s bracketed call stack, like the lines around it."""
    rho = np.array([[0.0], [0.5], [0.25], [0.125]])
    stateinfo(_spin_system(1), rho, 3)
    lines = capsys.readouterr().out.splitlines()
    state_lines = [line for line in lines if '(1,' in line]
    assert len(state_lines) == 3
    assert all(line.startswith('[') and 'stateinfo' in line.split(']')[0] for line in state_lines)


def test_the_per_state_lines_go_to_the_output_file(tmp_path, capsys):
    """An output that is a file object receives the per-state lines, and the console none."""
    rho = np.array([[0.0], [0.5], [0.25], [0.125]])
    with open(tmp_path / 'log.txt', 'w') as log:
        stateinfo(_spin_system(log), rho, 2)
    assert capsys.readouterr().out == ''
    assert (tmp_path / 'log.txt').read_text().count('(1,') == 2


def test_a_complex_coefficient_prints_both_parts(capsys):
    """-0.3536+0.3536i prints as -3.536e-01+3.536e-01i, with no ComplexWarning."""
    rho = np.array([[0.0], [-0.3536 + 0.3536j], [0.1], [0.05]])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        stateinfo(_spin_system(1), rho, 1)
    assert '-3.536e-01+3.536e-01i' in capsys.readouterr().out


def test_a_complex_coefficient_without_an_imaginary_part_prints_as_real(capsys):
    """num2str narrows a complex value with a zero imaginary part, so only the real part prints."""
    rho = np.array([[0.0], [0.5 + 0.0j], [0.25], [0.125]])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        stateinfo(_spin_system(1), rho, 1)
    printed = capsys.readouterr().out
    assert '+5.000e-01' in printed
    assert '+5.000e-01+0' not in printed


@pytest.mark.parametrize(
    'coefficient, expected',
    [
        (complex(-0.0, -2.5), '+0.000e+00-2.500e+00i'),
        (complex(1.5, -2.5), '+1.500e+00-2.500e+00i'),
    ],
)
def test_what_matlab_printed_for_a_complex_coefficient(capsys, coefficient, expected):
    """MATLAB R2025b, num2str(x,'%+5.3e'): the real part loses a negative zero, the signs stay their own."""
    rho = np.array([[0.0], [coefficient], [0.1], [0.05]])
    stateinfo(_spin_system(1), rho, 1)
    line = [line for line in capsys.readouterr().out.splitlines() if '(1,' in line][0]
    assert line.split(']')[1].split() == ['(1,+1)', expected, '2']


@pytest.mark.parametrize('coefficient', [-0.0, complex(-0.0, 0.0), complex(-0.0, -0.0)])
def test_a_negative_zero_prints_as_num2str_prints_it(capsys, coefficient):
    """MATLAB R2025b: num2str(-0,'%+5.3e') and the same of a complex narrowed from -0+0i are +0.000e+00."""
    rho = np.array([[coefficient]])
    spin_system = _spin_system(1)
    spin_system['bas']['basis'] = np.array([[1]])
    stateinfo(spin_system, rho, 1)
    line = [line for line in capsys.readouterr().out.splitlines() if '(1,' in line][0]
    assert line.split(']')[1].split() == ['(1,+1)', '+0.000e+00', '1']


def test_a_hushed_complex_vector_prints_nothing_and_a_file_gets_the_same_line(tmp_path, capsys):
    """The per-state line is one report: nothing under hush, and word for word the console's in a file."""
    rho = np.array([[0.0], [1.0 - 2.0j], [0.1], [0.05]])
    stateinfo(_spin_system('hush'), rho, 2)
    assert capsys.readouterr().out == ''
    stateinfo(_spin_system(1), rho, 2)
    console_lines = capsys.readouterr().out.splitlines()
    with open(tmp_path / 'log.txt', 'w') as log:
        stateinfo(_spin_system(log), rho, 2)
    assert (tmp_path / 'log.txt').read_text().splitlines() == console_lines


def test_a_real_coefficient_prints_as_before(capsys):
    """A real coefficient prints in the `%+5.3e` format, and the state number is 1-based."""
    rho = np.array([[0.0], [0.5], [0.25], [0.125]])
    stateinfo(_spin_system(1), rho, 1)
    line = [line for line in capsys.readouterr().out.splitlines() if '(1,' in line][0]
    assert line.split(']')[1].split() == ['(1,+1)', '+5.000e-01', '2']


def test_a_non_sphten_formalism_is_refused():
    """The grumble refuses a formalism other than sphten-liouv."""
    system = _spin_system('hush')
    system['bas']['formalism'] = 'zeeman-hilb'
    with pytest.raises(ValueError, match='sphten-liouv'):
        stateinfo(system, np.ones((4, 1)), 1)
