"""Tests for experiments/zulf/zulf_abrupt.py: the detection state takes the formalism's shape.

MATLAB starts coil at the 1x1 sparse(0), which expands to whatever state()
returns: a column in Liouville space, a matrix in zeeman-hilb. A preallocated
column cannot take the matrix.

Coverage: SCOPE31-PARTIAL. This pins the detection state in both formalisms.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import basis, create, liquid, zulf_abrupt

# What zulf_abrupt.m returned for the inputs below, MATLAB R2025b
# fmt: off
MATLAB_FID_HILBERT = np.array([
    3.511961141677404e-06 + 2.014503235422940e-17j, 2.751605743744455e-06 + 1.111915688876014e-10j,
    1.466255777049660e-06 + 7.589275203980245e-11j, 1.349307671241691e-06 - 5.939167140725956e-11j,
    2.554835810699019e-06 - 1.164299625582823e-10j, 3.494605784487254e-06 - 2.007648707973901e-11j,
    2.930508782134936e-06 + 1.027269605077770e-10j, 1.605719716708954e-06 + 9.019182060409074e-11j,
    1.265594430244079e-06 - 4.116736856528112e-11j, 2.358234187498514e-06 - 1.182902050050230e-10j,
    3.444130440784874e-06 - 3.957048086880410e-11j, 3.092658935284451e-06 + 9.128176124829340e-11j,
    1.766869118976097e-06 + 1.018740015235238e-10j, 1.213435282577887e-06 - 2.174860683879287e-11j,
    2.161484050656834e-06 - 1.167182931545923e-10j, 3.361999637165216e-06 - 5.791634897924115e-11j,
])
MATLAB_FID_LIOUVILLE = np.array([
    3.511969241683643e-06 + 5.622987571594421e-23j, 2.751572167546633e-06 + 1.456239140528161e-10j,
    1.466151190894170e-06 + 9.939422984976254e-11j, 1.349196294112669e-06 - 7.778331938336942e-11j,
    2.554790808412664e-06 - 1.524845012900477e-10j, 3.494612876697950e-06 - 2.629353961552702e-11j,
    2.930485056111122e-06 + 1.345380936749211e-10j, 1.605622861492475e-06 + 1.181212472640946e-10j,
    1.265478479620636e-06 - 5.391554979481389e-11j, 2.358178332677620e-06 - 1.549207975552028e-10j,
    3.444134699194789e-06 - 5.182418025473387e-11j, 3.092644127611153e-06 + 1.195486918299104e-10j,
    1.766781184696521e-06 + 1.334210129677936e-10j, 1.213316502505366e-06 - 2.848343708811411e-11j,
    2.161417343685226e-06 - 1.528621144603201e-10j, 3.361999317990983e-06 - 7.585115822067679e-11j,
])
# fmt: on

# The drop's generator has a norm of 3.3e7 over its time step. Against exact diagonalisation, one step's propagator is
# off by 1.5e-9 and the density matrix by 7e-10. The fid leaves the .m's by 6e-10 of a signal of 3.5e-6, where the same
# run in Liouville space leaves it by 4e-15.
HILBERT_TOLERANCE = 2e-9


def run_field_drop(formalism, detection='quadrature'):
    """A two-spin field drop, with few points."""
    spin_system = create(
        {'magnet': 2.0, 'isotopes': ['1H', '13C'], 'output': 'hush'},
        {'coupling': {'scalar': [[None, 136.2], [None, None]]}, 'temperature': 298},
    )
    spin_system = basis(spin_system, {'formalism': formalism, 'approximation': 'none'})
    parameters = {
        'sweep': 700,
        'npoints': 16,
        'zerofill': 32,
        'offset': 0,
        'spins': ['1H'],
        'axis_units': 'Hz',
        'invert_axis': 0,
        'drop_field': 0.1e-3,
        'drop_rate': 10,
        'drop_time': 0.5,
        'drop_npoints': 5,
        'flip_angle': np.pi / 2,
        'detection': detection,
    }
    return liquid(spin_system, zulf_abrupt, parameters, 'labframe')


def test_a_hilbert_space_run_gives_the_fid_of_the_dot_m():
    """The detection state takes zeeman-hilb's matrix shape, and the fid is the .m's."""

    fid = run_field_drop('zeeman-hilb')

    assert fid.shape == (16,)
    assert np.max(np.abs(fid - MATLAB_FID_HILBERT)) < HILBERT_TOLERANCE
    assert np.max(np.abs(fid)) > 1e3 * HILBERT_TOLERANCE


def test_the_two_formalisms_agree_on_the_fid():
    """The same physics in both spaces, independently of MATLAB."""

    assert np.max(np.abs(run_field_drop('zeeman-hilb') - run_field_drop('sphten-liouv'))) < HILBERT_TOLERANCE


def test_a_liouville_space_run_still_gives_what_it_gave():
    """The Liouville space run, pinned to the .m."""

    fid = run_field_drop('sphten-liouv')

    assert np.max(np.abs(fid - MATLAB_FID_LIOUVILLE)) < 1e-13


def test_uniaxial_detection_destroys_the_imaginary_part():
    """The switch at the end of the .m, reached in zeeman-hilb."""

    assert np.isrealobj(run_field_drop('zeeman-hilb', detection='uniaxial'))


@pytest.mark.parametrize('field', ['sweep', 'drop_rate', 'detection'])
def test_a_missing_field_is_refused(field):
    """The grumble's required fields stand, in zeeman-hilb."""

    spin_system = create(
        {'magnet': 2.0, 'isotopes': ['1H', '13C'], 'output': 'hush'},
        {'coupling': {'scalar': [[None, 136.2], [None, None]]}, 'temperature': 298},
    )
    spin_system = basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    parameters = {
        'sweep': 700,
        'npoints': 16,
        'drop_field': 0.1e-3,
        'drop_rate': 10,
        'drop_time': 0.5,
        'drop_npoints': 5,
        'flip_angle': np.pi / 2,
        'detection': 'quadrature',
    }
    del parameters[field]
    zero = np.zeros((4, 4))

    with pytest.raises(ValueError):
        zulf_abrupt(spin_system, parameters, zero, zero, zero)
