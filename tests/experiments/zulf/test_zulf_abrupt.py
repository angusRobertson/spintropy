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
    3.512239707661253e-06 - 2.686332111787665e-18j, 2.750712925612957e-06 + 4.710446277346668e-12j,
    1.465525840727314e-06 + 3.215064585113247e-12j, 1.349860292478164e-06 - 2.516043056929340e-12j,
    2.556100947698408e-06 - 4.932374862686607e-12j, 3.495074684845453e-06 - 8.505117179743604e-13j,
    2.929721702916298e-06 + 4.351857300581998e-12j, 1.604871617110510e-06 + 3.820822090566676e-12j,
    1.265960661337430e-06 - 1.744000005029330e-12j, 2.359490268938773e-06 - 5.011181661216536e-12j,
    3.444779550499672e-06 - 1.676343607774060e-12j, 3.092003911822593e-06 + 3.867000326529736e-12j,
    1.765930943433054e-06 + 4.315719422334079e-12j, 1.213607977427551e-06 - 9.213555226432864e-13j,
    2.162698111702884e-06 - 4.944590756499436e-12j, 3.362813602499729e-06 - 2.453537096237651e-12j,
])
MATLAB_FID_LIOUVILLE = np.array([
    3.511962325766747e-06 + 1.965251583287624e-22j, 2.750469981308796e-06 + 1.233049661612999e-10j,
    1.465340784780469e-06 + 8.416064235027216e-11j, 1.349680310093246e-06 - 6.586191304398325e-11j,
    2.555866539868013e-06 - 1.291140702676415e-10j, 3.494798055878669e-06 - 2.226367855593653e-11j,
    2.929470681756589e-06 + 1.139182063323613e-10j, 1.604680295454372e-06 + 1.000174764670799e-10j,
    1.265784479207282e-06 - 4.565222055905261e-11j, 2.359264720645720e-06 - 1.311769692804129e-10j,
    3.444505168271768e-06 - 4.388138331663876e-11j, 3.091745564615973e-06 + 1.012261447345402e-10j,
    1.765732374713819e-06 + 1.129723342226969e-10j, 1.213434174929755e-06 - 2.411794291582414e-11j,
    2.162481434668546e-06 - 1.294338088180644e-10j, 3.362542895633436e-06 - 6.422588321775230e-11j,
])
# fmt: on

# The drop's generator has a norm of 3.3e7 over its time step. Against exact diagonalisation, one step's propagator is
# off by 1.5e-9 and the density matrix by 7e-10. The fid leaves the .m's by 5.4e-10 of a signal of 3.5e-6, where the
# same run in Liouville space leaves it by 5.6e-15.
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
