"""Tests for kernel/operators/irr_sph_ten.py.

Target: src/spintropy/kernel/operators/irr_sph_ten.py

Two kinds of test.

The first kind checks identities that hold whatever arithmetic built the
tensors: the commutation rules with Lz and with L+ (the lowering uses L-
alone), the Hermitian conjugation rule, and the orthogonality of tensors of
different rank or projection.

The second kind pins the arithmetic. The lowering recursion amplifies a
last-bit difference in the top tensor (about 1e-11 of the tensor at spin 15/2
and rank 6), and a giant-spin crystal field with levels near 1e14 rad/s turns
that into tens of rad/s. So the top tensor is built in the multiplication order and
with the prefactor that MATLAB uses, and the reference values below are what
MATLAB R2025b's irr_sph_ten returned, written as hexadecimal floats so that
no digit is lost. The comparison is exact.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import irr_sph_ten, pauli

# Elements of MATLAB R2025b's irr_sph_ten(mult, k), keyed by (mult, k):
# 'top' is the k-th superdiagonal of T(k,+k), 'zero' the diagonal of T(k,0)
# and 'bottom' the k-th subdiagonal of T(k,-k). All are real.
# fmt: off
MATLAB_REFERENCE = {
    (16, 4): {
        'top': [
            '0x1.bb59d310a1ed4p+7', '0x1.a879e4d17a66dp+8', '0x1.36af4a4fd24a6p+9', '0x1.8adf96f9619f7p+9',
            '0x1.c7f5e4f0ce955p+9', '0x1.e7fef368a11a0p+9', '0x1.e7fef368a11a0p+9', '0x1.c7f5e4f0ce955p+9',
            '0x1.8adf96f9619f7p+9', '0x1.36af4a4fd24a6p+9', '0x1.a879e4d17a66dp+8', '0x1.bb59d310a1ed4p+7',
        ],
        'zero': [
            '0x1.e97234a07b17fp+9', '-0x1.464c2315a765bp+8', '-0x1.8c37e175b8fb6p+9', '-0x1.685c866546ed1p+9',
            '-0x1.6a277e2619783p+8', '0x1.49e212974c908p+6', '0x1.ce8db054257c7p+8', '0x1.52d8e95b68ef3p+9',
            '0x1.52d8e95b68ef3p+9', '0x1.ce8db054257c7p+8', '0x1.49e212974c908p+6', '-0x1.6a277e2619783p+8',
            '-0x1.685c866546ed1p+9', '-0x1.8c37e175b8fb6p+9', '-0x1.464c2315a765bp+8', '0x1.e97234a07b17fp+9',
        ],
        'bottom': [
            '0x1.bb59d310a0cc3p+7', '0x1.a879e4d17cf6dp+8', '0x1.36af4a4fcf217p+9', '0x1.8adf96f967686p+9',
            '0x1.c7f5e4f0c7757p+9', '0x1.e7fef368a4993p+9', '0x1.e7fef368a4993p+9', '0x1.c7f5e4f0c7757p+9',
            '0x1.8adf96f967686p+9', '0x1.36af4a4fcf217p+9', '0x1.a879e4d17cf6dp+8', '0x1.bb59d310a0cc3p+7',
        ],
    },
    (16, 6): {
        'top': [
            '0x1.8df2468462c06p+12', '0x1.97c61188c401cp+13', '0x1.343f79759ba1ap+14', '0x1.87c6bbd12a1e0p+14',
            '0x1.b604ebced72edp+14', '0x1.b604ebced72edp+14', '0x1.87c6bbd12a1e0p+14', '0x1.343f79759ba1ap+14',
            '0x1.97c61188c401cp+13', '0x1.8df2468462c06p+12',
        ],
        'zero': [
            '0x1.cf15bc8491cfcp+13', '-0x1.a0c6c3441cd48p+14', '-0x1.15d9d782bde52p+13', '0x1.a456af0dfe7a1p+13',
            '0x1.35e9219bac639p+14', '0x1.4098e4f951402p+13', '-0x1.64381adc213b2p+12', '-0x1.0b2a14251912bp+14',
            '-0x1.0b2a14251912bp+14', '-0x1.64381adc213b2p+12', '0x1.4098e4f951402p+13', '0x1.35e9219bac639p+14',
            '0x1.a456af0dfe7a1p+13', '-0x1.15d9d782bde52p+13', '-0x1.a0c6c3441cd48p+14', '0x1.cf15bc8491cfcp+13',
        ],
        'bottom': [
            '0x1.8df246845c553p+12', '0x1.97c61188c8337p+13', '0x1.343f79759e073p+14', '0x1.87c6bbd121ec8p+14',
            '0x1.b604ebcedc36cp+14', '0x1.b604ebcedc36cp+14', '0x1.87c6bbd121ec8p+14', '0x1.343f79759e073p+14',
            '0x1.97c61188c8337p+13', '0x1.8df246845c553p+12',
        ],
    },
    (16, 7): {
        'top': [
            '-0x1.172efe7e6b289p+15', '-0x1.2056ece1c5d48p+16', '-0x1.b0826352a8beap+16', '-0x1.0c3b1c2afcb2bp+17',
            '-0x1.1f1fbff9bb1e6p+17', '-0x1.0c3b1c2afcb2bp+17', '-0x1.b0826352a8becp+16', '-0x1.2056ece1c5d46p+16',
            '-0x1.172efe7e6b289p+15',
        ],
        'zero': [
            '0x1.7e49b07037c1bp+15', '-0x1.053ae33b9d913p+17', '0x1.18582c0e06c10p+15', '0x1.9ea2a1d44c3cep+16',
            '0x1.33ca6d3c2795ap+15', '-0x1.ccb4b3cf7113ep+15', '-0x1.6f959fce5cfe8p+16', '-0x1.57142ec09b2e8p+15',
            '0x1.57142ec09b411p+15', '0x1.6f959fce5ce53p+16', '0x1.ccb4b3cf71524p+15', '-0x1.33ca6d3c27c47p+15',
            '-0x1.9ea2a1d44c321p+16', '-0x1.18582c0e06c6ap+15', '0x1.053ae33b9d916p+17', '-0x1.7e49b07037c1bp+15',
        ],
        'bottom': [
            '0x1.172efe7e65ecbp+15', '0x1.2056ece1cac40p+16', '0x1.b0826352aa119p+16', '0x1.0c3b1c2af1feap+17',
            '0x1.1f1fbff9d1b16p+17', '0x1.0c3b1c2ae12dbp+17', '0x1.b0826352d5fe4p+16', '0x1.2056ece1ac76ap+16',
            '0x1.172efe7e7c5e0p+15',
        ],
    },
    (17, 5): {
        'top': [
            '-0x1.5e7fe8a0ae835p+10', '-0x1.63ef1f3d880a2p+11', '-0x1.0fd96105d8012p+12', '-0x1.63ef1f3d880a1p+12',
            '-0x1.a2d3948ea1473p+12', '-0x1.c462620949716p+12', '-0x1.c462620949715p+12', '-0x1.a2d3948ea1474p+12',
            '-0x1.63ef1f3d880a0p+12', '-0x1.0fd96105d8012p+12', '-0x1.63ef1f3d880a1p+11', '-0x1.5e7fe8a0ae835p+10',
        ],
        'zero': [
            '0x1.6ccfc4b426834p+12', '-0x1.3f35cc1da1b28p+12', '-0x1.6ccfc4b426846p+12', '-0x1.119bd3871ce36p+11',
            '0x1.f91fade5bf3b0p+10', '0x1.2325d0ad4ff8ep+12', '0x1.34afcdd382fcfp+12', '0x1.81dbc14863ff4p+11',
            '-0x1.38912750a539fp-32', '-0x1.81dbc14863b3cp+11', '-0x1.34afcdd3831c1p+12', '-0x1.2325d0ad4fe5bp+12',
            '-0x1.f91fade5bf5e1p+10', '0x1.119bd3871cea2p+11', '0x1.6ccfc4b426833p+12', '0x1.3f35cc1da1b2cp+12',
            '-0x1.6ccfc4b426834p+12',
        ],
        'bottom': [
            '0x1.5e7fe8a0af1adp+10', '0x1.63ef1f3d871b3p+11', '0x1.0fd96105d424ep+12', '0x1.63ef1f3d9b21cp+12',
            '0x1.a2d3948e79bcap+12', '0x1.c46262097ba48p+12', '0x1.c46262091a05fp+12', '0x1.a2d3948ec9830p+12',
            '0x1.63ef1f3d67bcap+12', '0x1.0fd96105ece88p+12', '0x1.63ef1f3d764d9p+11', '0x1.5e7fe8a0b63aep+10',
        ],
    },
}
# fmt: on


def _dense(tensor):
    """A tensor as a dense complex array."""
    return np.asarray(tensor.toarray(), dtype=complex)


def _commutator(a, b):
    """The commutator of two dense matrices."""
    return a @ b - b @ a


class TestCommutationRules:
    """Identities that do not depend on how the tensors were computed."""

    @pytest.mark.parametrize('mult', [2, 3, 4, 7, 16])
    def test_lz_commutator_gives_the_projection(self, mult):
        lz = _dense(pauli(mult)['z'])
        for k in range(1, mult):
            tensors = irr_sph_ten(mult, k)
            for n, tensor in enumerate(tensors):
                q = k - n
                t_kq = _dense(tensor)
                scale = np.linalg.norm(t_kq)
                assert np.linalg.norm(_commutator(lz, t_kq) - q * t_kq) <= 1e-9 * scale

    @pytest.mark.parametrize('mult', [2, 3, 4, 7, 16])
    def test_raising_commutator_climbs_one_projection(self, mult):
        lp = _dense(pauli(mult)['p'])
        for k in range(1, mult):
            tensors = [_dense(tensor) for tensor in irr_sph_ten(mult, k)]
            for n in range(1, 2 * k + 1):
                q = k - n
                expected = np.sqrt((k - q) * (k + q + 1)) * tensors[n - 1]
                scale = np.linalg.norm(expected)
                assert np.linalg.norm(_commutator(lp, tensors[n]) - expected) <= 1e-9 * scale

            # The top tensor is annihilated
            top_scale = np.linalg.norm(lp) * np.linalg.norm(tensors[0])
            assert np.linalg.norm(_commutator(lp, tensors[0])) <= 1e-9 * top_scale

    @pytest.mark.parametrize('mult', [2, 3, 4, 7, 16])
    def test_conjugation_flips_the_projection(self, mult):
        for k in range(1, mult):
            tensors = [_dense(tensor) for tensor in irr_sph_ten(mult, k)]
            for n in range(2 * k + 1):
                q = k - n
                partner = tensors[2 * k - n]
                scale = np.linalg.norm(tensors[n])
                assert np.linalg.norm(partner - ((-1) ** q) * tensors[n].conj().T) <= 1e-9 * scale

    @pytest.mark.parametrize('mult', [2, 3, 5, 8])
    def test_tensors_are_mutually_orthogonal(self, mult):
        tensors = [_dense(tensor) for tensor in irr_sph_ten(mult)]
        norms = [np.linalg.norm(tensor) for tensor in tensors]
        for n, first in enumerate(tensors):
            for k, second in enumerate(tensors):
                if n != k:
                    assert abs(np.vdot(first, second)) <= 1e-9 * norms[n] * norms[k]


class TestLayout:
    """What a call returns, and in what order."""

    def test_rank_zero_is_the_unit_matrix(self):
        tensors = irr_sph_ten(5, 0)
        assert len(tensors) == 1
        assert np.array_equal(_dense(tensors[0]), np.eye(5))

    def test_a_rank_has_two_k_plus_one_tensors(self):
        assert len(irr_sph_ten(7, 4)) == 9

    def test_all_ranks_come_in_increasing_rank_and_decreasing_projection(self):
        mult = 4
        tensors = irr_sph_ten(mult)
        assert len(tensors) == mult**2
        for k in range(mult):
            for n, tensor in enumerate(irr_sph_ten(mult, k)):
                assert np.array_equal(_dense(tensors[k**2 + n]), _dense(tensor))

    def test_spin_half_rank_one(self):
        tensors = [_dense(tensor) for tensor in irr_sph_ten(2, 1)]
        root_half = 1.0 / np.sqrt(2.0)
        assert np.allclose(tensors[0], [[0, -root_half], [0, 0]], rtol=0, atol=1e-15)
        assert np.allclose(tensors[1], [[0.5, 0], [0, -0.5]], rtol=0, atol=1e-15)
        assert np.allclose(tensors[2], [[0, 0], [root_half, 0]], rtol=0, atol=1e-15)


class TestMatlabArithmetic:
    """The tensors equal MATLAB's to the last bit."""

    @pytest.mark.parametrize('mult_and_rank', sorted(MATLAB_REFERENCE))
    def test_elements_equal_the_matlab_reference_exactly(self, mult_and_rank):
        mult, k = mult_and_rank
        reference = {
            name: np.array([float.fromhex(value) for value in values])
            for name, values in MATLAB_REFERENCE[mult_and_rank].items()
        }
        tensors = [_dense(tensor) for tensor in irr_sph_ten(mult, k)]
        computed = {
            'top': np.diagonal(tensors[0], k),
            'zero': np.diagonal(tensors[k], 0),
            'bottom': np.diagonal(tensors[2 * k], -k),
        }
        for name, expected in reference.items():
            assert np.all(computed[name].imag == 0), name
            assert np.array_equal(computed[name].real, expected), name

    def test_the_top_tensor_is_not_the_sequential_product(self):
        # The reason the order is pinned: at rank 7 the plain left-to-right
        # product of seven copies of L+ has other last bits than the top tensor
        mult, k = 16, 7
        lp = _dense(pauli(mult)['p'])
        lp_k = lp
        for _ in range(k - 1):
            lp_k = lp_k @ lp
        sequential = np.diagonal(-(1.0 / np.sqrt(2.0**k)) * lp_k, k).real
        top = np.diagonal(_dense(irr_sph_ten(mult, k)[0]), k).real
        assert not np.array_equal(sequential, top)
        assert np.allclose(sequential, top, rtol=1e-14, atol=0)


class TestGrumble:
    """Arguments that are refused."""

    @pytest.mark.parametrize('mult', [0, -1, 2.5, np.inf, 'three', [3]])
    def test_bad_multiplicity_is_refused(self, mult):
        with pytest.raises(ValueError, match='mult must be a positive integer'):
            irr_sph_ten(mult)
        with pytest.raises(ValueError, match='mult must be a positive integer'):
            irr_sph_ten(mult, 1)

    @pytest.mark.parametrize('k', [-1, 3, 1.5, np.nan, 'one'])
    def test_bad_rank_is_refused(self, k):
        with pytest.raises(ValueError, match='k must be an integer between 0 and mult-1'):
            irr_sph_ten(3, k)

    def test_whole_number_floats_are_taken(self):
        assert len(irr_sph_ten(3.0, 2.0)) == 5
