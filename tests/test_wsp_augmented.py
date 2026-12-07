"""Native-style shorthand must preserve exact construction and atomicity."""
from fractions import Fraction
import unittest

import numpy as np

from skillforge.wsp_artifact import TensorArtifact
from skillforge.wsp_editor import EditError, apply, plan
from skillforge.wsp_values import Limits


def source(parent, body, profile='exact_to_storage'):
    return ('wspl 0.2; target base=artifact("p",sha256="'+parent.sha256+'");'
            'edit base as child mode=fixed numeric='+profile+' {'+body+'}')


def run(parent, body, **kwargs):
    p = plan(source(parent, body), parent=parent, **kwargs)
    return apply(p, parent=parent, expected_parent_id=parent.sha256), p.to_dict()


class AugmentedTests(unittest.TestCase):
    def test_every_existing_binary_operator_has_equivalent_shorthand(self):
        parent = TensorArtifact.from_arrays({'A': np.array([[1, 2], [3, 4]], np.float32)})
        for op, rhs in [('+', '1/3'), ('-', '1/3'), ('*', '1/3'), ('/', '1.3'), ('@', '[[2,1],[0,3]]')]:
            for lhs in ('A', 'A[:,:]'):
                with self.subTest(op=op, lhs=lhs):
                    actual, receipt = run(parent, f'{lhs}{op}={rhs};')
                    expected, _ = run(parent, f'{lhs}={lhs}{op}({rhs});')
                    self.assertEqual(actual.sha256, expected.sha256)
                    self.assertEqual(receipt['writes'][0]['operator'], op+'=')

    def test_whole_tensor_and_full_slice_have_same_receipts(self):
        parent = TensorArtifact.from_arrays({'A': np.arange(6, dtype=np.float32).reshape(2, 3)})
        for op, rhs in [('/=', '[2,3,4]'), ('@=', 'eye(3)*1.3')]:
            a, ar = run(parent, f'A {op} {rhs};')
            b, br = run(parent, f'A[:,:] {op} {rhs};')
            self.assertEqual(a.sha256, b.sha256)
            for field in ('resources', 'rounding', 'touched'):
                self.assertEqual(ar[field], br[field])

    def test_division_broadcast_overlapping_reads_use_snapshot(self):
        parent = TensorArtifact.from_arrays({'A': np.array([2, 6, 24, 120], np.float32)})
        a, _ = run(parent, 'A[1:]/=A[:-1];')
        np.testing.assert_array_equal(a.arrays()['A'], [2, 3, 4, 5])

    def test_division_uses_exact_divisor_not_rounded_reciprocal(self):
        parent = TensorArtifact.from_arrays({'A': np.array([7], np.float32)})
        a, receipt = run(parent, 'A/=3;')
        self.assertEqual(int(a.arrays(bits=True)['A'][0]), 0x40155555)
        self.assertNotEqual(a.arrays()['A'][0], np.float32(7)*np.float32(1/3))
        self.assertEqual(receipt['rounding']['examples'][0]['requested'], '7/3')

    def test_division_avoids_double_rounding(self):
        q = Fraction(1)+Fraction(1, 2**24)+Fraction(1, 2**80)
        parent = TensorArtifact.from_arrays({'A': np.ones(1, np.float32)})
        a, _ = run(parent, f'A/=({q.denominator}/{q.numerator});')
        self.assertEqual(int(a.arrays(bits=True)['A'][0]), 0x3f800001)
        self.assertEqual(int(np.float32(float(q)).view(np.uint32)), 0x3f800000)

    def test_subnormal_ties_and_signed_zero(self):
        words = np.array([1, 3, 0x80000001, 0x80000000], np.uint32)
        parent = TensorArtifact.from_arrays({'A': words.view(np.float32)})
        a, _ = run(parent, 'A/=2;')
        np.testing.assert_array_equal(a.arrays(bits=True)['A'], [0, 2, 0x80000000, 0])

    def test_matrix_update_self_alias_and_parent_snapshot(self):
        parent = TensorArtifact.from_arrays({'A': np.array([[1, 2], [3, 4]], np.float32)})
        a, _ = run(parent, 'A@=A; A/=parent.A;')
        np.testing.assert_array_equal(a.arrays()['A'], [[7, 5], [5, 5.5]])
        np.testing.assert_array_equal(parent.arrays()['A'], [[1, 2], [3, 4]])

    def test_matrix_products_round_only_after_exact_reduction(self):
        parent = TensorArtifact.from_arrays({'A': np.array([[16777216, 1, -16777216]], np.float32)})
        a, receipt = run(parent, 'A@=[[1,0,0],[1,1,0],[1,0,1]];')
        np.testing.assert_array_equal(a.arrays()['A'], [[1, 1, -16777216]])
        self.assertEqual(receipt['rounding']['changed'], 0)

    def test_matrix_update_strided_selection(self):
        parent = TensorArtifact.from_arrays({'A': np.arange(12, dtype=np.float32).reshape(3, 4)})
        a, _ = run(parent, 'A[::-1,::2]@=[[0,1],[1,0]];')
        expected = np.arange(12, dtype=np.float32).reshape(3, 4)
        expected[:, [0, 2]] = expected[:, [2, 0]]
        np.testing.assert_array_equal(a.arrays()['A'], expected)

    def test_errors_are_atomic_with_source_span(self):
        parent = TensorArtifact.from_arrays({'A': np.ones((2, 3), np.float32)})
        original = parent.sha256
        cases = [('A/=[1,0,1];', 'zero'),
                 ('A/=1e-100;', 'overflow'),
                 ('A/=[1,2];', 'shape'),
                 ('A@=ones(3);', 'unsupported'),
                 ('A@=eye(2);', 'compatible rank-two'),
                 ('A@=[[1],[1],[1]];', 'match selected shape'),
                 ('A[0,:]@=eye(3);', 'rank-two')]
        for body, message in cases:
            with self.subTest(body=body), self.assertRaisesRegex(EditError, message) as raised:
                plan(source(parent, 'A=7;\n'+body), parent=parent)
            self.assertEqual(parent.sha256, original)
            self.assertTrue(raised.exception.diagnostic['parent_unchanged'])
            self.assertEqual(raised.exception.diagnostic['source_span']['line'], 2)

    def test_matrix_work_budget_is_charged_before_multiplication(self):
        parent = TensorArtifact.from_arrays({'A': np.ones((10, 10), np.float32)})
        # Reading operands fits; the 1,000-operation product cannot fit.
        with self.assertRaisesRegex(EditError, 'operation budget'):
            plan(source(parent, 'A@=parent.A;'), parent=parent, limits=Limits(max_operations=500))

    def test_new_shorthand_does_not_extend_legacy_profile(self):
        parent = TensorArtifact.from_arrays({'A': np.ones((2, 2), np.float32)})
        for body in ('A[:,:]/=2;', 'A[:,:]@=[[1,0],[0,1]];'):
            with self.subTest(body=body), self.assertRaisesRegex(EditError, 'requires numeric=exact_to_storage'):
                plan(source(parent, body, profile='native_numpy_v1'), parent=parent)

    def test_comments_still_work_and_new_operators_are_single_tokens(self):
        parent = TensorArtifact.from_arrays({'A': np.ones((2, 2), np.float32)})
        a, _ = run(parent, 'A/=2;// division is not a comment\nA@=eye(2); # matrix update\n')
        np.testing.assert_array_equal(a.arrays()['A'], np.full((2, 2), 0.5))


if __name__ == '__main__':
    unittest.main()
