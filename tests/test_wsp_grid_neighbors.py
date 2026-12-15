import unittest

import numpy as np

from skillforge.wsp_artifact import TensorArtifact
from skillforge.wsp_editor import EditError, apply, plan, plan_and_apply
from skillforge.wsp_values import Limits


def program(body, *, version='0.3', declarations='', profile='exact_to_storage'):
    return (f'wspl {version}; target base=dense(widths=[6,6],activations=[linear]); '
            f'{declarations} edit base as candidate mode=fixed numeric={profile} {{ {body} }}')


class GridNeighborTests(unittest.TestCase):
    def test_rectangular_grid_matches_reference_and_replays(self):
        offsets = 'const diagonal=[[-1,-1],[-1,1],[1,-1],[1,1]];'
        loop = 'for r,c,rr,cc in grid_neighbors(2,3,diagonal) { W1[3*rr+cc,3*r+c]=-1; }'
        parent = TensorArtifact.dense([6,6], ['linear'])
        staged = plan(program(loop, declarations=offsets), parent=parent)
        actual = apply(staged, parent=parent, expected_parent_id=parent.sha256)
        expected = np.zeros((6,6))
        for source, target in np.ndindex(expected.shape):
            if abs(source//3 - target//3) == 1 and abs(source%3 - target%3) == 1:
                expected[source,target] = -1
        np.testing.assert_array_equal(actual.arrays()['W1'], expected)
        self.assertEqual(staged.to_dict()['resources']['loop_iterations'], 24)

    def test_order_duplicates_and_scope(self):
        loop = '''
        let height=1; let steps=[[0,1],[0,0],[0,1]];
        for r,c,rr,cc in grid_neighbors(height,2,steps) {
          let digit=1+2*c+cc;
          b1[0]=10*b1[0]+digit;
        }
        let cc=b1[0]; b1[1]=cc;
        '''
        # Cell zero visits columns 1,0,1. Cell one only visits itself.
        _, candidate = plan_and_apply(program(loop))
        np.testing.assert_array_equal(candidate.arrays()['b1'][:2], [2124, 2124])

    def test_bounds_are_charged_before_expansion(self):
        body = 'for r,c,rr,cc in grid_neighbors(2,3,[[99,99]]) { b1[999]=1; }'
        receipt = plan(program(body), limits=Limits(max_loop_iterations=6)).to_dict()
        self.assertEqual(receipt['writes'], [])
        with self.assertRaisesRegex(EditError, 'loop budget'):
            plan(program(body), limits=Limits(max_loop_iterations=5))
        nested = 'for outer in range(2) { '+body+' }'
        with self.assertRaisesRegex(EditError, 'loop budget'):
            plan(program(nested), limits=Limits(max_loop_iterations=13))

    def test_mutating_source_tensor_does_not_change_pending_neighbors(self):
        body = '''
        W1[0,1]=1;
        for r,c,rr,cc in grid_neighbors(1,3,W1[0:1,0:2]) {
          W1[0,1]=0;
          b1[cc]+=1;
        }
        '''
        _, candidate = plan_and_apply(program(body))
        np.testing.assert_array_equal(candidate.arrays()['b1'], [0,1,1,0,0,0])

    def test_rejects_invalid_arguments_and_coordinate_bindings(self):
        for args in ('0,2,[[0,0]]', '2,1/2,[[0,0]]', '2,2,[0,1]', '2,2,[[0]]',
                     '2,2,[[0,1/2]]', '2,2,[[0,0]],3'):
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(program(f'for r,c,rr,cc in grid_neighbors({args}) {{}}'))
        for body in (
            'for r,c,r,cc in grid_neighbors(1,1,[[0,0]]) {}',
            'let r=0; for r,c,rr,cc in grid_neighbors(1,1,[[0,0]]) {}',
            'for r,c,rr,cc in grid_neighbors(1,1,[[0,0]]) { let c=1; }',
            'for r,c,rr,cc in grid_neighbors(1,1,[[0,0]]) {} b1[0]=rr;',
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                plan(program(body))

    def test_version_and_numeric_profile(self):
        body = 'for r,c,rr,cc in grid_neighbors(1,1,[[0,0]]) {}'
        with self.assertRaisesRegex(ValueError, 'requires wspl 0.3'):
            plan(program(body, version='0.2'))
        self.assertEqual(plan(program(body, version='0.4')).to_dict()['candidate_id'],
                         plan(program(body)).to_dict()['candidate_id'])
        with self.assertRaisesRegex(ValueError, 'version'):
            plan(program(body, version='0.5'))
        with self.assertRaisesRegex(ValueError, 'requires exact_to_storage'):
            plan(program(body, profile='native_numpy_v1'))
        old = 'for grid_neighbors in range(2) { b1[grid_neighbors]=1; }'
        self.assertEqual(plan(program(old)).to_dict()['candidate_id'],
                         plan(program(old, version='0.2')).to_dict()['candidate_id'])
