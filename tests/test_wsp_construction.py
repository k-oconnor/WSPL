"""Construction controls and automatic placement on fixed dense networks."""
from fractions import Fraction
import unittest

import numpy as np

from skillforge.wsp_artifact import TensorArtifact
from skillforge.wsp_editor import apply, plan
from skillforge.wsp_values import Limits


def compile_edit(body, *, circuit='', layout='in_out', widths=(2, 6, 6, 2),
                 limits=Limits(), profile='exact_to_storage'):
    activations = ['relu'] * (len(widths)-2) + ['linear']
    parent = TensorArtifact.dense(list(widths), activations, layout=layout)
    source = (f'wspl 0.2; target base=artifact("parent",sha256="{parent.sha256}");'
              f'{circuit} edit base as candidate mode=fixed numeric={profile} {{ {body} }}')
    receipt = plan(source, parent=parent, limits=limits)
    return apply(receipt, parent=parent, expected_parent_id=parent.sha256), receipt.to_dict()


class ConstructionTests(unittest.TestCase):
    def test_integer_coordinates_scoped_snapshots_and_branches(self):
        candidate, _ = compile_edit("""
        for i in range(6) {
          let row=floordiv(i,3); let col=i%3;
          if row==0 and col!=2 { b1[i]=1; } else { b1[i]=2; }
        }
        let before=b1; b1=0;
        if not (mod(-7,3)!=2 or floordiv(7,-3)!=-3) { b2=before; }
        if 1==1 or floordiv(1,0)>0 { b3[0]=mod(7,-3); }
        """)
        np.testing.assert_array_equal(candidate.arrays()['b2'], [1,1,2,2,2,2])
        self.assertEqual(candidate.arrays()['b3'][0], -2)

    def test_invalid_construction(self):
        for body in ['let a=1; let a=2;', 'let W1=0;', 'if 1==1 { let a=1; } b1[0]=a;',
                     'b1[0]=mod(1/2,2);', 'b1[0]=floordiv(1,0);', 'if b1==0 { b1=2; }',
                     'let a=1; for a in range(2) { b1[a]=1; }']:
            with self.subTest(body=body), self.assertRaises(ValueError):
                compile_edit(body)
        for body in ['if 1==1 { b1[0]=0; }', 'let a=1;']:
            with self.assertRaisesRegex(ValueError, 'requires exact'):
                compile_edit(body, profile='native_numpy_v1')

    def test_budgets_count_selected_statements_and_live_locals(self):
        with self.assertRaisesRegex(ValueError, 'statement expansion'):
            compile_edit('if 0==0 { let a=2; b1[0]=a; }', limits=Limits(max_statements=2))
        with self.assertRaisesRegex(ValueError, 'local binding element budget'):
            compile_edit('let a=zeros(90); let b=a;', limits=Limits(max_elements=100))
        compile_edit('for i in range(2) { let a=zeros(90); }', limits=Limits(max_elements=100))

    def test_auto_routes_signed_inputs_and_affine_intermediates(self):
        circuit = 'circuit C(a:Real,b:Real)->(u:Real) { v=a-2; p=relu(v+b); u=p+a; }'
        place = 'place C(a=x[0],b=x[1]) at auto {u=y[0];} writes=replace_producers;'
        for layout in ['in_out', 'out_in']:
            candidate, receipt = compile_edit(place, circuit=circuit, layout=layout,
                                              widths=(2, 8, 8, 8, 2))
            for a in [-4, 0, 5]:
                for b in [-7, 0, 4]:
                    y = candidate.trace([Fraction(a), Fraction(b)])['y']
                    self.assertEqual(y, [max(0, a-2+b)+a, 0])
            allocated = receipt['placements'][0]['allocated']
            self.assertIn('negative relay', [node['role'] for node in allocated])
            locations = [tuple(node['location']) for node in allocated]
            self.assertEqual(len(locations), len(set(locations)))

    def test_auto_equals_explicit_and_skips_connected_or_reserved_slots(self):
        circuit = 'circuit C(a:Real)->(u:Real) { p=relu(a); u=p; }'
        prefix = 'W1[0,0]=4; b1[1]=2; W2[2,1]=3;'
        def placement(i, manual=False):
            mapping = f'{{p=h1[{3+i}];u=y[{i}];}}' if manual else f'auto {{u=y[{i}];}}'
            return f'place C(a=x[0]) at {mapping} writes=replace_producers;'
        auto, _ = compile_edit(prefix+placement(0)+placement(1), circuit=circuit, widths=(2,6,2))
        manual, _ = compile_edit(prefix+placement(0, True)+placement(1, True), circuit=circuit,
                                 widths=(2,6,2))
        self.assertEqual(auto.sha256, manual.sha256)

    def test_mixed_depth_inputs_share_relays_without_erasing_live_path(self):
        circuit = 'circuit Mix(a:Real,b:Real)->(u:Real,v:Real) { u=a+b; v=b-a; }'
        body = ('W1[1,0]=2; W2[0,0]=1;'
                'place Mix(a=x[0],b=h2[0]) at auto {u=y[0];v=y[1];} writes=replace_producers;')
        candidate, receipt = compile_edit(body, circuit=circuit)
        allocated = receipt['placements'][0]['allocated']
        self.assertEqual(len(allocated), 4)
        for a, b in [(-4,2), (4,-2), (-2,-1)]:
            expected = [a + max(0,2*b), max(0,2*b) - a]
            for semantics in ['numpy_f32', 'real_graph']:
                self.assertEqual(candidate.trace([a,b], semantics=semantics)['y'], expected)

    def test_failure_for_width_depth_collisions_and_missing_anchors(self):
        circuit = 'circuit C(a:Real)->(u:Real) { p=relu(a); u=p+a; }'
        for arguments, mapping in [('a=x[0]', 'u=y[0];'), ('a=h1[0]', 'u=y[0];'),
                                   ('a=x[0]', ''), ('a=h1[0]', 'p=h1[0];u=y[0];')]:
            with self.subTest(arguments=arguments, mapping=mapping), self.assertRaises(ValueError):
                compile_edit(f'place C({arguments}) at auto {{{mapping}}} writes=replace_producers;',
                             widths=(2,1,2), circuit=circuit)
