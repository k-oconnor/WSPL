"""Conformance checks for Twig precision, local functions and packed banks."""
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import numpy as np

from skillforge.wsp_artifact import TensorArtifact, inspect
from skillforge.wsp_composition import compose
from skillforge.wsp_contracts import assess
from skillforge.wsp_editor import EditPlan, apply, plan, plan_and_apply, resolve_parent
from skillforge.wsp_precision import cast, round_fraction
from skillforge.wsp_representation import capture
from skillforge.wsp_values import Limits


def program(body, *, precision='compute=f32 storage=bf16', functions=''):
    return f'''wspl 0.4; precision {precision};
        target base=dense(widths=[2,2],activations=[linear]);
        {functions}
        edit base as c mode=fixed {{ {body} }}'''


class PrecisionTests(unittest.TestCase):
    def test_even_ties_and_subnormals(self):
        for name, bits, low in [('bf16', 7, -126), ('f16', 10, -14), ('f32', 23, -126), ('f64', 52, -1022)]:
            step = Fraction(1, 2**bits)
            tiny = Fraction(1, 2**(bits-low))
            for x, expected in [(1 + step/2, 1), (1 + 3*step/2, 1 + 2*step),
                                (tiny/2, 0), (tiny*3/2, tiny*2), (-tiny, -tiny)]:
                with self.subTest(name=name, x=x):
                    self.assertEqual(round_fraction(x, name), expected)
                    self.assertEqual(float(cast(float(x), name)), float(expected))

    def test_bf16_avoids_double_rounding(self):
        x = 1 + 2**-8 + 2**-30
        self.assertEqual(float(cast(x, 'bf16')), 1 + 2**-7)
        self.assertEqual(float(cast(np.float32(x), 'bf16')), 1)
        _, candidate = plan_and_apply(program('b1[0]=1+1/256+1/1073741824;', precision='storage=bf16'))
        self.assertEqual(candidate.arrays()['b1'][0], 1 + 2**-7)

    def test_function_override_and_program_default(self):
        funcs = '''fn reduced(x) precision=bf16 { return (x+1/256)-x; }
                   fn normal(x) { return (x+1/256)-x; }
                   fn nested(x) precision=f64 { return reduced(x) + normal(x); }'''
        src = program('b1=[reduced(1),nested(1)]; W1[0,1]=(1+1/256)-1;', functions=funcs)
        staged, c = plan_and_apply(src)
        self.assertEqual(staged.to_dict()['precision']['functions']['reduced'], 'bf16')
        np.testing.assert_array_equal(c.arrays()['b1'], [0, 1/256])
        self.assertEqual(c.arrays()['W1'][0, 1], 1/256)

    def test_function_can_retain_small_difference(self):
        src = program('b1=[delta(1),(1+1/33554432)-1];', precision='compute=f32',
                      functions='fn delta(x) precision=f64 { return (x+1/33554432)-x; }')
        _, c = plan_and_apply(src)
        np.testing.assert_array_equal(c.arrays()['b1'], [2**-25, 0])

    def test_reserved_legacy_and_function_failures(self):
        for src in (program('').replace('0.4;', '0.3;'), program('', precision='compute=abc'),
                    program('', precision='storage=f64'), program('', precision='compute=f32 compute=f16'),
                    program('', precision=''), program('').replace('widths=', 'storage=f16,widths='),
                    program('b1=f(1);', functions='fn f(a) { return f(a); }'),
                    program('b1=f();', functions='fn f(a) { return a; }'),
                    program('b1=f(1);', functions='fn f(a) { return __import__("os"); }'),
                    program('b1=1;', functions='fn f(a,a) { return a; }'),
                    program('b1=1;', functions='fn mean(x) { return x; }')):
            with self.subTest(src=src), self.assertRaises(ValueError):
                plan(src)

    def test_circuit_precision_does_not_escape(self):
        src = program('place Half(a=x[0]) at auto { score=y[0]; } writes=replace_producers; b1[1]=1/3;',
                      precision='compute=f64 storage=f32',
                      functions='circuit Half(a:Real) -> (score:Real) precision=bf16 {score=a/3;}')
        staged, c = plan_and_apply(src)
        self.assertEqual(staged.to_dict()['placements'][0]['precision'], 'bf16')
        self.assertEqual(c.arrays()['W1'][0, 0], 171/512)
        self.assertEqual(c.arrays()['b1'][1], np.float32(1/3))

    def test_storage_rounds_on_every_write(self):
        _, c = plan_and_apply(program('b1=1; b1+=1/256; b1+=1/256;'))
        np.testing.assert_array_equal(c.arrays()['b1'], [1, 1])
        self.assertEqual(inspect(c, tensor='b1')['page']['values'][0]['bits'], '3f80')
        self.assertEqual(c.storage, 'bf16')

    def test_storage_overflow_is_rejected(self):
        for fmt, number in [('f16', '65520'), ('bf16', '4e38')]:
            with self.subTest(fmt=fmt), self.assertRaisesRegex(ValueError, 'overflow'):
                plan(program('W1=' + number + ';', precision='storage=' + fmt))

    def test_plan_roundtrip_and_native_bits(self):
        for fmt in ('bf16', 'f16'):
            staged, c = plan_and_apply(program('W1[1,0]=1/3; b1=-2;', precision='storage='+fmt))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)
                c.save(path / 'artifact.json')
                staged.save(path / 'plan.json')
                loaded = EditPlan.load(path / 'plan.json')
                base = resolve_parent(loaded.to_dict())
                replay = apply(loaded, parent=base, expected_parent_id=base.sha256)
                self.assertEqual(TensorArtifact.load(path / 'artifact.json').sha256, replay.sha256)
                bad = c.to_dict()
                bad['tensors']['W1']['data'] = 'AAAA'
                with self.assertRaises(ValueError):
                    TensorArtifact(bad)

    def test_geometry_precision_and_lost_updates(self):
        src = program('W1=1; write h { read=u; emit=[1,1]; strength=1/1024; }', functions='''
             site h=linear(W1,layout=in_out);
             fn fit(on,off) precision=f64 { return solve_readout(on,off); }
             let u=fit(observe(h.input,"one"),observe(h.input,"two"));''')
        parent = TensorArtifact.dense([2,2], ['linear'], storage='bf16')
        caps = {key: capture(parent, 'W1', 'input', [row], layout='in_out', context=key)
                for key, row in [('one', [1,0]), ('two', [0,1])]}
        receipt = plan(src, captures=caps).to_dict()['geometry']
        self.assertEqual(receipt['solves'][0]['precision'], 'f64')
        self.assertEqual(receipt['writes'][0]['compute'], 'f32')
        self.assertEqual(receipt['writes'][0]['storage'], 'bf16')
        self.assertEqual(receipt['writes'][0]['lost_updates'], 2)
        self.assertEqual(receipt['writes'][0]['pre_storage_changed'], 2)
        self.assertEqual(receipt['writes'][0]['pre_storage_relative_error'], 0)
        self.assertEqual(receipt['writes'][0]['changed'], 0)
        self.assertEqual(receipt['writes'][0]['relative_error'], 1)
        self.assertIsNone(receipt['writes'][0]['delta_cosine'])

    def test_bf16_composition_and_assessment(self):
        src = program('write h {read=[1,0]; emit=[1,0]; strength=1/3;}',
                      functions='site h=linear(W1,layout=in_out);') + ' contract c against base { require accuracy(dev) >= 1; }'
        a = plan(src)
        parent = resolve_parent(a.to_dict())
        combined = compose(a, a, parent=parent)
        c = apply(combined, parent=parent, expected_parent_id=parent.sha256)
        self.assertEqual(c.storage, 'bf16')
        self.assertEqual(c.arrays()['W1'][0,0], 171/256)
        result = assess(combined, dict(parent_id=parent.sha256, candidate_id=c.sha256,
                        panels={'dev': {'accuracy': {'1': [0,1]}}}))
        self.assertEqual(result['status'], 'PASS')

    def test_external_bank_replays_without_inline_matrices(self):
        a = np.zeros((1024, 1024), dtype=np.float32)
        parent = TensorArtifact.packed_arrays({'W': a}, graph={'kind':'opaque','label':'test'}, storage='bf16')
        src = f'''wspl 0.4; precision storage=bf16;
              target b=artifact("bank",sha256="{parent.sha256}");
              site h=linear(W,layout=out_in);
              edit b as c mode=fixed {{write h {{read=full([1024],1); emit=full([1024],1); strength=1/2;}}}}'''
        with self.assertRaisesRegex(ValueError, 'element limit'):
            plan(src, parent=parent)
        staged = plan(src, parent=parent, limits=Limits(max_elements=a.size))
        self.assertLess(len(staged._text), 30000)
        with self.assertRaisesRegex(ValueError, 'original bank'):
            resolve_parent(staged.to_dict())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bank.json'
            parent.save(path)
            c = apply(staged, parent=TensorArtifact.load(path), expected_parent_id=parent.sha256)
            self.assertTrue(np.all(c.arrays()['W'] == .5))

    def test_storage_mismatch_for_pinned_parent(self):
        parent = TensorArtifact.dense([2,2], ['linear'])
        src = f'wspl 0.4; precision storage=bf16; target base=artifact("bank",sha256="{parent.sha256}");'
        with self.assertRaisesRegex(ValueError, 'storage differ'):
            plan(src, parent=parent)
