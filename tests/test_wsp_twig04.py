"""Synthetic conformance fixtures for the 0.4 language and its numerical boundary."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from skillforge.wsp_artifact import TensorArtifact, canonical
from skillforge.wsp_composition import compose
from skillforge.wsp_contracts import assess
from skillforge.wsp_editor import EditError, EditPlan, apply, plan, plan_and_apply
from skillforge.wsp_geometry import InfeasibleReadout, feasibility, solve_readout, whiten
from skillforge.wsp_representation import capture
from skillforge.wsp_values import Limits

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples' / 'twig04'
SOURCE = (EXAMPLES / 'selective.wspl').read_text(encoding='utf-8')


class GeometryTests(unittest.TestCase):
    def test_minimum_norm_with_redundant_rows(self):
        solution = solve_readout([[1, 1, 1, 0], [1, 1, 1, 0]], [[1, 0, 0, 0], [2, 0, 0, 0]])
        np.testing.assert_allclose(solution.vector, [0, .5, .5, 0], atol=1e-14)
        d = solution.diagnostics
        self.assertEqual(d['protected_rank'], 1)
        self.assertAlmostEqual(d['free_energy_fraction'], 2/3)
        self.assertLess(d['protected_leakage'], d['tolerance'])

    def test_conflicts_are_not_silently_relaxed(self):
        for target, avoid in [([[3, 3]], [[1, 1]]), ([[1, 0], [2, 0]], [[0, 1]]),
                              ([[0, 0]], [[0, 0]]), ([[1, 2]], [[1, 0], [0, 1]])]:
            with self.subTest(target=target), self.assertRaises(InfeasibleReadout):
                solve_readout(target, avoid)

    def test_large_readout_cost_is_visible(self):
        d = solve_readout([[1, .00001]], [[1, 0]]).diagnostics
        self.assertLess(d['free_energy_fraction'], 1.1e-10)
        self.assertAlmostEqual(d['readout_norm'], 1e5)

    def test_feasibility_for_distinct_sites(self):
        reports = feasibility({'a': ([[1, 0]], [[1, 0]]), 'b': ([[1, 0]], [[0, 1]])})
        self.assertEqual(reports['a']['status'], 'INFEASIBLE')
        self.assertEqual(reports['b']['status'], 'FEASIBLE')
        self.assertEqual(reports['b']['free_energy_fraction'], 1)

    def test_whitening_matches_diagonal_covariance(self):
        result = whiten(np.ones(3), [[1, 0, 0], [-1, 0, 0]], 1)
        np.testing.assert_allclose(result, [1/np.sqrt(2), 1, 1])
        with self.assertRaises(ValueError):
            whiten(np.ones(3), [[1, 0, 0]], 0)


class TwigTests(unittest.TestCase):
    def setUp(self):
        self.base = TensorArtifact.dense([3, 2], ['linear'])
        self.caps = {k: capture(self.base, 'W1', 'input', rows, layout='in_out', context=k)
                     for k, rows in {'on': [[1, 0, 0], [1, 1, 0]], 'off': [[0, 1, 0], [0, 0, 1]]}.items()}

    def build(self, source=SOURCE):
        return plan(source, parent=self.base, captures=self.caps)

    def replay(self, staged):
        return apply(staged, parent=self.base, expected_parent_id=self.base.sha256)

    def test_example_replay_and_no_runtime_dependency(self):
        staged = self.build()
        d = staged.to_dict()
        self.assertEqual(d['contract_status'], 'UNEVALUATED')
        self.assertEqual(d['geometry']['parent_input_effects']['off']['max_abs'], 0)
        self.assertEqual(d['geometry']['solves'][0]['protected_rank'], 2)
        self.caps['off']['rows'][0][1] = 99
        candidate = self.replay(staged)
        self.assertEqual(candidate.graph, self.base.graph)
        np.testing.assert_array_equal(candidate.arrays()['W1'], [[-.5, .5], [0, 0], [0, 0]])
        self.assertTrue(np.all(self.base.arrays()['W1'] == 0))
        self.assertEqual(candidate.trace([1, 2, 3], semantics='numpy_f32')['y'], [-.5, .5])

    def test_exact_edit_and_geometry_interoperate_in_both_layouts(self):
        for layout in ('in_out', 'out_in'):
            src = SOURCE.replace('in_out', layout).replace('write head', 'b1[0] = 1/4; write head')
            base = TensorArtifact.dense([3, 2], ['linear'], layout=layout)
            caps = {k: dict(c, layout=layout, parent_id=base.sha256) for k, c in self.caps.items()}
            _, edited = plan_and_apply(src, captures=caps)
            np.testing.assert_array_equal(edited.trace([1, 0, 1], semantics='numpy_f32')['y'], [-.25, .5])

    def test_typed_algebra_and_output_direction(self):
        self.caps['plus'] = capture(self.base, 'W1', 'output', [[3, 4]], layout='in_out', context='a')
        src = SOURCE.replace('solve_readout(on, off)', 'normalize(reject(contrast(on, off), subspace(off)))')
        src = src.replace('edit base', '''let direction = normalize(mean(observe(head.output, "plus")));
                                         edit base''').replace('[-1, 1]', 'direction')
        np.testing.assert_allclose(self.replay(self.build(src)).arrays()['W1'][0], [.3, .4])

    def test_projection_size_and_raw_parent_slice_under_default_limits(self):
        matrix = np.eye(576, dtype=np.float32)
        parent = TensorArtifact.from_arrays({'Wo': matrix})
        caps = {k: capture(parent, 'Wo', 'input', rows, layout='out_in', context=k)
                for k, rows in [('on', matrix[:3]), ('off', matrix[3:6])]}
        src = f'''wspl 0.4; target base=artifact("fixture",sha256="{parent.sha256}");
                  site output=linear(Wo,layout=out_in);
                  let u=solve_readout(observe(output.input,"on"),observe(output.input,"off"));
                  edit base as revised mode=fixed {{
                      write output {{ read=u; emit=parent.Wo[42,:]; strength=1/8; }}
                  }}'''
        staged = plan(src, parent=parent, captures=caps)
        edited = apply(staged, parent=parent, expected_parent_id=parent.sha256)
        expected = matrix.copy()
        expected[42, :3] = .125
        np.testing.assert_array_equal(edited.arrays()['Wo'], expected)

    def test_project_and_whiten_in_source(self):
        src = SOURCE.replace('solve_readout(on, off)', 'whiten(project(mean(on), subspace(off)), off, 1)')
        u = self.build(src).to_dict()['geometry']['writes'][0]['read']
        np.testing.assert_allclose(u, whiten([0., .5, 0.], self.caps['off']['rows'], 1), atol=1e-14)

    def test_conflict_receipt_includes_span(self):
        self.caps['on']['rows'] = [[0, 1, 0]]
        with self.assertRaises(EditError) as ex:
            self.build()
        d = ex.exception.diagnostic
        self.assertEqual(d['status'], 'INFEASIBLE')
        self.assertEqual(d['geometry']['free_target_rank'], 0)
        self.assertGreater(d['source_span']['line'], 0)

    def test_final_effects_include_later_raw_writes(self):
        src = SOURCE.replace('strength = 1/2;\n    }', 'strength = 1/2;\n    } W1[2,0]=4;')
        d = self.build(src).to_dict()
        self.assertEqual(d['geometry']['parent_input_effects']['off']['max_abs'], 4)

    def test_rounding_away_a_valid_update_is_reported(self):
        src = SOURCE.replace('write head', 'W1[0,:]=1; write head').replace('1/2;', '1e-10;')
        write = self.build(src).to_dict()['geometry']['writes'][0]
        self.assertEqual(write['changed'], 0)
        self.assertEqual(write['rounded'], 2)
        self.assertGreater(write['storage_error_norm'], 0)

    def test_rejects_unbound_or_malformed_capture(self):
        for change in [dict(parent_id='stale'), dict(port='output'), dict(tensor='W2'),
                       dict(layout='out_in'), dict(rows=[[1]]), dict(rows=[]),
                       dict(rows=[[1, np.nan, 0]]), dict(rows=[[1, np.inf, 0]])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan(SOURCE, captures=dict(self.caps, on=dict(self.caps['on'], **change)))
        with self.assertRaisesRegex(ValueError, 'unused'):
            plan(SOURCE, captures=dict(self.caps, extra=self.caps['on']))

    def test_invalid_programs(self):
        for old, new in [('0.4;', '0.3;'), ('let on', 'let head'), ('read = detector', 'read = on'),
                         ('emit = [-1, 1]', 'emit = detector'), ('emit = [-1, 1]', 'emit = [1]'),
                         ('emit = [-1, 1]', 'emit = arbitrary()'), ('strength = 1/2;', ''),
                         ('strength = 1/2;', 'strength = 1e40;'), ('read = detector', 'read = detector; read = detector'),
                         ('observe(head.input, "on")', '__import__("sys")'),
                         ('solve_readout(on, off)', 'normalize(contrast(on, on))'),
                         ('linear(W1, layout=in_out)', 'linear(W1, layout=out_in)'),
                         ('against base', 'against wrong'), ('>= 0.5', '>= 5'), ('within 0', 'within -1')]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.build(SOURCE.replace(old, new))

    def test_site_identity_checked_even_at_equal_width(self):
        src = '''wspl 0.4; target base=dense(widths=[2,2,2],activations=[linear,linear]);
                 site one=linear(W1,layout=in_out); site two=linear(W2,layout=in_out);
                 let v=mean(observe(one.input,"a"));
                 edit base as next mode=fixed { write two { read=v; emit=[1,0]; strength=1; } }'''
        base = TensorArtifact.dense([2, 2, 2], ['linear', 'linear'])
        cap = capture(base, 'W1', 'input', [[1, 0]], layout='in_out', context='a')
        with self.assertRaisesRegex(EditError, 'two.input'):
            plan(src, captures={'a': cap})

    def test_resource_checks(self):
        for budget in (Limits(max_statements=2), Limits(max_operations=10), Limits(max_elements=10)):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                plan(SOURCE, captures=self.caps, limits=budget)

    def test_replay_detects_diagnostic_and_capture_tampering(self):
        d = self.build().to_dict()
        d['geometry']['solves'][0]['readout_norm'] = 2.
        with self.assertRaisesRegex(ValueError, 'replay'):
            self.replay(EditPlan(canonical(d)))
        d = self.build().to_dict()
        d['captures']['on']['rows'][0][0] = 2.
        with self.assertRaises(ValueError):
            self.replay(EditPlan(canonical(d)))

    def evidence(self, staged):
        return dict(parent_id=self.base.sha256, candidate_id=staged.to_dict()['candidate_id'],
                    panels={'target': {'accuracy': {'a': [0, 1], 'b': [1, 1]}},
                            'protected': {'accuracy': {'c': [1, 1]}},
                            'swaps': {'paired_accuracy': {'d': [[1, 0], [1, 1]]}}})

    def test_contracts_check_both_members_and_regressions(self):
        staged = self.build()
        data = self.evidence(staged)
        self.assertEqual(assess(staged, data)['status'], 'PASS')
        data['panels']['protected']['accuracy']['c'] = [1, 0]
        data['panels']['swaps']['paired_accuracy']['d'][1][0] = 0
        result = assess(staged, data)
        self.assertFalse(result['universal_claim'])
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['rules'][1]['regressed'], 1)
        self.assertFalse(result['rules'][2]['passed'])

    def test_loss_contracts_use_lower_is_better_and_inclusive_bounds(self):
        staged = self.build(SOURCE.split('contract')[0] + '''contract revised against base {
            improve nll(text) >= .1; require nll(text) <= 2.9; preserve nll(text) within 0;
        }''')
        data = self.evidence(staged)
        data['panels']['text'] = {'nll': {'doc': [3, 2.9]}}
        self.assertEqual(assess(staged, data)['status'], 'PASS')

    def test_bad_evidence_rejected(self):
        staged = self.build()
        for bad in ({}, {'a': [1]}, {'a': [1, float('nan')]}, {'a': [.4, 1]}, {'a': [True, 0]}):
            data = self.evidence(staged)
            data['panels']['target']['accuracy'] = bad
            with self.assertRaises(ValueError):
                assess(staged, data)
        with self.assertRaises(ValueError):
            assess(staged, dict(self.evidence(staged), candidate_id='old'))

    def test_composition_replays_and_flags_overlap_and_cancellation(self):
        a = self.build()
        b = self.build(SOURCE.replace('1/2;', '-1/2;'))
        combined = compose(a, b, parent=self.base)
        d = combined.to_dict()
        self.assertEqual(self.replay(combined).sha256, self.base.sha256)
        self.assertEqual(d['overlap']['W1']['shared_changed_elements'], 2)
        self.assertAlmostEqual(d['overlap']['W1']['delta_cosine'], -1)
        self.assertEqual(d['max_abs_deviation_from_components_on_parent_inputs'],
                         [{'on': .5, 'off': 0}] * 2)
        self.assertEqual(len(d['contracts']), 6)
        self.assertEqual(d['contract_status'], 'UNEVALUATED')
        d['inputs'][0]['source'] += ' '
        with self.assertRaisesRegex(ValueError, 'replay'):
            self.replay(EditPlan(canonical(d)))

    def test_composition_rejects_raw_and_different_parent(self):
        a = self.build()
        with self.assertRaisesRegex(ValueError, 'rank-one'):
            compose(a, self.build(SOURCE.replace('write head', 'b1=0; write head')), parent=self.base)
        with self.assertRaisesRegex(ValueError, 'parent'):
            compose(a, a, parent=self.replay(a))

    def test_cli_roundtrip(self):
        def run(*args):
            return subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True, text=True)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'demo'
            run(EXAMPLES / 'demo.py', path)
            editor = ('-m', 'skillforge.wsp_editor')
            staged = path / 'cli.plan.json'
            run(*editor, 'plan', EXAMPLES / 'selective.wspl', '--captures', path / 'captures.json', '--output', staged)
            result = run(*editor, 'assess', staged, path / 'evidence.json', '--output', path / 'cli.check.json')
            self.assertEqual(json.loads(result.stdout)['status'], 'PASS')
            combined = path / 'sum.plan.json'
            run(*editor, 'compose', staged, staged, '--output', combined)
            run(*editor, 'apply', combined, '--output', path / 'sum.json')
            np.testing.assert_array_equal(TensorArtifact.load(path / 'sum.json').arrays()['W1'][0], [-1, 1])
