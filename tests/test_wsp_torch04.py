"""Tiny frozen Torch projection fixtures. No external model, training or benchmark."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from skillforge.wsp_editor import apply, plan
from skillforge.wsp_torch import ProjectionHost


@unittest.skipIf(torch is None, 'optional PyTorch unavailable')
class ProjectionTests(unittest.TestCase):
    def setUp(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = torch.nn.ModuleDict({'down_proj': torch.nn.Linear(3, 2, bias=False)})
                self.register_buffer('offset', torch.zeros(2))
                self.mode = 'once'

            def forward(self, x):
                y = self.mlp.down_proj(x)
                if self.mode == 'error':
                    raise RuntimeError('fixture failure')
                if self.mode == 'twice':
                    return y + self.mlp.down_proj(x)
                return y + self.offset

        self.model = Block()
        self.linear = self.model.mlp.down_proj
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[1., 0, 0], [0, 1, 0]]))
        self.linear.eval()
        self.host = self.make_host()
        self.x = torch.tensor([[[0., 1, 0], [1, 0, 0]], [[0, 0, 1], [1, 1, 0]]])
        self.src = f'''wspl 0.4;
            target model=artifact("bank",sha256="{self.host.parent.sha256}");
            site down=linear(down_proj,layout=out_in);
            let r=solve_readout(observe(down.input,"targets"),observe(down.input,"keep"));
            edit model as edited mode=fixed {{
                write down {{ read=r; emit=[-1,1]; strength=1; }}
            }}'''

    def make_host(self):
        return ProjectionHost(self.model, {'down_proj': 'mlp.down_proj'},
                              runtime_id='fixture-v1', declared_stateless=True)

    def edit(self):
        caps = {k: self.host.capture('down_proj', self.x, position=i)['input']
                for k, i in [('targets', -1), ('keep', 0)]}
        base = self.host.parent
        return apply(plan(self.src, parent=base, captures=caps), parent=base, expected_parent_id=base.sha256)

    def test_capture_plan_functional_forward_and_restore(self):
        original = self.linear.weight
        baseline = self.model(self.x)
        edited = self.edit()
        output = self.host.forward(edited, self.x)
        torch.testing.assert_close(output[:, 0], baseline[:, 0])
        torch.testing.assert_close(output[:, 1], baseline[:, 1] + torch.tensor([-1., 1.]))
        torch.testing.assert_close(self.model(self.x), baseline)
        self.assertIs(self.linear.weight, original)
        self.assertFalse(output.requires_grad)
        self.assertTrue(self.model.training)
        self.assertFalse(self.linear.training)
        self.assertFalse(self.linear._forward_hooks)

    def test_all_positions_and_shapes(self):
        captures = self.host.capture('down_proj', self.x, position='all')
        np.testing.assert_array_equal(captures['output']['rows'], self.x[:, :, :2].reshape(-1, 2).numpy())
        self.assertEqual(captures['input']['context'], captures['output']['context'])
        with self.assertRaisesRegex(ValueError, 'position'):
            self.host.capture('down_proj', self.x, position=3)
        self.assertFalse(self.linear._forward_hooks)

    def test_temporary_direction_with_controls(self):
        baseline = self.model(self.x)
        report = self.host.probe('down_proj', self.x, [-1, 1])
        self.assertEqual(report['status'], 'OBSERVED_EFFECT')
        self.assertEqual(report['effect']['max_abs'], 1)
        self.assertEqual(report['forward_calls'], 4)
        self.assertTrue(all(report['controls'].values()))
        torch.testing.assert_close(self.model(self.x), baseline)
        self.assertFalse(self.linear._forward_hooks)
        self.assertEqual(self.host.probe('down_proj', self.x, [1])['status'], 'INVALID')

    def test_error_restores_hook_and_parameter(self):
        revised = self.edit()
        weight = self.linear.weight
        self.model.mode = 'error'
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            self.host.capture('down_proj', self.x, position=0)
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            self.host.forward(revised, self.x)
        self.assertIs(self.linear.weight, weight)
        self.assertFalse(self.linear._forward_hooks)
        self.assertTrue(self.model.training)
        self.assertFalse(self.linear.training)
        self.model.mode = 'twice'
        with self.assertRaisesRegex(ValueError, 'one positional'):
            self.host.capture('down_proj', self.x, position=0)
        self.assertFalse(self.linear._forward_hooks)

    def test_rejects_stale_upstream_state_and_mismatched_runtime(self):
        self.model.offset[0] = 1
        with self.assertRaisesRegex(ValueError, 'stale model'):
            self.host.capture('down_proj', self.x, position=0)
        with self.assertRaisesRegex(ValueError, 'different model'):
            self.make_host().forward(self.host.parent, self.x)

    def test_rejects_aliases_and_wrong_dtype(self):
        self.model.other = self.linear
        with self.assertRaisesRegex(ValueError, 'aliased'):
            self.make_host()
        del self.model.other
        self.model.half()
        with self.assertRaisesRegex(ValueError, 'FP32'):
            self.make_host()

    def test_wrong_layout_rejected(self):
        with self.assertRaisesRegex(ValueError, 'out_in'):
            plan(self.src.replace('out_in', 'in_out'), parent=self.host.parent)

    def test_native_low_precision_snapshot_capture_and_substitution(self):
        for dtype, name in [(torch.bfloat16, 'bf16'), (torch.float16, 'f16')]:
            with self.subTest(storage=name):
                model = self.model.to(dtype=dtype)
                host = ProjectionHost(model, {'down_proj': 'mlp.down_proj'}, runtime_id='low-v1',
                                      declared_stateless=True, storage=name)
                x = self.x.to(dtype)
                original = model(x)
                caps = {k: host.capture('down_proj', x, position=i)['input']
                        for k, i in [('targets', -1), ('keep', 0)]}
                src = self.src.replace(self.host.parent.sha256, host.parent.sha256)
                src = src.replace('0.4;', f'0.4; precision compute=f32 storage={name};')
                staged = plan(src, parent=host.parent, captures=caps)
                edited = apply(staged, parent=host.parent, expected_parent_id=host.parent.sha256)
                result = host.forward(edited, x)
                self.assertEqual(result.dtype, dtype)
                self.assertTrue(torch.equal(original[:, 0], result[:, 0]))
                self.assertTrue(torch.equal(original, model(x)))
                self.assertFalse(torch.equal(original, result))

    def test_bf16_rounding_matches_torch_on_fp32_inputs(self):
        from skillforge.wsp_precision import cast
        values = np.random.default_rng(42).normal(size=4096).astype(np.float32)
        reference = torch.from_numpy(values).bfloat16().float().numpy()
        np.testing.assert_array_equal(cast(values, 'bf16'), reference)
