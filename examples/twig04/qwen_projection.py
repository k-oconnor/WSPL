"""Offline shape and precision check on one local Qwen matrix, using only synthetic rows."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from skillforge.wsp_editor import apply, plan
from skillforge.wsp_torch import ProjectionHost


def check(path, key):
    with safe_open(path, framework='pt', device='cpu') as checkpoint:
        weight = checkpoint.get_tensor(key + '.weight').clone()
        bias = checkpoint.get_tensor(key + '.bias').clone() if key + '.bias' in checkpoint.keys() else None
    if weight.dtype != torch.bfloat16:
        raise ValueError('expected native BF16 weights')
    height, width = weight.shape
    layer = torch.nn.Linear(width, height, bias=bias is not None, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.copy_(weight)
        if bias is not None:
            layer.bias.copy_(bias)
    model = torch.nn.Sequential(layer).eval().requires_grad_(False)
    host = ProjectionHost(model, {'W': '0'}, storage='bf16', runtime_id='projection-check/' + key,
                          declared_stateless=True)
    inputs = torch.eye(4, width, dtype=torch.bfloat16)
    pos = host.capture('W', inputs[:2], position='all')
    neg = host.capture('W', inputs[2:], position='all')
    source = f'''wspl 0.4;
    precision compute=f32 storage=bf16;
    target base=artifact("projection",sha256="{host.parent.sha256}");
    site h=linear(W,layout=out_in);
    fn detector(a,b) precision=f64 {{ return solve_readout(a,b); }}
    fn direction(a,b) precision=f32 {{ return normalize(contrast(a,b)); }}
    let u=detector(observe(h.input,"on"),observe(h.input,"off"));
    let v=direction(observe(h.output,"yes"),observe(h.output,"no"));
    edit base as revised mode=fixed {{
        write h {{ read=u; emit=v; strength=1/64; }}
    }}'''
    captures = {'on': pos['input'], 'off': neg['input'], 'yes': pos['output'], 'no': neg['output']}
    staged = plan(source, parent=host.parent, limits=host.limits, captures=captures)
    candidate = apply(staged, parent=host.parent, expected_parent_id=host.parent.sha256)
    write = staged.to_dict()['geometry']['writes'][0]
    stored = torch.from_numpy(candidate.arrays()['W'])
    # Independent storage reference. The synthetic minimum-norm detector is [1,1,0,...].
    expected = weight.clone()
    expected[:, :2] = (weight[:, :2].float() + torch.tensor(write['emit'])[:, None] / 64).bfloat16()
    assert torch.equal(expected.float(), stored)
    changes = host.forward(candidate, inputs).float() - model(inputs).float()
    assert (changes[:2].norm(dim=1) > 0).all() and not changes[2:].any()
    assert torch.equal(layer.weight, weight)
    return dict(site=key, shape=list(weight.shape), parameters=weight.numel(),
                plan_id=staged.sha256, parent_id=host.parent.sha256, candidate_id=candidate.sha256,
                changed=write['changed'], lost_updates=write['lost_updates'],
                delta_norms=changes.norm(dim=1).tolist(), reference_matches=True,
                original_unchanged=True, synthetic_rows=4, benchmark_queries=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--site', default='model.layers.0.mlp.down_proj')
    args = parser.parse_args()
    print(json.dumps(check(args.checkpoint, args.site), indent=2))
