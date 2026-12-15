"""Offline full-model integration fixture. Synthetic token IDs only, no task or decoding."""
import argparse
import json
from pathlib import Path

import torch
from transformers import Qwen2ForCausalLM

from skillforge.wsp_editor import apply, plan
from skillforge.wsp_torch import ProjectionHost


class LastLogits(torch.nn.Module):
    def __init__(self, directory):
        super().__init__()
        self.lm = Qwen2ForCausalLM.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            attn_implementation='eager').requires_grad_(False)

    def forward(self, tokens):
        return self.lm(input_ids=tokens, use_cache=False).logits[:, -1, :]


def check(directory, device):
    model = LastLogits(directory).to(device).eval()
    site = 'lm.model.layers.0.mlp.down_proj'
    host = ProjectionHost(model, {'W': site}, storage='bf16', declared_stateless=True,
                          runtime_id='twig04-synthetic-qwen-last-logits-v1')
    tokens = torch.arange(16, 32, device=device).reshape(4, 4)
    with torch.inference_mode():
        original = model(tokens).clone()
    pos = host.capture('W', tokens[:2], position=-1)
    neg = host.capture('W', tokens[2:], position=-1)
    source = f'''wspl 0.4;
    precision compute=f32 storage=bf16;
    target base=artifact("layer0",sha256="{host.parent.sha256}");
    site h=linear(W,layout=out_in);
    fn fit(t,p) precision=f64 {{ return solve_readout(t,p); }}
    let u=fit(observe(h.input,"target"),observe(h.input,"protect"));
    let v=normalize(contrast(observe(h.output,"a"),observe(h.output,"b")));
    edit base as revised mode=fixed {{
        write h {{read=u; emit=v; strength=1/64;}}
    }}'''
    staged = plan(source, parent=host.parent, limits=host.limits,
                  captures={'target':pos['input'], 'protect':neg['input'], 'a':pos['output'], 'b':neg['output']})
    candidate = apply(staged, parent=host.parent, expected_parent_id=host.parent.sha256)
    with torch.inference_mode():
        unchanged = host.forward(host.parent, tokens)
        revised = host.forward(candidate, tokens)
        restored = model(tokens)
    assert torch.equal(original, unchanged) and torch.equal(original, restored)
    assert torch.isfinite(revised).all() and not torch.equal(original, revised)
    record = staged.to_dict()['geometry']
    return dict(site=site, parameters=sum(p.numel() for p in model.parameters()),
                plan_id=staged.sha256, candidate_id=candidate.sha256,
                local_effects=record['parent_input_effects'],
                changed_weights=record['writes'][0]['changed'],
                pre_storage_changed=record['writes'][0]['pre_storage_changed'],
                pre_storage_relative_error=record['writes'][0]['pre_storage_relative_error'],
                lost_updates=record['writes'][0]['lost_updates'],
                relative_error=record['writes'][0]['relative_error'],
                delta_cosine=record['writes'][0]['delta_cosine'],
                solve=record['solves'][0],
                max_logit_changes=(original.float()-revised.float()).abs().amax(dim=-1).tolist(),
                restored_exact=True, no_op_exact=True, benchmark_queries=0, synthetic_sequences=4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.device), indent=2))
