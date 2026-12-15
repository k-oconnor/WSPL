"""Synthetic causal-attention fixture for Twig's optional PyTorch bridge."""
import torch
from torch import nn
from torch.nn import functional as F

from skillforge.wsp_editor import apply, plan
from skillforge.wsp_torch import ProjectionHost


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.out_proj = nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            self.out_proj.weight.copy_(torch.tensor([[.25, .25, .25], [0., 0., 0.]]))
        self.requires_grad_(False)

    def forward(self, tokens):
        x = F.one_hot(tokens, num_classes=3).float().unsqueeze(1)
        attended = F.scaled_dot_product_attention(x, x, x, is_causal=True)
        return self.out_proj(attended.squeeze(1))


def main():
    model = TinyAttention().eval()
    host = ProjectionHost(model, {'Wout': 'out_proj'}, runtime_id='tiny-attention-v1',
                          declared_stateless=True)
    tokens = torch.tensor([[1, 0], [2, 0], [1, 1], [2, 2]])
    baseline = model(tokens)
    probe = host.probe('Wout', tokens, [-1., 1.])
    assert probe['status'] == 'OBSERVED_EFFECT' and all(probe['controls'].values())
    print('Fraction of token predictions flipped by a constant shift', probe['effect']['argmax_changed_fraction'])

    captures = {
        'target': host.capture('Wout', tokens[:2], position=-1)['input'],
        'keep': host.capture('Wout', tokens[2:], position=-1)['input'],
    }
    source = f'''wspl 0.4;
    target base = artifact("attention", sha256="{host.parent.sha256}");
    site output = linear(Wout, layout=out_in);
    let on = observe(output.input, "target");
    let off = observe(output.input, "keep");
    let detector = solve_readout(on, off);
    edit base as candidate mode=fixed {{
        write output {{ read=detector; emit=[-1,1]; strength=1; }}
    }}'''
    staged = plan(source, parent=host.parent, captures=captures)
    candidate = apply(staged, parent=host.parent, expected_parent_id=host.parent.sha256)
    edited = host.forward(candidate, tokens)
    print('Original last-token predictions', baseline[:, -1].argmax(-1).tolist())
    print('Edited last-token predictions  ', edited[:, -1].argmax(-1).tolist())
    assert edited[:, -1].argmax(-1).tolist() == [1, 1, 0, 0]
    torch.testing.assert_close(edited[2:], baseline[2:], rtol=0, atol=0)
    torch.testing.assert_close(model(tokens), baseline, rtol=0, atol=0)


if __name__ == '__main__':
    main()
