"""Additive fixed-architecture WSPL entry point; installed only in treatment runtime."""
from .wsp_artifact import TensorArtifact
from .wsp_editor import plan, apply
from .wsp_values import Limits

GRAPH = dict(kind='dense', widths=[243,512,512,512,512,512,512,82],
             activations=['relu']*6+['linear'], layout='in_out')


def bridge(load, save):
    def apply_wspl(source):
        names = {f'{s}{i}': (f'L{i}' if i < 7 else 'out')+'.'+s
                 for i in range(1, 8) for s in ('W', 'b')}
        parent = TensorArtifact.from_arrays({k: load(v) for k, v in names.items()},
                                            graph=GRAPH, max_elements=1480274)
        if '{{PARENT_SHA256}}' not in source:
            raise ValueError('parent placeholder required')
        source = source.replace('{{PARENT_SHA256}}', parent.sha256)
        parsed = plan(source, parent=parent, limits=Limits(max_elements=1480274,
                      max_operations=100_000_000, max_statements=100000, max_loop_iterations=100000))
        candidate = apply(parsed, parent=parent, expected_parent_id=parent.sha256)
        if candidate.to_dict()['graph'] != GRAPH:
            raise ValueError('fixed topology required')
        arrays = candidate.arrays()
        for key, original in names.items():
            save(original, arrays[key])
        detail = parsed.to_dict()
        result = dict(parent_sha256=parent.sha256, candidate_sha256=candidate.sha256,
                      plan_sha256=parsed.sha256, resources=detail['resources'])
        automatic = [item for item in detail['placements'] if 'allocated' in item]
        if automatic:
            result['automatic_placements'] = automatic
        return result
    return apply_wspl
