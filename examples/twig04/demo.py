"""Known-answer fixture for the Twig 0.4 editor. No model download or training."""
import argparse
import json
from pathlib import Path

import numpy as np

from skillforge.wsp_artifact import TensorArtifact
from skillforge.wsp_contracts import assess
from skillforge.wsp_editor import apply, plan
from skillforge.wsp_representation import capture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, help='new directory for the replayable example')
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=False)
    parent = TensorArtifact.dense([3, 2], ['linear'])
    captures = {name: capture(parent, 'W1', 'input', rows, layout='in_out', context='demo-' + name)
                for name, rows in {'on': [[1, 0, 0], [1, 1, 0]], 'off': [[0, 1, 0], [0, 0, 1]]}.items()}
    source = Path(__file__).with_name('selective.wspl').read_text(encoding='utf-8')
    staged = plan(source, parent=parent, captures=captures)
    revised = apply(staged, parent=parent, expected_parent_id=parent.sha256)
    staged.save(directory / 'plan.json')
    revised.save(directory / 'weights.json')

    def score(row, label):
        return [int(np.argmax(model.trace(row, semantics='numpy_f32')['y']) == label)
                for model in (parent, revised)]

    # Flip only the first coordinate. Ties select class zero.
    target = score([1, 0, 1], 1)
    protected = score([0, 0, 1], 0)
    evidence = dict(parent_id=parent.sha256, candidate_id=revised.sha256, panels={
        'target': {'accuracy': {'a': target}},
        'protected': {'accuracy': {'b': protected}},
        'swaps': {'paired_accuracy': {'ab': [list(pair) for pair in zip(target, protected)]}},
    })
    result = assess(staged, evidence)
    for name, value in [('captures', captures), ('evidence', evidence), ('assessment', result)]:
        (directory / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(staged.to_dict()['geometry']['parent_input_effects'], indent=2))
    for rule in result['rules']:
        print(f"{rule['panel']}  {rule['parent']:g} -> {rule['candidate']:g}")
    print(result['status'], '(synthetic fixture only)')
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
