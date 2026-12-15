"""Paired empirical checks on externally supplied outcomes. No scoring during construction."""
import math
from fractions import Fraction

from .wsp_artifact import digest


def _score(metric, value):
    if metric == 'paired_accuracy':
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError('paired_accuracy needs two correctness indicators per case')
        scores = [_score('accuracy', v) for v in value]
        return min(scores)
    if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
        raise ValueError('expected a finite nonnegative score')
    if metric == 'accuracy' and value not in (0, 1):
        raise ValueError('accuracy needs binary correctness')
    return Fraction(str(value))


def assess(staged, evidence, *, parent=None):
    """Replay the plan and assess its rules using paired observations keyed by case ID."""
    from .wsp_editor import apply, resolve_parent
    d = staged.to_dict()
    if not d.get('contracts'):
        raise ValueError('no empirical contract to assess')
    parent = resolve_parent(d, parent)
    apply(staged, parent=parent, expected_parent_id=parent.sha256)
    if (not isinstance(evidence, dict) or evidence.get('parent_id') != d['parent_id']
            or evidence.get('candidate_id') != d['candidate_id']):
        raise ValueError('evidence artifact identities differ')
    panels = evidence.get('panels')
    if not isinstance(panels, dict):
        raise ValueError('expected panels keyed by name')
    results = []
    for rule in d['contracts']:
        metric, kind = rule['metric'], rule['kind']
        panel = panels.get(rule['panel'])
        cases = panel.get(metric) if isinstance(panel, dict) else None
        if not isinstance(cases, dict) or not cases:
            raise ValueError(f"missing or empty {metric} panel {rule['panel']}")
        changes = []
        before = after = 0
        for key, pair in cases.items():
            if not isinstance(key, str) or not key or not isinstance(pair, list) or len(pair) != 2:
                raise ValueError('expected case ID mapped to [parent, candidate]')
            a, b = (_score(metric, v) for v in pair)
            before += a
            after += b
            changes.append(a - b if metric == 'nll' else b - a)
        if d['parent_id'] == d['candidate_id'] and any(changes):
            raise ValueError('inconsistent paired scores for identical artifacts')
        n = len(cases)
        gain = sum(changes) / n
        cutoff = Fraction(str(rule['threshold']))
        if kind == 'require':
            passed = after / n <= cutoff if metric == 'nll' else after / n >= cutoff
        else:
            passed = gain >= (cutoff if kind == 'improve' else -cutoff)
        results.append(dict(**rule, samples=n, parent=float(before/n), candidate=float(after/n),
                            gain=float(gain), improved=sum(x > 0 for x in changes),
                            regressed=sum(x < 0 for x in changes), passed=passed))
    return dict(status='PASS' if all(r['passed'] for r in results) else 'FAIL',
                evidence_tier='empirical_supplied_outcomes', universal_claim=False,
                plan_id=staged.sha256, parent_id=d['parent_id'], candidate_id=d['candidate_id'],
                evidence_id=digest(evidence), rules=results)
