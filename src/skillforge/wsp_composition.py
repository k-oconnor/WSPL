"""Replayable addition of two independent Twig 0.4 linear edits to a common parent."""
from dataclasses import asdict

import numpy as np

from .wsp_artifact import canonical, diff
from .wsp_editor import EditPlan, implementation_id, plan
from .wsp_values import Limits, unpack
from .wsp_precision import cast
from .wsp_representation import local_effect


def compose(left, right, *, parent):
    """Compose two plans, checking their complete hashes against fresh builds first."""
    inputs = []
    for staged in (left, right):
        d = staged.to_dict()
        if d.get('format') != 'wsp.edit_plan.v1' or 'geometry' not in d:
            raise ValueError('expected two ordinary 0.4 plans')
        if d['parent_id'] != parent.sha256:
            raise ValueError('composition requires a common parent')
        inputs.append(dict(plan_id=staged.sha256, source=d['source'],
                           captures=d['captures'], bindings=d['bindings'], limits=d['limits']))
    return _build(parent, inputs)


def _build(parent, inputs):
    if not isinstance(inputs, list) or len(inputs) != 2:
        raise ValueError('exactly two component programs required')
    parts = []
    contracts = []
    layouts = {}
    limits = Limits(**inputs[0]['limits'])
    for spec in inputs:
        if spec['limits'] != asdict(limits):
            raise ValueError('component limits must match')
        staged = plan(spec['source'], parent=parent, captures=spec['captures'], limits=limits,
                      bindings={k: unpack(v, limits) for k, v in spec['bindings'].items()})
        if staged.sha256 != spec['plan_id']:
            raise ValueError('component replay differs')
        d = staged.to_dict()
        if not d['writes'] or any(w.get('origin') != 'rank_one' for w in d['writes']):
            raise ValueError('composition accepts only rank-one writes')
        for site in d['geometry']['sites'].values():
            if layouts.setdefault(site['tensor'], site['layout']) != site['layout']:
                raise ValueError('component layouts disagree')
        contracts.extend(d['contracts'])
        parts.append(staged._candidate.arrays())

    arrays = parent.arrays()
    overlap = {}
    for name in sorted(layouts):
        a, b = (p[name] for p in parts)
        old = arrays[name]
        left = a.astype(np.float64) - old
        right = b.astype(np.float64) - old
        norm = np.linalg.norm(left) * np.linalg.norm(right)
        both = (left != 0) & (right != 0)
        overlap[name] = dict(shared_changed_elements=int(both.sum()),
                             delta_cosine=float(np.sum(left * right) / norm) if norm else None)
        # Copy disjoint writes byte-for-byte. Round overlaps once from binary64.
        with np.errstate(over='raise', invalid='raise'):
            old[both] = cast(a[both].astype(np.float64) + b[both] - old[both], parent.storage)
        np.copyto(old, a, where=(left != 0) & ~both)
        np.copyto(old, b, where=(right != 0) & ~both)
    candidate = parent.with_bits({k: a.view(np.uint32) for k, a in arrays.items()},
                                 max_elements=limits.max_elements)
    # Compare the combined write to each individual write on that author's
    # original input rows. Disjoint weights alone do not establish preservation.
    deviations = []
    for spec, part in zip(inputs, parts):
        panel = {}
        for key, record in spec['captures'].items():
            if record['port'] != 'input':
                continue
            name = record['tensor']
            panel[key] = local_effect(record, arrays[name], part[name])['max_abs']
        deviations.append(panel)
    body = dict(format='wsp.composition.v1', implementation_id=implementation_id(),
                parent=parent.plan_reference(), parent_id=parent.sha256, inputs=inputs,
                candidate=candidate.plan_reference(), candidate_id=candidate.sha256, limits=asdict(limits),
                overlap=overlap, numeric_profile='sum_stored_deltas_f64_to_' + parent.storage,
                max_abs_deviation_from_components_on_parent_inputs=deviations,
                contracts=contracts, contract_status='UNEVALUATED', diff=diff(parent, candidate, limit=0),
                status='NO_CHANGE' if parent.sha256 == candidate.sha256 else 'STAGED',
                admission='not_performed')
    staged = EditPlan(canonical(body))
    object.__setattr__(staged, '_candidate', candidate)
    return staged


def replay_composition(staged, parent, limits):
    replay = _build(parent, staged.to_dict()['inputs'])
    if replay.sha256 != staged.sha256:
        raise ValueError('composition replay differs')
    return replay._candidate.within(limits.max_elements)
