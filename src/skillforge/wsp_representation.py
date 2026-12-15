"""Typed, build-time observations and linear projection writes for Twig 0.4."""
import ast
from dataclasses import dataclass

import numpy as np

from . import wsp_geometry as geo
from .wsp_artifact import digest
from .wsp_syntax import expression
from .wsp_values import numeric, scalar
from .wsp_precision import cast


def capture(parent, tensor, port, values, *, layout, context):
    """Make a JSON-ready snapshot. Context identifies the host input and position selection."""
    if port not in ('input', 'output') or layout not in ('in_out', 'out_in'):
        raise ValueError('invalid capture port or layout')
    if not isinstance(context, str) or not 0 < len(context) <= 4096:
        raise ValueError('capture context required')
    with np.errstate(over='raise', invalid='raise'):
        a = geo.rows(values).astype(np.float32)
    return dict(parent_id=parent.sha256, tensor=tensor, port=port, layout=layout,
                context=context, rows=a.tolist())


@dataclass(frozen=True)
class Value:
    site: str
    port: str
    kind: str
    data: np.ndarray

    def derived(self, kind, data):
        if not np.isfinite(data).all():
            raise ValueError('nonfinite representation')
        return Value(self.site, self.port, kind, data)


class Representations:
    def __init__(self, builder, tree, captures):
        self.builder = builder
        self.sites = tree['sites']
        self.captures = captures
        self.values = {}
        self.used = set()
        self.solves = []
        self.writes = []
        self.charge = builder.arithmetic.charge
        self.limit = builder.limits.max_elements
        self.reserved = set(self.sites) | {r['name'] for r in tree['representations']}
        if not isinstance(captures, dict) or any(not isinstance(k, str) or not k for k in captures):
            raise ValueError('expected named capture records')
        if self.reserved:
            edit = tree['edit']
            if not edit or edit['mode'] != 'fixed' or edit['numeric'] != 'exact_to_storage':
                raise ValueError('representation declarations require a fixed edit with the default profile')
        for name in self.reserved:
            builder.check_binding(name)
        seen = set()
        for spec in self.sites.values():
            tensor = spec['tensor']
            graph = builder.parent_graph
            if tensor not in builder.arrays or builder.arrays[tensor].ndim != 2 or tensor in seen:
                raise ValueError('linear sites need distinct rank-two weight tensors')
            if graph['kind'] == 'dag' or (graph['kind'] == 'dense' and graph['layout'] != spec['layout']):
                raise ValueError('unsupported graph or linear site layout mismatch')
            if graph.get('label', '').startswith('twig.linear.out_in:') and spec['layout'] != 'out_in':
                raise ValueError('Torch projection requires out_in layout')
            seen.add(tensor)
        self.live = 0

    def width(self, site, port):
        if site not in self.sites or port not in ('input', 'output'):
            raise ValueError('unknown site or port')
        spec = self.sites[site]
        shape = self.builder.arrays[spec['tensor']].shape
        inputs, outputs = shape if spec['layout'] == 'in_out' else reversed(shape)
        return inputs if port == 'input' else outputs

    def bind(self, row):
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            value = self.evaluate(expression(row['expression']).body, row['expression'])
        self.live += value.data.size
        if self.live > self.limit:
            raise ValueError('live representation element budget exhausted')
        self.values[row['name']] = value

    def observe(self, port, key):
        if not (isinstance(port, ast.Attribute) and isinstance(port.value, ast.Name)
                and isinstance(key, ast.Constant) and isinstance(key.value, str)):
            raise ValueError('observe requires site.input or site.output and a quoted capture name')
        name = key.value
        site = port.value.id
        width = self.width(site, port.attr)
        record = self.captures.get(name)
        fields = {'parent_id', 'tensor', 'layout', 'port', 'context', 'rows'}
        if not isinstance(record, dict) or set(record) != fields:
            raise ValueError(f'missing or invalid capture {name}')
        if record['parent_id'] != self.builder.parent.sha256:
            raise ValueError(f'stale parent for capture {name}')
        if record['port'] != port.attr or any(record[k] != v for k, v in self.sites[site].items()):
            raise ValueError(f'capture {name} site, port or layout mismatch')
        if not isinstance(record['rows'], list) or len(record['rows']) * width > self.limit:
            raise ValueError('capture element limit exceeded')
        self.charge(len(record['rows']) * width)
        if any(not isinstance(r, list) or len(r) != width or any(type(x) not in (int, float) for x in r)
               for r in record['rows']):
            raise ValueError('expected rectangular numeric capture rows matching the site width')
        a = geo.rows(record['rows'])
        if a.shape[1] != width or not np.array_equal(a, a.astype(np.float32).astype(np.float64)):
            raise ValueError('capture width mismatch or values outside FP32 storage')
        if not isinstance(record['context'], str) or not 0 < len(record['context']) <= 4096:
            raise ValueError('invalid context')
        self.used.add(name)
        return Value(site, port.attr, 'observations', a)

    def svd_cost(self, matrix):
        self.charge(matrix.size * min(matrix.shape))

    def number(self, node, text):
        return float(scalar(numeric(self.builder.arithmetic.eval(node, text))))

    def evaluate(self, node, text):
        arithmetic = self.builder.arithmetic
        if isinstance(node, ast.Name) and node.id in arithmetic.arguments:
            result = arithmetic.arguments[node.id]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in arithmetic.functions:
            if node.keywords:
                raise ValueError('expected positional arguments')
            args = [self.evaluate(n, text) for n in node.args]
            return arithmetic.call(node.func.id, args, self.evaluate)
        else:
            result = self._evaluate(node, text)
        return result.derived(result.kind, cast(result.data, arithmetic.compute)) if arithmetic.compute else result

    def _evaluate(self, node, text):
        if isinstance(node, ast.Name) and node.id in self.values:
            return self.values[node.id]
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError('expected a representation name or positional geometry operation')
        op, args = node.func.id, node.args
        signatures = {'mean': ('observations',), 'normalize': ('vector',), 'subspace': ('observations',),
                      'project': ('vector', 'basis'), 'reject': ('vector', 'basis'),
                      'contrast': ('observations', 'observations'),
                      'whiten': ('vector', 'observations', 'number'),
                      'solve_readout': ('observations', 'observations')}
        if op == 'observe' and len(args) == 2:
            return self.observe(*args)
        if op not in signatures or len(args) != len(signatures[op]):
            raise ValueError('unknown geometry operation or wrong arity: ' + op)
        vals = [self.evaluate(n, text) for n, kind in zip(args, signatures[op]) if kind != 'number']
        first = vals[0]
        for v, kind in zip(vals, signatures[op]):
            if (v.kind, v.site, v.port) != (kind, first.site, first.port):
                raise ValueError(f'{op} requires {signatures[op]} at a common site and port')
            self.charge(v.data.size)
        a = first.data
        if op == 'subspace':
            self.svd_cost(a)
            return first.derived('basis', geo.subspace(a))
        if op == 'normalize':
            norm = np.linalg.norm(a)
            if not norm:
                raise ValueError('cannot normalize a zero direction')
            return first.derived('vector', a / norm)
        if op == 'mean':
            return first.derived('vector', a.mean(axis=0))
        b = vals[1].data
        if op == 'solve_readout':
            if first.port != 'input':
                raise ValueError('solve_readout requires site inputs')
            self.svd_cost(a)
            self.svd_cost(b)
            self.charge(2 * a.size * min(b.shape))
            result = geo.solve_readout(a, b)
            precision = self.builder.arithmetic.compute or 'f64'
            u = cast(result.vector, precision)
            self.solves.append(dict(site=first.site, expression=text, precision=precision,
                                    rounded_target_error=float(np.max(np.abs(a @ u - 1))),
                                    rounded_protected_leakage=float(np.max(np.abs(b @ u))),
                                    **result.diagnostics))
            return first.derived('vector', result.vector)
        if op == 'contrast':
            result = a.mean(axis=0) - b.mean(axis=0)
        elif op == 'whiten':
            self.svd_cost(b)
            result = geo.whiten(a, b, self.number(args[2], text))
        else:
            projection = geo.project(a, b)
            result = projection if op == 'project' else a - projection
        return first.derived('vector', result)

    def vector(self, site, port, text):
        width = self.width(site, port)
        node = expression(text).body
        if isinstance(node, ast.Name) and node.id in self.values:
            value = self.values[node.id]
            if (value.site, value.port, value.kind) != (site, port, 'vector'):
                raise ValueError(f'expected vector for {site}.{port}')
            return value.data
        raw = numeric(self.builder.arithmetic.run(text)).astype(np.float64)
        if raw.shape != (width,) or not np.isfinite(raw).all():
            raise ValueError(f'expected finite vector of width {width} for {site}.{port}')
        return raw

    def write(self, row):
        site, fields = row['site'], row['fields']
        compute = self.builder.arithmetic.compute or 'f64'
        storage = self.builder.parent.storage
        read = cast(self.vector(site, 'input', fields['read']), compute)
        emit = cast(self.vector(site, 'output', fields['emit']), compute)
        strength = float(cast(self.number(expression(fields['strength']).body, fields['strength']), compute))
        spec = self.sites[site]
        tensor = spec['tensor']
        bits = self.builder.arrays[tensor]
        self.charge(3 * bits.size)
        left, right = (emit, read) if spec['layout'] == 'out_in' else (read, emit)
        step = max(1, 262144 // len(right))
        rounded = changed = lost = pre_storage_changed = 0
        norm2 = intended2 = error2 = alignment = pre_storage_error2 = 0.
        with np.errstate(over='raise', invalid='raise'):
            for start in range(0, len(left), step):
                dest = bits[start:start+step].view(np.float32)
                old = dest.astype(np.float64)
                delta = cast(cast(np.outer(left[start:start+step], right), compute) * strength, compute)
                proposed = np.where(delta == 0, old, cast(old + delta, compute))
                pre_storage_changed += int(np.count_nonzero(proposed != old))
                pre_storage_error2 += float(np.sum(((proposed - old) - delta)**2))
                stored = cast(proposed, storage)
                actual = stored - old
                rounded += int(np.count_nonzero(stored != proposed))
                changed += int(np.count_nonzero(actual))
                lost += int(np.count_nonzero((actual == 0) & (delta != 0)))
                norm2 += float(np.sum(actual**2))
                intended2 += float(np.sum(delta**2))
                alignment += float(np.sum(delta * actual))
                error2 += float(np.sum((actual - delta)**2))
                dest[:] = stored
        self.writes.append(dict(site=site, tensor=tensor, strength=strength,
                                read=read.tolist(), emit=emit.tolist(), rounded=rounded, changed=changed,
                                compute=compute, storage=storage, lost_updates=lost, tile_rows=step,
                                intended_delta_norm=intended2**.5,
                                pre_storage_changed=pre_storage_changed,
                                pre_storage_relative_error=(pre_storage_error2 / intended2)**.5 if intended2 else None,
                                relative_error=(error2 / intended2)**.5 if intended2 else None,
                                delta_cosine=alignment / (norm2**.5 * intended2**.5) if norm2 and intended2 else None,
                                delta_norm=norm2**.5, storage_error_norm=error2**.5,
                                source_span=row['span']))
        for placement in self.builder.placements:
            placement['later_edits_may_invalidate'] = True
        self.builder.writes.append(dict(tensor=tensor, operator='+=', origin='rank_one',
                                        selected_shape=list(bits.shape), selection='all',
                                        source_span=row['span'], empty=False))
        self.builder.fully_touched.add(tensor)

    def receipt(self):
        if self.used != set(self.captures):
            raise ValueError('unused capture records')
        # Recheck the cumulative stored change, including subsequent raw writes.
        effects = {}
        parent = self.builder.arithmetic.parent
        for key, record in self.captures.items():
            if record['port'] != 'input':
                continue
            name = record['tensor']
            w = self.builder.arrays[name]
            self.charge(len(record['rows']) * w.size)
            effects[key] = local_effect(record, w.view(np.float32), parent[name].view(np.float32))
        return dict(sites=self.sites, solves=self.solves, writes=self.writes,
                    capture_ids={k: digest(v) for k, v in self.captures.items()},
                    parent_input_effects=effects, scope='local stored weight delta on fixed parent rows',
                    numeric=f"numpy_{self.builder.arithmetic.compute or 'f64'}_to_{self.builder.parent.storage}",
                    numpy=np.__version__)


def local_effect(record, revised, original):
    """Measure the stored change on fixed rows with bounded temporary workspace."""
    if record['layout'] == 'in_out':
        revised, original = revised.T, original.T
    x = np.asarray(record['rows'], dtype=np.float64)
    norm2 = np.zeros(len(x))
    maximum = 0.
    step = max(1, 262144 // max(len(x), revised.shape[1]))
    for start in range(0, len(revised), step):
        delta = revised[start:start+step].astype(np.float64) - original[start:start+step]
        change = x @ delta.T
        maximum = max(maximum, float(np.max(np.abs(change))))
        norm2 += np.sum(change**2, axis=1)
    return dict(max_abs=maximum, max_row_norm=float(np.sqrt(norm2.max())))
