"""Immutable FP32 tensor artifacts for the WSP editor (no source compilation).

This is deliberately separate from the historical rational ReLU artifact format.
NumPy is an optional dependency required by this editor, not by the scalar core.
"""
import base64
import copy
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import re
import struct

import numpy as np


FORMAT = 'wsp.tensor_artifact.v1'
PACKED = 'wsp.packed_tensor.v1'
PROJECTION_LIMIT = 16_777_216
NAME = re.compile(r'[A-Za-z_][A-Za-z_0-9]*\Z')
_HEX = re.compile('[0-9a-f]*')
_NONFINITE = np.uint32(0x7f800000)


def hex_words(a):
    """Canonical eight-digit lowercase FP32 words, identical to f'{b:08x}'."""
    s = np.ascontiguousarray(a, dtype='>u4').tobytes().hex()
    return [s[i:i+8] for i in range(0, len(s), 8)]


def _decode_words(words):
    """Bulk form of the per-word checks in TensorArtifact.__init__.

    Returns uint32 words when every entry is an eight-character lowercase hex
    string encoding a finite FP32 value. Returns None otherwise, and the caller
    then runs the original element-wise loop so errors are raised unchanged.
    """
    if set(map(type, words)) != {str} or set(map(len, words)) != {8}:
        return None
    joined = ''.join(words)
    if not _HEX.fullmatch(joined):
        return None
    a = np.frombuffer(bytes.fromhex(joined), dtype='>u4').astype(np.uint32)
    return None if ((a & _NONFINITE) == _NONFINITE).any() else a


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def fraction(bits):
    return Fraction(struct.unpack('<f', struct.pack('<I', int(bits)))[0])


def round_f32(value):
    """Round a rational directly to binary32, nearest/even, with no float64 hop."""
    q = Fraction(value)
    sign = 0x80000000 if q < 0 else 0
    n, d = abs(q.numerator), q.denominator
    if n == 0:
        return sign
    exponent = n.bit_length() - d.bit_length()
    below_power = n < (d << exponent) if exponent >= 0 else (n << -exponent) < d
    if below_power:
        exponent -= 1
    shift = 149 if exponent < -126 else 23 - exponent
    a, b = (n << shift, d) if shift >= 0 else (n, d << -shift)
    mantissa, remainder = divmod(a, b)
    if 2 * remainder > b or (2 * remainder == b and mantissa % 2):
        mantissa += 1
    if exponent < -126:
        return sign | mantissa  # Includes rounded zero and the minimum normal.
    if mantissa == 1 << 24:
        exponent += 1
        mantissa >>= 1
    if exponent > 127:
        raise ValueError('FP32 overflow; nonfinite storage is unsupported')
    return sign | ((exponent + 127) << 23) | (mantissa - (1 << 23))


@dataclass(frozen=True)
class Bits:
    value: int

    def __post_init__(self):
        if type(self.value) is not int or not 0 <= self.value < 2**32:
            raise ValueError('f32bits requires an unsigned 32-bit integer')
        if (self.value & 0x7f800000) == 0x7f800000:
            raise ValueError('nonfinite FP32 bits are unsupported')


@dataclass(frozen=True, init=False)
class TensorArtifact:
    _text: str

    def __init__(self, document, *, max_elements=1_000_000, _words=None):
        if not isinstance(document, dict) or set(document) != {'format', 'graph', 'tensors'}:
            raise ValueError('invalid tensor artifact fields')
        packed = document['format'] == PACKED
        if document['format'] not in (FORMAT, PACKED) or not isinstance(document['tensors'], dict):
            raise ValueError('unsupported tensor artifact')
        storage = None
        total = 0; decoded = {}
        for name, record in document['tensors'].items():
            if not NAME.fullmatch(name) or name in {'parent', 'x', 'y'} or re.fullmatch(r'h\d+', name):
                raise ValueError('invalid or reserved tensor name')
            if not isinstance(record, dict) or set(record) != {'shape', 'dtype', 'data' if packed else 'bits'}:
                raise ValueError('tensor requires shape, dtype and exact bits')
            shape = record['shape']
            if not isinstance(shape, list) or not 1 <= len(shape) <= 8 or any(type(n) is not int or n < 1 for n in shape):
                raise ValueError('positive bounded tensor dimensions required')
            count = math.prod(shape)
            total += count
            if total > max_elements:
                raise ValueError('tensor element limit exceeded')
            if packed:
                from .wsp_precision import STORAGE, decode
                storage = storage or record['dtype']
                if storage not in STORAGE or record['dtype'] != storage:
                    raise ValueError('expected uniform floating storage')
                size = count * (4 if storage == 'f32' else 2)
                data = record['data']
                if not isinstance(data, str) or len(data) != 4*((size+2)//3):
                    raise ValueError('packed tensor size mismatch')
                raw = base64.b64decode(data, validate=True)
                if len(raw) != size or base64.b64encode(raw).decode() != data:
                    raise ValueError('noncanonical packed bytes')
                a = decode(raw, storage)
                if not np.isfinite(a).all():
                    raise ValueError('nonfinite packed tensor')
                words = a.view(np.uint32).reshape(shape)
                words.flags.writeable = False
                decoded[name] = words
                continue
            if record['dtype'] != 'f32' or not isinstance(record['bits'], list) or len(record['bits']) != count:
                raise ValueError('tensor dtype or element count differs')
            if _words is not None:
                # Internal constructors pass the words they formatted the hex from.
                words = np.asarray(_words[name], dtype=np.uint32).reshape(-1)
                if ((words & _NONFINITE) == _NONFINITE).any():
                    words = None
            else:
                words = _decode_words(record['bits'])
            if words is None:
                for word in record['bits']:
                    if not isinstance(word, str) or not re.fullmatch('[0-9a-f]{8}', word):
                        raise ValueError('canonical eight-digit FP32 hex bits required')
                    Bits(int(word, 16))
                words = np.array([int(w, 16) for w in record['bits']], dtype=np.uint32)
            words = words.reshape(shape).copy()
            words.flags.writeable = False
            decoded[name] = words
        graph = document['graph']
        if not isinstance(graph, dict):
            raise ValueError('graph description required')
        if packed and (not decoded or graph.get('kind') == 'dag' or total > PROJECTION_LIMIT):
            raise ValueError('packed storage needs bounded dense or opaque tensors')
        if graph.get('kind') == 'dense':
            if set(graph) != {'kind', 'widths', 'activations', 'layout'}:
                raise ValueError('dense graph fields differ')
            widths, acts = graph['widths'], graph['activations']
            if (not isinstance(widths, list) or not 2 <= len(widths) <= 65
                    or any(type(n) is not int or n < 1 for n in widths)
                    or not isinstance(acts, list) or len(acts) != len(widths)-1
                    or any(a not in ('relu', 'linear', 'tanh') for a in acts)
                    or graph['layout'] not in ('in_out', 'out_in')):
                raise ValueError('unsupported dense graph')
            expected = {}
            for i, (a, b) in enumerate(zip(widths, widths[1:]), 1):
                expected[f'W{i}'] = [a, b] if graph['layout'] == 'in_out' else [b, a]
                expected[f'b{i}'] = [b]
            if set(expected) != set(document['tensors']) or any(document['tensors'][k]['shape'] != v for k, v in expected.items()):
                raise ValueError('tensor shapes do not match dense graph')
        elif graph.get('kind') == 'dag':
            from .wsp_graph import validate_graph
            validate_graph(graph, document['tensors'])
        elif graph.get('kind') == 'opaque':
            if set(graph) != {'kind', 'label'} or not isinstance(graph['label'], str) or len(graph['label']) > 4096:
                raise ValueError('opaque graph needs a bounded label; no execution adapter')
        else:
            raise ValueError('unsupported graph; tied storage/state require a new adapter')
        object.__setattr__(self, '_text', canonical(document))
        object.__setattr__(self, 'packed', packed)
        object.__setattr__(self, 'storage', storage or 'f32')
        # Read-only caches beside the canonical text; identity remains _text alone.
        object.__setattr__(self, '_words', {k: decoded[k] for k in sorted(decoded)})
        object.__setattr__(self, '_graph', json.loads(canonical(graph)))  # As to_dict() would return it.
        object.__setattr__(self, '_sha256', None)
        object.__setattr__(self, '_document', None)

    @classmethod
    def dense(cls, widths, activations, *, layout='in_out', storage='f32', init='zeros', max_elements=1_000_000):
        from .wsp_precision import STORAGE
        if storage not in STORAGE or init != 'zeros':
            raise ValueError('unsupported storage or initialization')
        if (not isinstance(widths, (list, tuple)) or not 2 <= len(widths) <= 65
                or any(type(n) is not int or n < 1 for n in widths)
                or layout not in ('in_out', 'out_in')):
            raise ValueError('invalid dense dimensions/layout')
        elements = sum(a*b+b for a, b in zip(widths, widths[1:]))
        if elements > max_elements:
            raise ValueError('tensor element limit exceeded before allocation')
        if storage != 'f32':
            if elements > PROJECTION_LIMIT:
                raise ValueError('packed tensor element limit exceeded')
            arrays = {}
            for i, (a, b) in enumerate(zip(widths, widths[1:]), 1):
                arrays[f'W{i}'] = np.zeros((a,b) if layout == 'in_out' else (b,a), np.float32)
                arrays[f'b{i}'] = np.zeros(b, np.float32)
            return cls.packed_arrays(arrays, storage=storage, max_elements=max_elements,
                                     graph=dict(kind='dense', widths=list(widths), activations=list(activations), layout=layout))
        tensors = {}; words = {}
        for i, (a, b) in enumerate(zip(widths, widths[1:]), 1):
            shape = [a, b] if layout == 'in_out' else [b, a]
            tensors[f'W{i}'] = dict(shape=shape, dtype='f32', bits=['00000000']*(a*b))
            tensors[f'b{i}'] = dict(shape=[b], dtype='f32', bits=['00000000']*b)
            words[f'W{i}'] = np.zeros(a*b, np.uint32); words[f'b{i}'] = np.zeros(b, np.uint32)
        return cls(dict(format=FORMAT, graph=dict(kind='dense', widths=list(widths), activations=list(activations), layout=layout), tensors=tensors), max_elements=max_elements, _words=words)

    @classmethod
    def packed_arrays(cls, arrays, *, graph, storage, max_elements=PROJECTION_LIMIT):
        from .wsp_precision import encode
        if sum(a.size for a in arrays.values()) > min(max_elements, PROJECTION_LIMIT):
            raise ValueError('packed tensor element limit exceeded')
        tensors = {}
        for name, a in arrays.items():
            if a.dtype != np.float32 or any(np.shares_memory(a, arrays[k]) for k in tensors):
                raise ValueError('independent FP32 carrier arrays required')
            data = base64.b64encode(encode(np.ascontiguousarray(a), storage)).decode('ascii')
            tensors[name] = dict(shape=list(a.shape), dtype=storage, data=data)
        return cls(dict(format=PACKED, graph=graph, tensors=tensors), max_elements=max_elements)

    def plan_reference(self):
        if self.packed and self.element_count > 1_000_000:
            return dict(format='wsp.external_tensor.v1', sha256=self.sha256, storage=self.storage,
                        shapes={k: list(w.shape) for k, w in self._words.items()})
        return self.document()

    @classmethod
    def from_arrays(cls, arrays, *, graph=None, max_elements=1_000_000):
        values = list(arrays.values())
        if any(not isinstance(a, np.ndarray) or a.dtype != np.dtype('float32') for a in values):
            raise ValueError('explicit float32 arrays required; no silent dtype conversion')
        if sum(a.size for a in values) > max_elements:
            raise ValueError('tensor element limit exceeded before serialization')
        for i, a in enumerate(values):
            if any(np.shares_memory(a, b) for b in values[:i]):
                raise ValueError('shared storage is unsupported; do not silently untie tensors')
        words = {k: np.ascontiguousarray(a).view(np.uint32).reshape(-1) for k, a in arrays.items()}
        tensors = {k: dict(shape=list(a.shape), dtype='f32', bits=hex_words(words[k])) for k, a in arrays.items()}
        return cls(dict(format=FORMAT, graph=graph or dict(kind='opaque', label='uninterpreted tensor bank'), tensors=tensors), max_elements=max_elements, _words=words)

    @property
    def sha256(self):
        if self._sha256 is None:
            object.__setattr__(self, '_sha256', hashlib.sha256(self._text.encode()).hexdigest())
        return self._sha256

    def to_dict(self):
        return json.loads(self._text)

    def document(self):
        """Shared parsed document for read-only use (e.g. serializing a plan).

        Callers must not mutate it; use to_dict() for an independent copy.
        """
        if self._document is None:
            object.__setattr__(self, '_document', json.loads(self._text))
        return self._document

    @property
    def graph(self):
        return copy.deepcopy(self._graph)

    @property
    def element_count(self):
        return sum(a.size for a in self._words.values())

    def within(self, max_elements):
        """This artifact if it fits max_elements; same error as reconstruction."""
        if self.element_count > max_elements:
            raise ValueError('tensor element limit exceeded')
        return self

    def arrays(self, *, bits=False):
        result = {}
        for name, words in self._words.items():
            a = words.copy()
            result[name] = a if bits else a.view(np.float32)
        return result  # Copies, never live views of artifact storage.

    def with_bits(self, arrays, *, max_elements=1_000_000):
        if self.packed:
            if (set(arrays) != set(self._words) or any(a.dtype != np.uint32 or a.shape != self._words[k].shape
                                                       for k, a in arrays.items())):
                raise ValueError('cannot change packed tensor bank shape/dtype')
            return TensorArtifact.packed_arrays({k: a.view(np.float32) for k,a in arrays.items()},
                                                graph=self.graph, storage=self.storage, max_elements=max_elements)
        d = self.to_dict() if self._document is None else copy.copy(self.document())
        d['tensors'] = dict(d['tensors'])
        if set(arrays) != set(d['tensors']):
            raise ValueError('cannot add/remove tensors in fixed mode')
        words = {}
        for name, a in arrays.items():
            if a.dtype != np.uint32 or list(a.shape) != d['tensors'][name]['shape']:
                raise ValueError('cannot change tensor shape/dtype in fixed mode')
            words[name] = np.ascontiguousarray(a).reshape(-1)
            d['tensors'][name] = dict(d['tensors'][name], bits=hex_words(words[name]))
        return TensorArtifact(d, max_elements=max_elements, _words=words)

    def save(self, path):
        with open(path, 'x', encoding='utf-8', newline='\n') as stream:
            stream.write(self._text + '\n')

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as stream:
            data = stream.read(96_000_001)
        if len(data) > 96_000_000:
            raise ValueError('artifact file too large')
        document = json.loads(data)
        if isinstance(document, dict) and document.get('format') == PACKED:
            return cls(document, max_elements=PROJECTION_LIMIT)
        if len(data) > 32_000_000:
            raise ValueError('artifact file too large')
        return cls(document)

    def trace(self, inputs, *, semantics='real_graph'):
        graph = self.graph
        if graph['kind'] == 'dag':
            from .wsp_graph import trace_graph
            return trace_graph(self, inputs, semantics)
        if graph['kind'] != 'dense':
            raise ValueError('UNSUPPORTED: opaque execution adapter')
        if len(inputs) != graph['widths'][0]:
            raise ValueError('input width differs')
        if semantics not in ('real_graph', 'numpy_f32'):
            raise ValueError('unknown execution semantics')
        if semantics == 'real_graph' and 'tanh' in graph['activations']:
            raise ValueError('UNSUPPORTED: rational tanh execution')
        arrays = self.arrays(bits=semantics == 'real_graph')
        values = [Fraction(x) for x in inputs] if semantics == 'real_graph' else np.array(inputs, dtype=np.float32)
        if semantics == 'numpy_f32' and not np.isfinite(values).all():
            raise ValueError('finite inputs required')
        taps = {'x': list(values)}
        for i, act in enumerate(graph['activations'], 1):
            w, b = arrays[f'W{i}'], arrays[f'b{i}']
            if graph['layout'] == 'in_out':
                w = w.T
            if semantics == 'real_graph':
                pre = [sum((fraction(c)*x for c, x in zip(row, values)), fraction(bias)) for row, bias in zip(w, b)]
                values = [max(Fraction(0), x) for x in pre] if act == 'relu' else pre
            else:
                with np.errstate(over='raise', invalid='raise'):
                    pre = w @ values + b
                    values = np.maximum(pre, np.float32(0)) if act == 'relu' else np.tanh(pre) if act == 'tanh' else pre
            name = 'y' if i == len(graph['activations']) else f'h{i}'
            taps[f'pre_{name}'], taps[name] = list(pre), list(values)
        return taps


def inspect(artifact, *, tensor=None, offset=0, limit=32):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 0 <= limit <= 4096:
        raise ValueError('invalid page')
    d = dict(graph=artifact.graph)
    result = dict(artifact_id=artifact.sha256, graph=d['graph'], tensors={k: dict(shape=list(v.shape), dtype=artifact.storage, elements=v.size) for k, v in artifact._words.items()}, aliases=[], immutable=True,
                  capabilities=dict(tensor_edit=True, fixed_placement=d['graph']['kind']=='dense', numpy_execution=d['graph']['kind']=='dense', real_graph=d['graph']['kind']=='dense' and 'tanh' not in d['graph'].get('activations', []), graph_surgery=False))
    if d['graph']['kind'] == 'dag':
        from .wsp_graph import validate_graph, edges
        d = artifact.to_dict()
        meta = validate_graph(d['graph'], d['tensors'])
        result.update(graph_analysis=meta, edges=edges(d['graph']),
                      aliases=[dict(tensor=k, references=v) for k,v in meta['shared_parameters'].items()])
        result['capabilities'].update(numpy_execution=True, real_graph=meta['formal_supported'], graph_surgery=True)
    if tensor is not None:
        if tensor not in artifact._words:
            raise ValueError('unknown tensor')
        from .wsp_precision import encode
        words = artifact._words[tensor].reshape(-1)
        def entry(i):
            raw = encode(words[i:i+1].view(np.float32), artifact.storage)
            return dict(flat_index=i, bits=raw[::-1].hex(), exact=str(fraction(words[i])))
        result['page'] = dict(tensor=tensor, offset=offset, total=len(words), values=[entry(i) for i in range(offset, min(offset+limit, len(words)))])
    return result


def diff(parent, candidate, *, offset=0, limit=64):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 0 <= limit <= 4096:
        raise ValueError('invalid diff page')
    wa, wb = parent._words, candidate._words
    if (parent._graph != candidate._graph or set(wa) != set(wb) or parent._graph['kind']=='dag'
            or any(wa[k].shape != wb[k].shape for k in wa)):
        from .wsp_graph import graph_diff
        return graph_diff(parent, candidate, offset=offset, limit=limit)
    changed = []; count = 0; tensors = {}
    for name in sorted(wa):
        old_words, new_words = wa[name].reshape(-1), wb[name].reshape(-1)
        mask = old_words != new_words
        local = int(np.count_nonzero(mask))
        # Page selection over the global change order (tensor name, flat index).
        lo, hi = max(offset-count, 0), max(min(offset+limit-count, local), 0)
        from .wsp_precision import encode
        for i in np.flatnonzero(mask)[lo:hi].tolist() if hi > lo else ():
            changed.append(dict(tensor=name, flat_index=i, index=list(map(int, np.unravel_index(i, wa[name].shape))),
                                before_bits=encode(old_words[i:i+1].view(np.float32), parent.storage)[::-1].hex(),
                                after_bits=encode(new_words[i:i+1].view(np.float32), candidate.storage)[::-1].hex()))
        count += local
        if local:
            tensors[name] = local
    return dict(parent_id=parent.sha256, candidate_id=candidate.sha256, status='NO_CHANGE' if count == 0 else 'CHANGED', changed_elements=count, changed_by_tensor=tensors, offset=offset, changes=changed,
                behavior_preservation='not_established', evidence_reuse='requires_dependency_recheck')
