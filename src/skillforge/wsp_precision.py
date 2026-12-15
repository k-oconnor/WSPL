"""Twig numeric formats. All conversions round to nearest, ties to even."""
from fractions import Fraction

import numpy as np

# Fraction bits, lowest normal exponent, highest normal exponent.
FORMATS = {'f16': (10, -14, 15), 'bf16': (7, -126, 127),
           'f32': (23, -126, 127), 'f64': (52, -1022, 1023)}
STORAGE = ('f16', 'bf16', 'f32')


def round_fraction(value, precision):
    """Round an exact construction result directly, including subnormals."""
    if precision is None or not value:
        return value
    bits, lowest, highest = FORMATS[precision]
    n, d = abs(value.numerator), value.denominator
    exponent = n.bit_length() - d.bit_length()
    if (n < d << exponent if exponent >= 0 else n << -exponent < d):
        exponent -= 1
    shift = bits - max(exponent, lowest)
    a, b = (n << shift, d) if shift >= 0 else (n, d << -shift)
    q, r = divmod(a, b)
    q += int(2*r > b or (2*r == b and q % 2))
    if exponent > highest or (exponent == highest and q == 1 << (bits+1)):
        raise ValueError(f'{precision} overflow')
    if value < 0:
        q = -q
    return Fraction(q, 1 << shift) if shift >= 0 else Fraction(q << -shift)


def cast(values, precision):
    """Round FP64 values at a declared operator boundary, returning exact FP64 carriers."""
    a = np.asarray(values, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite precision conversion')
    if precision in (None, 'f64'):
        return a
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        if precision == 'bf16':
            # Avoid double rounding via FP32 and retain the sign of zero.
            _, exponent = np.frexp(a)
            shift = 8 - np.maximum(exponent, -125)
            rounded = np.ldexp(np.rint(np.ldexp(a, shift)), -shift)
            if np.any(np.abs(rounded) >= 2.**128):
                raise ValueError('bf16 overflow')
            return rounded
        if precision not in ('f16', 'f32'):
            raise ValueError('unknown compute precision')
        return a.astype(np.float16 if precision == 'f16' else np.float32).astype(np.float64)


def encode(values, storage):
    """Pack an already rounded FP32 carrier, rejecting silent storage changes."""
    if storage == 'bf16':
        words = values.view(np.uint32)
        if np.any(words & 65535):
            raise ValueError('unrounded bf16 value')
        return (words >> 16).astype('<u2').tobytes()
    if storage == 'f16':
        with np.errstate(over='raise'):
            half = values.astype('<f2')
        if not np.array_equal(half, values):
            raise ValueError('unrounded f16 value')
        return half.tobytes()
    if storage != 'f32':
        raise ValueError('unsupported storage')
    return values.astype('<f4', copy=False).tobytes()


def decode(raw, storage):
    if storage == 'bf16':
        return (np.frombuffer(raw, dtype='<u2').astype(np.uint32) << 16).view(np.float32)
    if storage not in ('f16', 'f32'):
        raise ValueError('unsupported storage')
    return np.frombuffer(raw, dtype='<f2' if storage == 'f16' else '<f4').astype(np.float32)
