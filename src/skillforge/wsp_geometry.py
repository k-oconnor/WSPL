"""Numerical geometry for Twig 0.4. Rows are observations, never labels or runtime gates."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Readout:
    vector: np.ndarray
    diagnostics: dict


class InfeasibleReadout(ValueError):
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__('infeasible readout on supplied rows at numerical tolerance '
                         f"(target error {diagnostics['target_error']:.3g}, "
                         f"protected leakage {diagnostics['protected_leakage']:.3g})")


def rows(value):
    array = np.asarray(value)
    if array.ndim != 2 or not array.size or array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
        raise ValueError('expected nonempty finite numeric rows')
    return array.astype(np.float64, copy=False)


def _svd(x):
    try:
        return np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError('SVD failed to converge') from exc


def _cutoff(x, scale):
    return np.finfo(np.float64).eps * max(x.shape) * scale


def subspace(observations):
    """Orthonormal row basis of the uncentered observations."""
    x = rows(observations)
    _, s, vh = _svd(x)
    return vh[s > _cutoff(x, s[0])]


def project(vector, basis):
    return (vector @ basis.T) @ basis


def whiten(vector, observations, ridge):
    """Apply (centered population covariance + ridge I)^(-1/2) without a D x D allocation."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('whiten requires a positive finite ridge')
    x = rows(observations)
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (x.shape[1],) or not np.isfinite(vector).all():
        raise ValueError('whiten requires a finite vector matching observation width')
    _, s, vh = _svd((x - x.mean(axis=0)) / np.sqrt(len(x)))
    coefficients = vector @ vh.T
    result = (coefficients / np.sqrt(s*s + ridge)) @ vh
    if len(s) < x.shape[1]:
        result += (vector - coefficients @ vh) / np.sqrt(ridge)
    return result


def solve_readout(target, protected):
    """Minimum-norm solution of T u = 1, P u = 0, or a numerical conflict report."""
    t, p = rows(target), rows(protected)
    if t.shape[1] != p.shape[1]:
        raise ValueError('incompatible feature widths')
    basis = subspace(p)
    free = t - project(t, basis)
    # Use the original target scale. A relative threshold on the residual alone
    # would amplify roundoff when the entire target lies in the protected span.
    scale = float(np.linalg.norm(t))
    left, s, right = _svd(free)
    keep = s > _cutoff(t, scale)
    u = (left[:, keep].sum(axis=0) / s[keep]) @ right[keep]
    u -= project(u, basis)
    errors = np.abs(t @ u - 1)
    leakages = np.abs(p @ u)
    error = float(errors.max())
    leakage = float(leakages.max())
    report = dict(width=t.shape[1], target_rows=len(t), protected_rows=len(p),
                  protected_rank=len(basis), free_target_rank=int(keep.sum()),
                  free_energy_fraction=float((np.linalg.norm(free)/scale)**2) if scale else 0.,
                  readout_norm=float(np.linalg.norm(u)), target_error=error,
                  worst_target_row=int(errors.argmax()), worst_protected_row=int(leakages.argmax()),
                  protected_leakage=leakage, tolerance=1e-8)
    if not np.isfinite(u).all() or max(error, leakage) > report['tolerance']:
        raise InfeasibleReadout(report)
    return Readout(u, report)


def feasibility(sites):
    """Compare named (target, protected) matrix pairs, without changing weights."""
    reports = {}
    for site, (target, protected) in sites.items():
        try:
            solution = solve_readout(target, protected)
            reports[site] = dict(status='FEASIBLE', **solution.diagnostics)
        except InfeasibleReadout as exc:
            reports[site] = dict(status='INFEASIBLE', **exc.diagnostics)
    return reports
