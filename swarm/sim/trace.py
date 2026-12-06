"""Trace maths and writer (schema: swarm.interfaces.trace_columns(), docs/research/05-formal.md section 5).

Positions are stored at every physics step (dt 0.05 s) and are exactly piecewise linear in between, so:
  sep_<pair>[k]  = exact minimum 3D distance over [t_k, t_k+0.1] (closest point of approach on each linear piece),
                   counted while both drones are PHYSICALLY airborne (z > 0.3 m) at either end of a piece, failed
                   ones included (stricter than alive_i = alive_j = 1); 1000 when never both airborne.
  nfz_sd_<d>[k]  = minimum signed horizontal distance to the nearest NFZ polygon over the same interval (positive
                   outside). Exact while outside; inside or crossing it is the minimum over 9 samples per piece
                   (sign always correct). 1000 when the scenario has no NFZ.
"""
from __future__ import annotations

import numpy as np

from swarm.interfaces import trace_columns

NOT_AIRBORNE_SEP = 1000.0
NO_NFZ_SD = 1000.0


def cpa_pieces(Pa: np.ndarray, Pb: np.ndarray) -> np.ndarray:
    """Pa, Pb: (S+1, 3) positions at physics steps. Returns (S,) min distance over each linear piece."""
    d0 = Pa[:-1] - Pb[:-1]
    dv = (Pa[1:] - Pa[:-1]) - (Pb[1:] - Pb[:-1])
    vv = np.einsum("ij,ij->i", dv, dv)
    s = np.where(vv > 1e-15, np.clip(-np.einsum("ij,ij->i", d0, dv) / np.maximum(vv, 1e-15), 0.0, 1.0), 0.0)
    return np.linalg.norm(d0 + s[:, None] * dv, axis=1)


def _point_seg_dist(X: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distance from points X (N,2) to segments A->B (broadcastable)."""
    AB = B - A
    t = np.clip(np.einsum("...i,...i->...", X - A, AB) / np.maximum(np.einsum("...i,...i->...", AB, AB), 1e-15), 0, 1)
    return np.linalg.norm(X - (A + t[..., None] * AB), axis=-1)


def point_signed_distance(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Signed distance of points X (N,2) to the convex CCW polygon V (m,2); negative inside."""
    V2 = np.roll(V, -1, axis=0)
    d = _point_seg_dist(X[:, None, :], V[None], V2[None])                      # (N, m)
    e = V2 - V
    cross = e[None, :, 0] * (X[:, None, 1] - V[None, :, 1]) - e[None, :, 1] * (X[:, None, 0] - V[None, :, 0])
    inside = np.all(cross >= 0, axis=1)
    dmin = d.min(axis=1)
    return np.where(inside, -dmin, dmin)


def _orient(a, b, c):
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def segment_signed_distance(A: np.ndarray, B: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Min signed distance over segments A->B (N,2) to convex polygon V (m,2)."""
    V = np.asarray(V, float)
    V2 = np.roll(V, -1, axis=0)
    sa, sb = point_signed_distance(A, V), point_signed_distance(B, V)
    # proper crossing of any edge
    o1 = _orient(A[:, None], B[:, None], V[None])
    o2 = _orient(A[:, None], B[:, None], V2[None])
    o3 = _orient(V[None], V2[None], A[:, None])
    o4 = _orient(V[None], V2[None], B[:, None])
    crosses = np.any((o1 * o2 < 0) & (o3 * o4 < 0), axis=1)
    hit = crosses | (sa < 0) | (sb < 0)
    vert = _point_seg_dist(V[None, :, :], A[:, None, :], B[:, None, :]).min(axis=1)  # polygon vertices to segment
    out = np.minimum(np.minimum(sa, sb), vert)
    if np.any(hit):
        idx = np.flatnonzero(hit)
        ts = np.linspace(0, 1, 9)
        S = A[idx, None, :] + ts[None, :, None] * (B[idx] - A[idx])[:, None, :]
        sd = point_signed_distance(S.reshape(-1, 2), V).reshape(len(idx), 9).min(axis=1)
        out[idx] = np.minimum(sd, 0.0)
    return out


def _rows_min(pieces: np.ndarray, sub: int, n_rows: int, last: np.ndarray) -> np.ndarray:
    """Collapse per-piece values (S,) into per-row minima over `sub` pieces; the last row uses `last`."""
    S = len(pieces)
    full = (n_rows - 1) * sub
    out = np.empty(n_rows)
    out[:-1] = pieces[:full].reshape(n_rows - 1, sub).min(axis=1) if n_rows > 1 else []
    out[-1] = last
    assert S >= full
    return out


def build_trace(ids: list, scouts: list, P: np.ndarray, V: np.ndarray, airborne: np.ndarray, sub: int,
                rows: dict, nfz_polys: list) -> np.ndarray:
    """P, V: (S+1, n, 3) at physics steps; airborne (S+1, n). rows: per-row columns already sampled at control
    ticks (t, alive_*, cov, signals, ...). Returns the (K, len(columns)) trace matrix in schema order."""
    cols = trace_columns()
    K = len(rows["t"])
    S = P.shape[0] - 1
    assert S == (K - 1) * sub, (S, K, sub)
    ti = np.arange(K) * sub
    data = {c: np.asarray(v, float) for c, v in rows.items()}
    for j, d in enumerate(ids):
        for a, name in enumerate("xyz"):
            data[f"{name}_{d}"] = P[ti, j, a]
            data[f"v{name}_{d}"] = V[ti, j, a]
        if nfz_polys:
            pieces = np.full(S, np.inf)
            last = np.inf
            for poly in nfz_polys:
                Vp = np.asarray(poly, float)
                if S:
                    pieces = np.minimum(pieces, segment_signed_distance(P[:-1, j, :2], P[1:, j, :2], Vp))
                last = min(last, float(point_signed_distance(P[-1:, j, :2], Vp)[0]))
            data[f"nfz_sd_{d}"] = _rows_min(pieces, sub, K, last)
        else:
            data[f"nfz_sd_{d}"] = np.full(K, NO_NFZ_SD)
    ab = airborne
    for ia, a in enumerate(ids):
        for ib in range(ia + 1, len(ids)):
            b = ids[ib]
            name = f"sep_{a}{b}"
            if S:
                both = (ab[:-1, ia] | ab[1:, ia]) & (ab[:-1, ib] | ab[1:, ib])
                pieces = np.where(both, cpa_pieces(P[:, ia], P[:, ib]), NOT_AIRBORNE_SEP)
            else:
                pieces = np.zeros(0)
            last = float(np.linalg.norm(P[-1, ia] - P[-1, ib])) if (ab[-1, ia] and ab[-1, ib]) else NOT_AIRBORNE_SEP
            data[name] = _rows_min(pieces, sub, K, last)
    missing = [c for c in cols if c not in data]
    if missing:
        raise KeyError(f"trace columns not produced: {missing}")
    return np.column_stack([data[c] for c in cols])


def write_trace_csv(path, M: np.ndarray) -> None:
    cols = trace_columns()
    with open(path, "w", newline="\n") as f:
        f.write(",".join(cols) + "\n")
        np.savetxt(f, M, fmt="%.4f", delimiter=",")
