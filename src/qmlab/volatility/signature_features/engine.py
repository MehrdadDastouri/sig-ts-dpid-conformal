from __future__ import annotations
from typing import Dict, Tuple
import numpy as np

def compute_path_signature(paths: np.ndarray, depth: int = 2) -> Dict[int, np.ndarray]:
    if depth not in (2, 3):
        raise ValueError("depth must be 2 or 3")
    arr = np.asarray(paths, dtype=np.float64)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1] < 2:
        raise ValueError("paths must have shape (N, T, d) with T >= 2")

    dX = np.diff(arr, axis=1)
    P = arr[:, :-1, :] - arr[:, :1, :]
    s1 = arr[:, -1, :] - arr[:, 0, :]
    inc2 = P[:, :, :, None] * dX[:, :, None, :] + 0.5 * (dX[:, :, :, None] * dX[:, :, None, :])
    s2 = np.sum(inc2, axis=1)
    out: Dict[int, np.ndarray] = {1: s1, 2: s2}

    if depth == 3:
        s2_pref = np.zeros_like(inc2)
        if inc2.shape[1] > 1:
            s2_pref[:, 1:, :, :] = np.cumsum(inc2[:, :-1, :, :], axis=1)
        t1 = np.einsum("ntij,ntk->nijk", s2_pref, dX, optimize=True)
        t2 = 0.5 * np.einsum("nti,ntj,ntk->nijk", P, dX, dX, optimize=True)
        t3 = (1.0 / 6.0) * np.einsum("nti,ntj,ntk->nijk", dX, dX, dX, optimize=True)
        out[3] = t1 + t2 + t3

    return {k: v[0] for k, v in out.items()} if squeeze else out

def chen_multiply(sig_a: Dict[int, np.ndarray], sig_b: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    depth = max(sig_a.keys())
    a1, b1, a2, b2 = sig_a[1], sig_b[1], sig_a[2], sig_b[2]
    out = {1: a1 + b1, 2: a2 + np.einsum("...i,...j->...ij", a1, b1) + b2}
    if depth >= 3:
        a3, b3 = sig_a[3], sig_b[3]
        out[3] = a3 + np.einsum("...ij,...k->...ijk", a2, b1) + np.einsum("...i,...jk->...ijk", a1, b2) + b3
    return out

def levy_areas_from_sig2(sig2: np.ndarray) -> np.ndarray:
    d = sig2.shape[-1]
    iu = np.triu_indices(d, k=1)
    asym = 0.5 * (sig2 - np.swapaxes(sig2, -1, -2))
    return asym[..., iu[0], iu[1]]

def extract_bar_signatures(
    close_bars: np.ndarray, qvol_bars: np.ndarray, depth: int = 2, subsample: int = 5, include_depth3_diag: bool = False
) -> Tuple[np.ndarray, list[str]]:
    close_bars = np.asarray(close_bars, dtype=np.float64)
    qvol_bars = np.asarray(qvol_bars, dtype=np.float64)
    n_bars, t_len = close_bars.shape
    log_p = np.log(np.maximum(close_bars, 1e-12))
    ret = np.zeros_like(log_p)
    ret[:, 1:] = np.diff(log_p, axis=1)

    cum_ret = (log_p - log_p[:, :1]) * 1e3
    signed_vol = np.sign(ret) * np.log1p(np.maximum(qvol_bars, 0.0))
    cum_flow = np.cumsum(signed_vol, axis=1) / float(t_len)
    cum_qv = np.cumsum(ret ** 2, axis=1) * 1e6

    idx = np.arange(0, t_len, max(1, subsample))
    if idx[-1] != t_len - 1:
        idx = np.append(idx, t_len - 1)
    tau = np.broadcast_to(idx / float(t_len - 1), (n_bars, len(idx)))
    paths = np.stack([tau, cum_ret[:, idx], cum_flow[:, idx], cum_qv[:, idx]], axis=-1)

    sig = compute_path_signature(paths, depth=depth)
    s1, s2 = sig[1], sig[2]
    levy = levy_areas_from_sig2(s2)
    ch = ["t", "ret", "flow", "qv"]
    cols, names = [], []

    for i in range(1, 4):
        cols.append(s1[:, i]); names.append(f"sig1_{ch[i]}")
    for i in range(4):
        for j in range(4):
            if i == 0 and j == 0:
                continue
            cols.append(s2[:, i, j]); names.append(f"sig2_{ch[i]}_{ch[j]}")
    p_idx = 0
    for i in range(4):
        for j in range(i + 1, 4):
            cols.append(levy[:, p_idx]); names.append(f"levy_{ch[i]}_{ch[j]}"); p_idx += 1
    if depth == 3 and include_depth3_diag:
        s3 = sig[3]
        for i, j, k in [(1,1,1),(2,2,2),(3,3,3),(0,1,3),(0,3,1),(1,2,3),(2,1,3),(1,3,1),(2,3,2),(0,1,1),(0,2,2),(0,3,3)]:
            cols.append(s3[:, i, j, k]); names.append(f"sig3_{ch[i]}_{ch[j]}_{ch[k]}")
    return np.column_stack(cols), names
