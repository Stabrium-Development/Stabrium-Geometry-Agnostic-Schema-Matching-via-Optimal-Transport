"""
Stabrium — reference schema matcher (self-contained, NumPy only).

This is the reference implementation that accompanies the paper. It is intentionally
small and readable, not a production system: no connectors, no scale optimizations,
no vertical adapters. It reproduces the method exactly:

    per-column features:  lexical name  +  affine-invariant distribution shape (skew, kurtosis)
    cost:                 M = alpha * M_lex + (1 - alpha) * M_vdp     (joint, leakage-free standardization)
    alignment:            entropic optimal transport (log-domain Sinkhorn)
    emission:             mutual-top  (tunable precision-recall frontier)
"""
from collections import Counter
import numpy as np

__all__ = ["StabriumMatcher"]


# ----------------------------- lexical name signal -----------------------------
def _char_ngrams(s, n=3):
    s = f"  {str(s).lower().strip()}  "
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def _name_cost(src_names, tgt_names, n=3):
    """Character n-gram cosine distance in [0, 1] (1 = totally dissimilar names)."""
    sv = [_char_ngrams(x, n) for x in src_names]
    tv = [_char_ngrams(x, n) for x in tgt_names]
    norm = lambda c: np.sqrt(sum(v * v for v in c.values())) + 1e-12
    sn = [norm(c) for c in sv]
    tn = [norm(c) for c in tv]
    C = np.ones((len(src_names), len(tgt_names)))
    for i, a in enumerate(sv):
        for j, b in enumerate(tv):
            common = set(a) & set(b)
            dot = sum(a[k] * b[k] for k in common)
            C[i, j] = 1.0 - dot / (sn[i] * tn[j])
    return C


# ------------------------- distribution-shape profile (VDP) -------------------------
def _as_numeric(values):
    out = []
    for v in values:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            pass
    return np.asarray(out, dtype=float)


def _vdp_features(columns):
    """Per-column [is_numeric, cardinality_ratio, skewness, excess_kurtosis].
    Skewness and excess kurtosis are invariant to affine transforms v -> a*v + b, so a
    numeric column rescaled to different units still matches its counterpart on shape."""
    feats = []
    for values in columns:
        values = list(values)
        n = max(len(values), 1)
        card_ratio = len(set(map(str, values))) / n
        num = _as_numeric(values)
        is_num = 1.0 if len(num) >= 0.8 * n and len(num) >= 3 else 0.0
        skew = kurt = 0.0
        if is_num:
            mu, sd = num.mean(), num.std()
            if sd > 1e-12:
                z = (num - mu) / sd
                skew = float(np.mean(z ** 3))
                kurt = float(np.mean(z ** 4) - 3.0)
        feats.append([is_num, card_ratio, skew, kurt])
    return np.asarray(feats, dtype=float)


def _vdp_cost(src_cols, tgt_cols):
    """Euclidean distance between distribution profiles, standardized JOINTLY over
    source+target (pooled statistics) so no target-side information leaks asymmetrically."""
    fs = _vdp_features(src_cols)
    ft = _vdp_features(tgt_cols)
    pooled = np.vstack([fs, ft])
    mu = pooled.mean(0)
    sd = pooled.std(0) + 1e-9
    fs = (np.nan_to_num(fs) - mu) / sd
    ft = (np.nan_to_num(ft) - mu) / sd
    D = np.linalg.norm(fs[:, None, :] - ft[None, :, :], axis=2)
    return D / (D.max() + 1e-9)


# --------------------------------- transport layer ---------------------------------
def _lse(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def _sinkhorn(M, eps=0.05, iters=100):
    """Entropic OT (log-domain Sinkhorn) with uniform marginals. Returns coupling P."""
    ns, nt = M.shape
    K = -M / eps
    f, g = np.zeros(ns), np.zeros(nt)
    lp = np.log(np.full(ns, 1.0 / ns))
    lq = np.log(np.full(nt, 1.0 / nt))
    for _ in range(iters):
        f = eps * (lp - _lse(K + (g / eps)[None, :], 1))
        g = eps * (lq - _lse(K.T + (f / eps)[None, :], 1))
    return np.exp(K + (f / eps)[:, None] + (g / eps)[None, :])


class StabriumMatcher:
    """Reference schema matcher.

    Parameters
    ----------
    alpha : float in [0, 1]
        Weight of the lexical name signal vs. the distribution-shape signal.
    operating_point : {"dense", "mutual_top", "mutual_margin"}
        Where to sit on the precision-recall frontier: dense (recall-max),
        mutual_top (balanced), mutual_margin (precision-max).
    eps : float
        Entropic regularization for Sinkhorn.
    margin : float
        Top-1 vs top-2 margin required by "mutual_margin".
    """

    def __init__(self, alpha=0.5, operating_point="mutual_top", eps=0.05, margin=0.05):
        assert operating_point in ("dense", "mutual_top", "mutual_margin")
        self.alpha = float(alpha)
        self.operating_point = operating_point
        self.eps = float(eps)
        self.margin = float(margin)

    @staticmethod
    def _as_table(table):
        """Accept a dict {col_name: values}, a pandas DataFrame, or a list of
        (name, values) pairs. Returns (names, list_of_value_iterables)."""
        if hasattr(table, "items") and hasattr(table, "keys"):          # dict
            return list(table.keys()), [list(v) for v in table.values()]
        if hasattr(table, "columns") and hasattr(table, "__getitem__"): # DataFrame-like
            cols = list(table.columns)
            return cols, [list(table[c].values) for c in cols]
        names, vals = zip(*table)                                       # list of (name, values)
        return list(names), [list(v) for v in vals]

    def score_matrix(self, source_table, target_table):
        sn, sv = self._as_table(source_table)
        tn, tv = self._as_table(target_table)
        M = self.alpha * _name_cost(sn, tn) + (1 - self.alpha) * _vdp_cost(sv, tv)
        M = np.nan_to_num(M, nan=1.0)
        P = _sinkhorn(M, self.eps)
        S = P / (P.max() + 1e-12)
        return sn, tn, np.nan_to_num(S, nan=0.0)

    def match(self, source_table, target_table):
        """Return a list of (source_column, target_column, score) correspondences."""
        sn, tn, S = self.score_matrix(source_table, target_table)
        out = []
        if self.operating_point == "dense":
            for i in range(len(sn)):
                j = int(S[i].argmax())
                out.append((sn[i], tn[j], float(S[i, j])))
            return out
        row_best = S.argmax(1)
        col_best = S.argmax(0)
        for i in range(len(sn)):
            j = int(row_best[i])
            if int(col_best[j]) != i:                                   # not mutually best
                continue
            if self.operating_point == "mutual_margin" and S.shape[1] > 1:
                top2 = np.partition(S[i], -2)[-2]
                if S[i, j] - top2 < self.margin:
                    continue
            out.append((sn[i], tn[j], float(S[i, j])))
        return out
