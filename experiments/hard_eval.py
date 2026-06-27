"""
hard_eval.py — Honest evaluation harness for schema alignment.

PURPOSE
-------
The previous Stabrium validation hit a metric ceiling because the test data was
trivial (identity copies, one small clean sqlite, forced 1:1 Hungarian, no
"no-match" class). On such data every method scores ~the same, so you cannot
tell a good aligner from a coin flip, and you cannot tell whether hyperbolic
geometry helped or hurt. This harness fixes that.

WHAT IT GUARANTEES
------------------
1. The eval data contains failure modes that SEPARATE methods:
   clean / synonym / cryptic-rename / distribution-shift / cryptic+shift /
   false-friend (same name, different concept) / split (1:many) / no-match.
2. Metrics are PAIR-LEVEL with a real "no-match" class:
   TP/FP/FN over (src,tgt) pairs => precision, recall, F1 are well defined,
   declining to match is first-class, and 1:many is representable.
3. Comparison is fair: every scorer (name-only / vdp-only / hybrid / your BERT)
   is fed through the SAME matcher and the SAME threshold sweep, so differences
   come from the SCORER, not from plumbing.
4. We report a PR curve + AUPRC + best-F1 operating point, NOT a single F1 on
   one threshold. A single number on one dataset is what produced 0.8095.
5. alpha is tuned on a TRAIN family of seeds and reported on a HELD-OUT test
   family => no "golden alpha = 0.25" overfit to the test set.
6. Confidence is bounded to [0,1] and checked for calibration (ECE), instead of
   "1 - cost" which could go <0 or >1.

WHAT IT DELIBERATELY REFUSES TO LET YOU CONCLUDE
------------------------------------------------
- That a scorer is good because it scores high on the "clean" bucket. Clean is a
  sanity check, like the old identity test. The verdict lives in cryptic/shift/
  false-friend buckets.
- That the hybrid is worth its complexity unless it beats name-only AND vdp-only
  on AUPRC. If it doesn't, the machinery is dead weight.

The semantic scorer is pluggable. A pure-numpy lexical stand-in
(`LexicalNameScorer`) lets this file run end-to-end with zero deps / no network,
which is enough to validate the METHOD. For real numbers, install
sentence-transformers and pass `SentenceTransformerScorer` as the semantic
component (see __main__). Then re-run hyperbolic vs euclidean on THIS data.
"""

from __future__ import annotations
import math
import re
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# =============================================================================
# 1. CONCEPT REGISTRY + value generators
#    A "concept" is a real semantic meaning (customer_id, amount, birth_date...).
#    We generate ACTUAL values per column and profile them, so distribution
#    shift is genuine, not hand-asserted in the profile.
# =============================================================================

def _rng(seed):
    return np.random.default_rng(seed)


def gen_id(rng, n):
    base = rng.integers(10_000, 99_999)
    return [int(base + i) for i in range(n)]  # numeric, ~unique => is_id


def gen_date(rng, n, year_lo=1960, year_hi=2005):
    out = []
    for _ in range(n):
        y = int(rng.integers(year_lo, year_hi))
        m = int(rng.integers(1, 13))
        d = int(rng.integers(1, 28))
        out.append(f"{y:04d}-{m:02d}-{d:02d}")
    return out


def gen_first_name(rng, n):
    names = ["Anna", "Ivan", "Lee", "Maria", "John", "Yuki", "Omar", "Lena"]
    return [names[int(i)] for i in rng.integers(0, len(names), size=n)]


def gen_last_name(rng, n):
    names = ["Smith", "Petrov", "Wang", "Garcia", "Mueller", "Sato", "Khan"]
    return [names[int(i)] for i in rng.integers(0, len(names), size=n)]


def gen_full_name(rng, n):
    fr = gen_first_name(rng, n)
    ls = gen_last_name(rng, n)
    return [f"{a} {b}" for a, b in zip(fr, ls)]


def _num_gen(mean, std, integer=False):
    """Numeric generator with a DISTINCT linear-scale signature per concept.
    Linear (not exponential) so standardization doesn't squish low-value
    concepts together. Separated means => VDP can tell concepts apart absent
    shift; a shift large enough to cross the inter-concept gap makes VDP fail."""
    def g(r, n):
        x = r.normal(mean, std, n)
        return [int(round(v)) for v in x] if integer else [round(float(v), 3) for v in x]
    return g


def abbr(name: str) -> str:
    """Cheap abbreviation that still shares prefix char-ngrams with the full
    name (so a lexical/semantic name scorer PARTIALLY works on synonyms)."""
    return "_".join(p[:3] for p in name.split("_"))


def make_pool():
    """A pool of DISTINCT concepts: unique name AND distinguishable distribution.
    Critical fix: no concept is reused across buckets, so every gold pair is
    unambiguous and the metric never penalizes a method for failing to guess an
    arbitrary assignment among look-alike columns."""
    pool = []
    num_names = ["revenue", "unit_cost", "gross_profit", "tax_amount", "discount_bps",
                 "shipping_fee", "list_price", "order_qty", "net_weight_kg", "item_height_cm",
                 "api_latency_ms", "session_duration_s", "risk_score", "customer_rating",
                 "sensor_temp_c", "line_pressure_kpa", "supply_voltage_mv", "trip_distance_km",
                 "wallet_balance", "credit_limit_usd"]
    for k, nm in enumerate(num_names):
        mean = 30 + 60 * k          # well-separated means (gap 60)
        std = 5 + 1.5 * k           # gap > std for most k => separable
        pool.append(dict(key=f"num_{nm}", name=nm, dtype="num",
                         gen=_num_gen(mean, std, integer=(k % 3 == 0))))
    date_names = ["birth_date", "signup_date", "order_date", "ship_date",
                  "contract_start", "last_login_date"]
    for k, nm in enumerate(date_names):
        lo = 1955 + 9 * k
        pool.append(dict(key=f"date_{nm}", name=nm, dtype="date",
                         gen=(lambda r, n, lo=lo: gen_date(r, n, lo, lo + 9))))
    for nm in ["customer_id", "order_id", "product_id", "invoice_id"]:
        # all ids share a profile (numeric+unique) => VDP can't separate ids,
        # only NAME can. Realistic.
        pool.append(dict(key=f"id_{nm}", name=nm, dtype="id", gen=gen_id))
    for k, nm in enumerate(["country_code", "product_category", "order_status", "sales_region"]):
        card = 5 + 14 * k           # distinct cardinalities => VDP separates via log_card
        pool.append(dict(key=f"cat_{nm}", name=nm, dtype="cat",
                         gen=(lambda r, n, c=card: [f"v{int(i)}" for i in r.integers(0, c, n)])))
    return pool


# =============================================================================
# 2. SCHEMA SYNTHESIS with difficulty knobs
# =============================================================================

CRYPTIC_NAMES = [f"f_{i:04d}" for i in range(1000)]
CAMEL = lambda s: re.sub(r"_([a-z])", lambda m: m.group(1).upper(), s)


@dataclass
class Column:
    id: str
    table: str
    name: str
    concept: str
    values: list = field(repr=False)


def _shift_numeric(rng, values, kind):
    """Apply genuine distribution shift to numeric/date values of an EQUIVALENT
    concept (e.g. currency conversion, unit change, date offset). VDP-only must
    degrade here; name-only is unaffected."""
    out = []
    if kind == "date":
        offset_years = int(rng.integers(2, 6))
        for v in values:
            y, m, d = v.split("-")
            out.append(f"{int(y)+offset_years:04d}-{m}-{d}")
        return out
    scale = float(rng.uniform(1.3, 2.5))   # e.g. unit/currency change
    shift = float(rng.normal(0, 200))
    for v in values:
        out.append(round(v * scale + shift + float(rng.normal(0, abs(v) * 0.1 + 1)), 2))
    return out


def _inject_nulls(rng, values, ratio):
    out = list(values)
    k = int(len(out) * ratio)
    idx = rng.choice(len(out), size=k, replace=False)
    for i in idx:
        out[i] = None
    return out


_DEFAULT_BUCKETS = dict(clean=6, synonym=6, cryptic=6, shifted=6, cryptic_shift=4,
                        split=3, false_friend=5, src_only=5, tgt_only=5)


def build_schema_pair(seed: int, n_rows: int = 500, bucket_sizes: dict | None = None):
    """
    Returns (src_cols, tgt_cols, gold_pairs, bucket_of_pair).
    Every gold pair uses a DISTINCT concept => unambiguous ground truth.
    The only intentional name collisions are false-friends and splits.

    bucket_sizes: optionally override per-bucket counts (e.g. inflate
    'cryptic_shift' to model a weak-content regime). Missing keys fall back to
    defaults; main() behaviour is unchanged when None.
    """
    bs = dict(_DEFAULT_BUCKETS)
    if bucket_sizes:
        bs.update(bucket_sizes)

    rng = _rng(seed)
    pool = make_pool()
    rng.shuffle(pool)

    src, tgt = [], []
    gold, bucket = set(), {}
    counter = {"s": 0, "t": 0}

    def add(side, table, name, concept, values):
        cid = f"{side}{counter['s' if side=='S' else 't']}"
        counter["s" if side == "S" else "t"] += 1
        col = Column(id=cid, table=table, name=name, concept=concept, values=values)
        (src if side == "S" else tgt).append(col)
        return cid

    # ---- draw DISTINCT concepts per bucket (no reuse) ----------------------
    used = set()

    def draw(pred, k):
        out = []
        for c in pool:
            if len(out) == k:
                break
            if c["key"] in used or not pred(c):
                continue
            used.add(c["key"]); out.append(c)
        return out

    is_shift = lambda c: c["dtype"] in ("num", "date")
    anyc = lambda c: True

    shifted_cs       = draw(is_shift, bs["shifted"])        # need numeric/date to shift
    cryptic_shift_cs = draw(is_shift, bs["cryptic_shift"])
    cryptic_cs       = draw(anyc, bs["cryptic"])
    clean_cs         = draw(anyc, bs["clean"])
    synonym_cs       = draw(anyc, bs["synonym"])

    def matched(c, bkt, src_name=None, tgt_name=None, shift=False, ts="t1", tt="t1"):
        sn = src_name or c["name"]
        tn = tgt_name or c["name"]
        v_s = c["gen"](rng, n_rows)
        raw_t = c["gen"](rng, n_rows)
        if shift:
            raw_t = _shift_numeric(rng, raw_t, "date" if c["dtype"] == "date" else "num")
        sid = add("S", ts, sn, c["key"], v_s)
        tid = add("T", tt, tn, c["key"], raw_t)
        gold.add((sid, tid)); bucket[(sid, tid)] = bkt

    for c in clean_cs:                          # same name, no shift (sanity)
        matched(c, "clean")
    for c in synonym_cs:                         # different surface name, no shift
        matched(c, "synonym", src_name=CAMEL(c["name"]), tgt_name=abbr(c["name"]))
    for k, c in enumerate(cryptic_cs):           # opaque target name => name blind
        matched(c, "cryptic", tgt_name=CRYPTIC_NAMES[k])
    for c in shifted_cs:                         # strong dist shift => VDP degrades
        matched(c, "shifted", shift=True)
    for k, c in enumerate(cryptic_shift_cs):     # opaque name AND shift => hardest
        matched(c, "cryptic_shift", tgt_name=CRYPTIC_NAMES[100 + k], shift=True)

    # ---- split (1:many): one src concept -> two tgt columns ----------------
    for _ in range(bs["split"]):
        sid = add("S", "t2", "full_name", "full_name", gen_full_name(rng, n_rows))
        fid = add("T", "t2", "first_name", "first_name", gen_first_name(rng, n_rows))
        lid = add("T", "t2", "last_name", "last_name", gen_last_name(rng, n_rows))
        gold.add((sid, fid)); gold.add((sid, lid))
        bucket[(sid, fid)] = "split"; bucket[(sid, lid)] = "split"

    # ---- false_friend: SAME surface name, DIFFERENT concept => must NOT match.
    #     src = money-scale floats; tgt = small ints. name attracts, VDP rejects.
    #     NOT added to gold: any match here is a false positive (tracked via "hr").
    ff_names = ["balance", "status", "value", "count", "level", "rate", "total", "code"]
    for nm in ff_names[:bs["false_friend"]]:
        add("S", "fin", nm, f"ff_src_{nm}", _num_gen(5000, 1500)(rng, n_rows))
        tid = add("T", "hr", nm, f"ff_tgt_{nm}", [int(x) for x in rng.integers(0, 30, n_rows)])
        bucket[("_ff", tid)] = "false_friend"   # transparency marker only

    # ---- no-match: distinct source-only and target-only columns ------------
    for k in range(bs["src_only"]):
        add("S", "extra", f"legacy_src_{k}", f"so_{k}", _num_gen(40 + 30 * k, 6)(rng, n_rows))
    for k in range(bs["tgt_only"]):
        add("T", "extra", f"legacy_tgt_{k}", f"to_{k}",
            [f"u{int(i)}" for i in rng.integers(0, 40, n_rows)])

    return src, tgt, gold, bucket


# =============================================================================
# 3. PROFILING (VDP) — computed from VALUES, normalized to kill cardinality
#    domination. The profiler never sees the concept label (no cheating).
# =============================================================================

def profile_column(col: Column) -> dict:
    vals = col.values
    n = len(vals)
    non_null = [v for v in vals if v is not None]
    null_ratio = 1.0 - (len(non_null) / n if n else 0.0)

    def is_float(x):
        try:
            float(x); return True
        except (TypeError, ValueError):
            return False

    numeric_flags = [1 for v in non_null if is_float(v) and not (isinstance(v, str) and DATE_RE.match(v))]
    is_numeric = (len(numeric_flags) / len(non_null)) if non_null else 0.0
    date_flags = [1 for v in non_null if isinstance(v, str) and DATE_RE.match(v)]
    is_date = (len(date_flags) / len(non_null)) if non_null else 0.0

    uniq = len(set(str(v) for v in non_null))
    uniqueness = uniq / len(non_null) if non_null else 0.0
    log_card = math.log1p(uniq)
    is_id = 1.0 if (is_numeric > 0.9 and uniqueness > 0.9) else 0.0

    nums = [float(v) for v in non_null if is_float(v) and not (isinstance(v, str) and DATE_RE.match(v))]
    num_mean = float(np.mean(nums)) if nums else 0.0
    num_std = float(np.std(nums)) if nums else 0.0
    str_len_mean = float(np.mean([len(str(v)) for v in non_null])) if non_null else 0.0

    # SHIFT-ИНВАРИАНТНЫЕ признаки формы: skew/kurtosis от аффинного v->a*v+b не зависят.
    # Восстанавливают cryptic_shift (numeric сдвинут, но форма распределения та же).
    if len(nums) >= 3 and num_std > 1e-9:
        z = (np.asarray(nums) - num_mean) / num_std
        num_skew = float(np.mean(z ** 3))
        num_kurt = float(np.mean(z ** 4) - 3.0)        # excess kurtosis
    else:
        num_skew = 0.0
        num_kurt = 0.0

    return dict(is_numeric=is_numeric, is_date=is_date, is_id=is_id,
                null_ratio=null_ratio, log_card=log_card, uniqueness=uniqueness,
                num_mean=num_mean, num_std=num_std, str_len_mean=str_len_mean,
                num_skew=num_skew, num_kurt=num_kurt)


# bounded features stay raw; unbounded ones get standardized on the column union
_BOUNDED = ["is_numeric", "is_date", "is_id", "null_ratio", "uniqueness"]
_UNBOUNDED = ["log_card", "num_mean", "num_std", "str_len_mean", "num_skew", "num_kurt"]


def build_vdp_matrix(src_cols, tgt_cols):
    profs = [profile_column(c) for c in src_cols] + [profile_column(c) for c in tgt_cols]
    # fit standardizer on the UNION (src+tgt) so both sides share a scale
    mu, sd = {}, {}
    for f in _UNBOUNDED:
        col = np.array([p[f] for p in profs], dtype=float)
        mu[f], sd[f] = col.mean(), (col.std() + 1e-9)

    def vec(p):
        out = [p[f] for f in _BOUNDED]
        out += [(p[f] - mu[f]) / sd[f] for f in _UNBOUNDED]
        return out

    n_s = len(src_cols)
    M = np.array([vec(p) for p in profs], dtype=float)
    return M[:n_s], M[n_s:]


# =============================================================================
# 4. SCORERS — each returns a cost matrix in [0,1]. cost=0 => identical.
#    HybridScorer combines SIMILARITIES (both already in [0,1]), so alpha is
#    meaningful and not an artifact of mismatched scales.
# =============================================================================

class Scorer:
    def cost(self, src_cols, tgt_cols) -> np.ndarray:  # (n_src, n_tgt) in [0,1]
        raise NotImplementedError


class LexicalNameScorer(Scorer):
    """Pure-numpy char-3gram TF-IDF cosine over (table + name). No deps / no net.
    Stand-in for a real semantic encoder good enough to validate the METHOD."""
    def _doc(self, c):
        name = re.sub(r"([a-z])([A-Z])", r"\1 \2", c.name)
        name = name.replace("_", " ").lower()
        return f"{c.table} {name}".strip()

    def _ngrams(self, s, k=3):
        s = f"  {s} "
        return [s[i:i+k] for i in range(len(s) - k + 1)]

    def _tfidf(self, docs):
        grams = [Counter(self._ngrams(d)) for d in docs]
        df = Counter()
        for g in grams:
            df.update(set(g))
        N = len(docs)
        vocab = {g: i for i, g in enumerate(df)}
        idf = {g: math.log((N + 1) / (df[g] + 1)) + 1 for g in df}
        M = np.zeros((N, len(vocab)))
        for r, g in enumerate(grams):
            for tok, cnt in g.items():
                M[r, vocab[tok]] = cnt * idf[tok]
        norm = np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        return M / norm

    def cost(self, src_cols, tgt_cols):
        docs = [self._doc(c) for c in src_cols] + [self._doc(c) for c in tgt_cols]
        V = self._tfidf(docs)
        n_s = len(src_cols)
        sim = V[:n_s] @ V[n_s:].T          # cosine in [0,1]
        return 1.0 - np.clip(sim, 0.0, 1.0)


class SentenceTransformerScorer(Scorer):
    """REAL semantic scorer. Requires `pip install sentence-transformers`.
    Drop-in replacement for LexicalNameScorer. Network needed for model download."""
    def __init__(self, model_name="all-MiniLM-L6-v2", device="cpu"):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model = SentenceTransformer(model_name, device=device)

    def get_semantic_dist_and_logits(self, src_cols, tgt_cols):
        # 1. Считаем семантическую стоимость через существующий метод
        # (предполагаю, что у вас есть метод compute_dist или похожий)
        M_sem = self.cost(src_cols, tgt_cols)        
        # 2. Получаем логиты. 
        # Пока мы используем заглушку, чтобы пайплайн запустился.
        # В будущем мы заменим это на реальные логиты вашего BERT-энкодера.
        # shape: (n_src, n_tgt)
        logits = np.ones((len(src_cols), len(tgt_cols))) * 2.0 
        
        return M_sem, logits
    
    def _doc(self, c):
        return f"{c.table} {c.name.replace('_', ' ')}"

    def cost(self, src_cols, tgt_cols):
        import torch
        s = self.model.encode([self._doc(c) for c in src_cols], convert_to_tensor=True)
        t = self.model.encode([self._doc(c) for c in tgt_cols], convert_to_tensor=True)
        sim = torch.nn.functional.cosine_similarity(s.unsqueeze(1), t.unsqueeze(0), dim=-1)
        sim = sim.clamp(0, 1).cpu().numpy()
        return 1.0 - sim


class VDPScorer(Scorer):
    """Instance-based profile distance -> similarity via exp(-d / robust_scale).
    Scale is data-driven (median pairwise distance), NOT a magic constant."""
    def cost(self, src_cols, tgt_cols):
        S, T = build_vdp_matrix(src_cols, tgt_cols)
        d = np.linalg.norm(S[:, None, :] - T[None, :, :], axis=-1)   # euclidean
        scale = np.median(d) + 1e-9
        sim = np.exp(-d / scale)            # in (0,1]
        return 1.0 - sim


class ValueOverlapScorer(Scorer):
    """Instance-based: Jaccard пересечения множеств ФАКТИЧЕСКИХ значений колонок.
    Имя-независим → силён, когда значения целы (бакет cryptic: имя испорчено, значения те же).
    Бесполезен при сдвиге дистрибуции (cryptic_shift: значения изменены) — это зона признаков
    формы (skew/kurt в VDP), не пересечения."""
    def cost(self, src_cols, tgt_cols):
        S = [set(str(v) for v in c.values if v is not None) for c in src_cols]
        T = [set(str(v) for v in c.values if v is not None) for c in tgt_cols]
        out = np.ones((len(S), len(T)), dtype=float)
        for i, a in enumerate(S):
            if not a:
                continue
            for j, b in enumerate(T):
                if not b:
                    continue
                inter = len(a & b)
                if inter:
                    out[i, j] = 1.0 - inter / len(a | b)        # 1 − Jaccard
        return out


class HybridScorer(Scorer):
    """cost = 1 - (alpha * sem_sim + (1-alpha) * vdp_sim). Both sims in [0,1]."""
    def __init__(self, semantic: Scorer, profile: Scorer, alpha: float = 0.5):
        self.semantic, self.profile, self.alpha = semantic, profile, alpha

    def cost(self, src_cols, tgt_cols):
        sem_sim = 1.0 - self.semantic.cost(src_cols, tgt_cols)
        vdp_sim = 1.0 - self.profile.cost(src_cols, tgt_cols)
        combined = self.alpha * sem_sim + (1 - self.alpha) * vdp_sim
        return 1.0 - np.clip(combined, 0.0, 1.0)


# =============================================================================
# 5. MATCHER with rejection (no-match is first-class) + optional 1:many
# =============================================================================

def match(cost: np.ndarray, src_cols, tgt_cols, threshold: float, unique: bool = True):
    """Greedy threshold matcher.
    unique=True  -> 1:1 with rejection (realistic deploy). Caps recall on splits.
    unique=False -> accept all pairs above threshold (recovers 1:many, costs precision).
    Returns (pred_pairs:set, top1_conf:dict[src_id]->(tgt_id, confidence))."""
    sim = 1.0 - cost
    n_s, n_t = sim.shape
    # top-1 per source for calibration (independent of threshold)
    top1 = {}
    for i in range(n_s):
        j = int(np.argmax(sim[i]))
        top1[src_cols[i].id] = (tgt_cols[j].id, float(sim[i, j]))

    pred = set()
    if unique:
        order = sorted(((sim[i, j], i, j) for i in range(n_s) for j in range(n_t)),
                       reverse=True)
        used_s, used_t = set(), set()
        for s_val, i, j in order:
            if s_val < threshold:
                break
            if i in used_s or j in used_t:
                continue
            pred.add((src_cols[i].id, tgt_cols[j].id))
            used_s.add(i); used_t.add(j)
    else:
        for i in range(n_s):
            for j in range(n_t):
                if sim[i, j] >= threshold:
                    pred.add((src_cols[i].id, tgt_cols[j].id))
    return pred, top1


# =============================================================================
# 6. METRICS — pair-level P/R/F1, PR curve, AUPRC, per-bucket recall, ECE
# =============================================================================

def prf(pred: set, gold: set):
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def pr_curve(cost, src_cols, tgt_cols, gold, thresholds, unique=True):
    pts = []
    for t in thresholds:
        pred, _ = match(cost, src_cols, tgt_cols, t, unique=unique)
        p, r, f1 = prf(pred, gold)
        pts.append((t, p, r, f1))
    return pts


def auprc(pts):
    """Area under precision-recall curve via trapezoid over sorted recall."""
    pr = sorted({(r, p) for _, p, r, _ in pts})
    if len(pr) < 2:
        return pr[0][1] if pr else 0.0
    rs = [r for r, _ in pr]; ps = [p for _, p in pr]
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # numpy>=2.0 rename
    return float(trap(ps, rs))


def best_f1(pts):
    return max(pts, key=lambda x: x[3])  # (t, p, r, f1)


def per_bucket_recall(cost, src_cols, tgt_cols, gold, bucket, threshold, unique=True):
    pred, _ = match(cost, src_cols, tgt_cols, threshold, unique=unique)
    got = defaultdict(int); tot = defaultdict(int)
    for pair in gold:
        b = bucket.get(pair, "other")
        tot[b] += 1
        if pair in pred:
            got[b] += 1
    # false-friend = false positives onto the known FF target table "hr"
    ff_ids = {c.id for c in tgt_cols if c.table == "hr"}
    ff_fp = sum(1 for (s, t) in pred if t in ff_ids)
    return {b: (got[b] / tot[b] if tot[b] else 0.0, tot[b]) for b in tot}, ff_fp


def ece(top1: dict, gold: set, n_bins=10):
    """Expected Calibration Error of top-1 confidence vs empirical correctness."""
    items = []
    gold_src = {s: t for (s, t) in gold}  # first gold tgt per src (approx)
    for s, (t, conf) in top1.items():
        correct = (s, t) in gold
        items.append((conf, int(correct)))
    if not items:
        return 0.0
    items.sort()
    e, N = 0.0, len(items)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        binned = [(c, y) for c, y in items if (lo <= c < hi) or (b == n_bins-1 and c == 1.0)]
        if not binned:
            continue
        conf = np.mean([c for c, _ in binned])
        acc = np.mean([y for _, y in binned])
        e += (len(binned) / N) * abs(conf - acc)
    return float(e)


# =============================================================================
# 7. alpha tuning on a TRAIN family, evaluation on a HELD-OUT test family
# =============================================================================

def tune_alpha(semantic_factory: Callable[[], Scorer], train_seeds, alphas, thresholds):
    """Pick alpha maximizing mean AUPRC across TRAIN seeds. Avoids test leakage."""
    best_a, best_score = None, -1.0
    for a in alphas:
        scores = []
        for seed in train_seeds:
            src, tgt, gold, _ = build_schema_pair(seed)
            h = HybridScorer(semantic_factory(), VDPScorer(), alpha=a)
            c = h.cost(src, tgt)
            scores.append(auprc(pr_curve(c, src, tgt, gold, thresholds)))
        m = float(np.mean(scores))
        if m > best_score:
            best_score, best_a = m, a
    return best_a, best_score


# =============================================================================
# 8. DEMO RUNNER
# =============================================================================

def evaluate_scorer(name, scorer, src, tgt, gold, bucket, thresholds, op_threshold=None):
    cost = scorer.cost(src, tgt)
    pts = pr_curve(cost, src, tgt, gold, thresholds)
    t, p, r, f1 = best_f1(pts)
    au = auprc(pts)
    op = op_threshold if op_threshold is not None else t
    buckets, ff_fp = per_bucket_recall(cost, src, tgt, gold, bucket, op)
    _, top1 = match(cost, src, tgt, op)
    cal = ece(top1, gold)
    return dict(name=name, auprc=au, best_f1=f1, best_t=t, P=p, R=r,
                buckets=buckets, ff_fp=ff_fp, ece=cal, op=op)


def main():
    thresholds = [round(x, 3) for x in np.linspace(0.05, 0.99, 40)]
    alphas = [0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]

    # ---- which semantic backend? real BERT if available, else lexical stand-in
    def semantic_factory():
        try:
            return SentenceTransformerScorer()
        except Exception:
            return LexicalNameScorer()

    backend = "SentenceTransformer (real)" if isinstance(semantic_factory(), SentenceTransformerScorer) \
        else "LexicalNameScorer (numpy stand-in — METHOD validation only)"

    # ---- tune alpha on TRAIN seeds, evaluate on HELD-OUT test seed ----------
    train_seeds = [101, 102, 103]
    test_seed = 202
    alpha, train_au = tune_alpha(semantic_factory, train_seeds, alphas, thresholds)

    src, tgt, gold, bucket = build_schema_pair(test_seed)

    # difficulty composition
    comp = Counter(bucket[p] for p in gold)
    ff_count = sum(1 for c in tgt if c.table == "hr")
    src_only = sum(1 for c in src if c.table == "extra")
    tgt_only = sum(1 for c in tgt if c.table == "extra")

    print("=" * 74)
    print(f"HARD-EVAL  |  semantic backend: {backend}")
    print(f"src cols={len(src)}  tgt cols={len(tgt)}  gold pairs={len(gold)}")
    print(f"tuned alpha={alpha} (mean train AUPRC={train_au:.3f}, on seeds {train_seeds})")
    print(f"difficulty buckets (gold): {dict(comp)}")
    print(f"false-friend traps={ff_count}  src-only={src_only}  tgt-only={tgt_only}")
    print("=" * 74)

    scorers = {
        "name_only": LexicalNameScorer() if backend.startswith("Lexical") else semantic_factory(),
        "vdp_only":  VDPScorer(),
        "hybrid":    HybridScorer(semantic_factory(), VDPScorer(), alpha=alpha),
    }

    results = {n: evaluate_scorer(n, s, src, tgt, gold, bucket, thresholds)
               for n, s in scorers.items()}

    # use the HYBRID best threshold as the shared operating point for buckets
    op = results["hybrid"]["best_t"]
    results = {n: evaluate_scorer(n, s, src, tgt, gold, bucket, thresholds, op_threshold=op)
               for n, s in scorers.items()}

    print(f"\nHeadline (PR over threshold sweep; AUPRC is the verdict):")
    print(f"{'scorer':<12}{'AUPRC':>8}{'bestF1':>8}{'P@op':>7}{'R@op':>7}{'FF_FP':>7}{'ECE':>7}")
    for n in ["name_only", "vdp_only", "hybrid"]:
        x = results[n]
        print(f"{n:<12}{x['auprc']:>8.3f}{x['best_f1']:>8.3f}{x['P']:>7.2f}{x['R']:>7.2f}"
              f"{x['ff_fp']:>7d}{x['ece']:>7.3f}")
    print(f"(shared operating threshold = {op:.3f}; FF_FP = false matches onto trap table)")

    print(f"\nPer-bucket RECALL at shared op threshold (WHERE each method wins/loses):")
    all_b = sorted({b for r in results.values() for b in r["buckets"]})
    print(f"{'bucket':<16}" + "".join(f"{n:>12}" for n in ["name_only", "vdp_only", "hybrid"]))
    for b in all_b:
        row = f"{b:<16}"
        for n in ["name_only", "vdp_only", "hybrid"]:
            rec, tot = results[n]["buckets"].get(b, (0.0, 0))
            row += f"{rec:>9.2f}/{tot:<2d}"
        print(row)

    print("\nReading the table:")
    print(" - clean ~1.0 everywhere = sanity OK (this is the old 'identity test'; means nothing more).")
    print(" - cryptic: name_only should drop, vdp_only should hold => proves VDP earns its place.")
    print(" - shifted: vdp_only should drop, name_only should hold => proves shift is real.")
    print(" - false_friend FF_FP: lower is better; name_only should over-match here.")
    print(" - split recall <=0.5 in unique 1:1 mode = STRUCTURAL cap of assignment, not a tuning bug.")
    print(" - VERDICT: hybrid is justified ONLY if its AUPRC beats BOTH baselines.")


if __name__ == "__main__":
    main()