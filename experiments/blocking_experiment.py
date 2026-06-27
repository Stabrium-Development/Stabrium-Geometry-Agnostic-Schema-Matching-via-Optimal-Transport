# blocking_experiment.py — влияние блокинга (Tier 1b) на метрики и масштабирование.
# Настоящий матчер: lexical name + VDP + энтропийный OT (как в stabrium_valentine).
# Корраптор даёт ground truth с бакетами; смотрим, режет ли блокинг cryptic-матчи (ядро метода).
import numpy as np, time
from real_schema_loader import Column
from schema_corruptor import corrupt_schema
from latent_relation_discovery import vdp_features
from hard_eval import LexicalNameScorer

RNG = np.random.default_rng(0)


class SG:                                    # минимальный SchemaGraph (corrupt_schema берёт .columns, .fk_edges)
    def __init__(self, cols, fk): self.columns = cols; self.fk_edges = fk


def make_base_schema(n):
    """n базовых колонок с РАЗЛИЧИМЫМИ распределениями (чтобы у VDP был сигнал)."""
    cols = []
    fams = ["normal", "expo", "lognorm", "uniform", "poisson", "bimodal"]
    for i in range(n):
        t = RNG.choice(["num", "num", "num", "cat", "date"])  # численных больше (там и сдвиги)
        if t == "num":
            f = fams[i % len(fams)]; m = RNG.uniform(1, 100)
            if f == "normal":   v = RNG.normal(m, m * 0.3, 300)
            elif f == "expo":   v = RNG.exponential(m, 300)
            elif f == "lognorm":v = RNG.lognormal(np.log(m), 0.5, 300)
            elif f == "uniform":v = RNG.uniform(0, m, 300)
            elif f == "poisson":v = RNG.poisson(m, 300).astype(float)
            else:               v = np.concatenate([RNG.normal(m, 5, 150), RNG.normal(m * 2, 5, 150)])
            vals = v.tolist()
        elif t == "cat":
            k = RNG.integers(3, 12); vocab = [f"v{i}_{j}" for j in range(k)]
            vals = list(RNG.choice(vocab, 300))
        else:
            vals = list((RNG.integers(0, 3650, 300) + 18000).tolist())  # date-подобные
        cols.append(Column(id=f"base.c{i}_{t}", table="base", name=f"c{i}_{t}",
                            concept=f"base.c{i}", values=vals, dtype_hint=t))
    return SG(cols, [])


def matcher_cost(src, tgt, alpha=0.5):
    """Точно как StabriumMatcher: alpha*name + (1-alpha)*vdp_dist."""
    name = np.nan_to_num(np.asarray(LexicalNameScorer().cost(src, tgt), float), nan=1.0)
    fs, ft = vdp_features(src, tgt)
    fs = np.nan_to_num(fs.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    ft = np.nan_to_num(ft.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    d = np.linalg.norm(fs[:, None, :] - ft[None, :, :], axis=2); d /= (d.max() + 1e-9)
    cost = alpha * name + (1 - alpha) * d
    return np.nan_to_num(cost, nan=1.0), name


def _lse(a, ax):
    m = a.max(axis=ax, keepdims=True); return (m + np.log(np.exp(a - m).sum(axis=ax, keepdims=True))).squeeze(ax)


def sinkhorn(M, eps=0.05, it=50):
    K = -M / eps; f = np.zeros(M.shape[0]); g = np.zeros(M.shape[1])
    lp = np.log(np.full(M.shape[0], 1 / M.shape[0])); lq = np.log(np.full(M.shape[1], 1 / M.shape[1]))
    for _ in range(it):
        f = eps * (lp - _lse(K + (g / eps)[None, :], 1)); g = eps * (lq - _lse(K.T + (f / eps)[None, :], 1))
    return np.exp(K + (f / eps)[:, None] + (g / eps)[None, :])


def score_from_cost(cost, mask=None):
    c = cost.copy()
    if mask is not None:
        c[~mask] = 1.0                       # запрещённые пары → максимальная стоимость
    pi = sinkhorn(c); s = pi / (pi.max() + 1e-12)
    if mask is not None:
        s[~mask] = 0.0                       # и обнуляем скор (не могут быть матчем)
    return s


def metrics(score, src, tgt, gold, bucket):
    ng = len(gold)
    idx = {c.id: i for i, c in enumerate(src)}; jdx = {c.id: j for j, c in enumerate(tgt)}
    # recall@GT (top-|gold| по скору) + per-bucket recovered
    flat = [(score[i, j], i, j) for i in range(len(src)) for j in range(len(tgt))]
    flat.sort(reverse=True)
    topgt = set((i, j) for _, i, j in flat[:ng])
    gold_ij = {(idx[s], jdx[t]) for s, t in gold}
    rgt = len(topgt & gold_ij) / max(ng, 1)
    by = {}
    for (s, t), b in bucket.items():
        if s in idx and t in jdx:
            by.setdefault(b, [0, 0]); by[b][1] += 1
            if (idx[s], jdx[t]) in topgt: by[b][0] += 1
    # mutual-top → precision/recall/F1
    rowbest = score.argmax(1); colbest = score.argmax(0)
    emit = {(i, int(rowbest[i])) for i in range(len(src)) if colbest[rowbest[i]] == i and score[i, rowbest[i]] > 0}
    tp = len(emit & gold_ij)
    P = tp / max(len(emit), 1); R = tp / max(ng, 1); F1 = 2 * P * R / max(P + R, 1e-9)
    return dict(rgt=rgt, P=P, R=R, F1=F1, by={b: v[0] / v[1] for b, v in by.items()})


def main():
    print("="*78)
    print("ЭКСПЕРИМЕНТ 1 — влияние блокинга на метрики (по бакетам), n=160")
    print("="*78)
    sg = make_base_schema(160)
    src, tgt, gold, bucket = corrupt_schema(sg, seed=7, cryptic_rate=0.30, shift_rate=0.15, no_match_rate=0.10)
    from collections import Counter
    print(f"src={len(src)} tgt={len(tgt)} gold={len(gold)} | бакеты: {dict(Counter(bucket.values()))}\n")
    cost, name = matcher_cost(src, tgt)
    type_compat = np.array([[s.dtype_hint == t.dtype_hint for t in tgt] for s in src])

    modes = {
        "dense (без блокинга)":     None,
        "type-блокинг":             type_compat,
        "name-блокинг (τ=0.6)":     name <= 0.6,
        "name-блокинг (τ=0.4)":     name <= 0.4,
        "type + name (τ=0.6)":      type_compat & (name <= 0.6),
    }
    buckets_order = ["clean", "synonym", "shifted", "cryptic", "cryptic_shift"]
    print(f"{'режим':24s}{'F1':>7s}{'P':>7s}{'R':>7s}{'R@GT':>7s}{'prune%':>8s}  | recall по бакетам")
    base = None
    for name_m, mask in modes.items():
        prune = 0.0 if mask is None else 100 * (1 - mask.mean())
        s = score_from_cost(cost, mask)
        m = metrics(s, src, tgt, gold, bucket)
        if base is None: base = m
        bk = "  ".join(f"{b[:4]}={m['by'].get(b, float('nan')):.2f}" for b in buckets_order if b in m['by'])
        print(f"{name_m:24s}{m['F1']:>7.3f}{m['P']:>7.3f}{m['R']:>7.3f}{m['rgt']:>7.3f}{prune:>7.1f}%  | {bk}")

    print("\nЧитать: type-блокинг должен сохранить метрики (corruptor сохраняет dtype у true-матчей).")
    print("name-блокинг должен ОБВАЛИТЬ recall на cryptic/cryptic_shift (имя там = f_NNNN, отрезается).\n")

    print("="*78)
    print("ЭКСПЕРИМЕНТ 2 — масштабирование времени (dense pipeline), prune% как прокси ускорения")
    print("="*78)
    print(f"{'n':>6s}{'sec':>9s}{'type-prune%':>13s}  (плоский матч O(n^2); блокинг ускоряет ∝ prune%)")
    for n in [50, 100, 200, 400]:
        sg = make_base_schema(n)
        src, tgt, gold, bucket = corrupt_schema(sg, seed=7)
        t0 = time.time(); cost, name = matcher_cost(src, tgt); s = score_from_cost(cost); dt = time.time() - t0
        tc = np.array([[a.dtype_hint == b.dtype_hint for b in tgt] for a in src])
        print(f"{n:>6d}{dt:>9.3f}{100*(1-tc.mean()):>12.1f}%")


if __name__ == "__main__":
    main()
