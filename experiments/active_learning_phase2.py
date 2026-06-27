"""
Active-Learning experiment, PHASE 2 — does querying by OT uncertainty beat random (and margin)?

Phase 1 showed Valentine is bimodal (clean OR all-cryptic), with almost no MIXED pairs — and mixed
is exactly where active learning (AL) can matter. So we GENERATE mixed pairs with a controlled
cryptic fraction rho: take a readable base schema, rename+rescale a rho fraction of its columns
(cryptic_shift: name useless, raw values shifted, identity match preserved), keep the rest as
readable anchors. We sweep rho and, for each, build F1(K) curves — F1 of the final mutual-top
mapping after the oracle has answered K queries — for three query strategies:

  active : ask the column with the highest entropy of its (normalized) pi row first
  margin : ask the column with the smallest top1-top2 margin first
  random : ask a random column (median over seeds)

An answered query is a HARD CONSTRAINT: the source row AND target column are removed and Sinkhorn is
re-run on the remainder, so revealing a label also sharpens the coupling for the rest (the point of
doing AL on optimal transport, not just label reveal).

Honest, falsifiable design:
  - rho -> 0  : all readable -> the three curves should COINCIDE (AL not needed; control).
  - rho mid   : readable anchors + cryptic gaps -> AL should beat random AND margin if it helps.
  - rho -> 1  : no anchors -> uncertainty is uniform; AL may STALL (a real boundary if so).
  - margin is a strong competitor, not just random: if active ~ margin, prefer margin (it is the
    delta you already have). Active must beat BOTH to justify entropy.

Bases:
  --data <dir>   : use the source schemas of the CLEAN Valentine pairs (real names + values).
  --synthetic    : generate base schemas (no data needed; also the in-repo self-test).

Run:
  python active_learning_phase2.py --synthetic
  python active_learning_phase2.py --data ./Valentine-datasets
"""
import argparse, os, glob, json, sys
import numpy as np

try:
    from stabrium.matcher import _name_cost, _vdp_cost, _sinkhorn, _as_numeric
except ModuleNotFoundError:                      # run from experiments/ without `pip install -e .`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from stabrium.matcher import _name_cost, _vdp_cost, _sinkhorn, _as_numeric

ALPHA = 0.5
EPS = 0.05
RHOS = [0.2, 0.4, 0.6, 0.8]
STRATEGIES = ["active", "margin", "random"]
N_BASES = 12          # how many base schemas to average over
RANDOM_SEEDS = 5      # seeds for the random strategy (median + band)
CORRUPT_SEEDS = 3     # corruption realizations per base


# --------------------------- base schemas ---------------------------
def synthetic_bases(n_bases, rng):
    """Generate readable base schemas that are deliberately AMBIGUOUS: many columns share nearly the
    same distribution shape (a confusable continuum), so once a fraction is renamed+shifted, VDP
    alone cannot disambiguate them and querying the right ones matters. Each column still gets a tiny
    unique perturbation so a correct (if weak) match exists."""
    fam_names = ["age", "price", "score", "count", "amount", "ratio", "weight", "delay",
                 "size", "rate", "volume", "height", "depth", "load", "temp", "level",
                 "span", "tally", "yield", "drift"]
    bases = []
    for _ in range(n_bases):
        ncol = int(rng.integers(12, len(fam_names) + 1))
        names = list(rng.choice(fam_names, size=ncol, replace=False))
        cols = []
        for i in range(ncol):
            # lognormal with sigma in a TIGHT band and FEW samples -> skew/kurt estimates are noisy
            # and neighbouring columns are statistically confusable (intermediate ambiguity, where AL
            # can actually help). The small monotone sigma step is the only true distinguisher.
            sigma = 0.45 + 0.006 * i + rng.uniform(-0.003, 0.003)
            m = rng.uniform(5, 40)
            v = rng.lognormal(np.log(m), sigma, 60)
            cols.append(v.astype(float).tolist())
        bases.append((names, cols))
    return bases


def _find(d, *pats):
    for p in pats:
        hits = sorted(glob.glob(os.path.join(d, p)))
        if hits:
            return hits[0]
    return None


def clean_valentine_bases(data_dir, n_bases, rng, tau=0.6):
    """Pick CLEAN Valentine pairs (most names readable) and return their SOURCE schemas."""
    import pandas as pd
    from active_learning_phase1 import pair_similarities  # reuse validated cryptic detection
    cands = []
    for root, _d, _f in os.walk(data_dir):
        s = _find(root, "*_source.csv", "source_table.csv", "*source*.csv")
        t = _find(root, "*_target.csv", "target_table.csv", "*target*.csv")
        g = _find(root, "*_mapping.json", "ground_truth.json", "*mapping*.json")
        if not (s and t and g):
            continue
        try:
            sims = pair_similarities(s, t, g)
        except Exception:
            continue
        if sims is None or len(sims) == 0:
            continue
        if float(np.mean(sims < tau)) < 0.20:      # Clean
            cands.append(s)
    rng.shuffle(cands)
    bases = []
    for s in cands[: n_bases * 2]:
        try:
            df = pd.read_csv(s)
            names = [str(c) for c in df.columns]
            cols = [list(df[c].values) for c in df.columns]
            if 6 <= len(names) <= 40:
                bases.append((names, cols))
        except Exception:
            continue
        if len(bases) >= n_bases:
            break
    return bases


# --------------------------- corruption (controlled mixed pair) ---------------------------
def make_mixed_pair(names, values, rho, rng):
    """Build a target schema from the base. Every target column is a fresh bootstrap RESAMPLE of its
    source column (a different sample of the same quantity -> skew/kurt close but not identical, i.e.
    real matching uncertainty). A rho fraction is additionally renamed to f_NNNN and affinely
    rescaled (cryptic_shift: name useless, raw values shifted). Identity ground truth is preserved."""
    n = len(names)
    k = int(round(rho * n))
    cryptic = set(rng.permutation(n)[:k].tolist())
    tnames, tvals, cnt = [], [], 0
    for i in range(n):
        src = list(values[i])
        boot = list(rng.choice(np.asarray(src, dtype=object), size=len(src), replace=True))  # different sample
        if i in cryptic:
            tnames.append(f"f_{cnt:04d}"); cnt += 1
            num = _as_numeric(boot)
            if len(num) >= 0.8 * max(len(boot), 1) and np.std(num) > 1e-9:   # numeric -> affine shift
                a = float(rng.choice([2, 5, 10, 50])); b = rng.uniform(-1, 1) * np.std(num) * 3
                boot = (a * np.asarray([float(x) for x in boot]) + b).tolist()
        else:
            tnames.append(names[i])
        tvals.append(boot)
    gold = {names[i]: tnames[i] for i in range(n)}        # identity
    return tnames, tvals, gold


# --------------------------- F1(K) curve for one strategy on one pair ---------------------------
def f1_curve(sn, sv, tn, tv, gold, strategy, eps, rng):
    ns, nt = len(sn), len(tn)
    M = np.nan_to_num(ALPHA * _name_cost(sn, tn) + (1 - ALPHA) * _vdp_cost(sv, tv), nan=1.0)
    P0 = _sinkhorn(M, eps); P0 = P0 / (P0.max() + 1e-12)
    row = P0 / (P0.sum(1, keepdims=True) + 1e-12)
    if strategy == "active":
        order = list(np.argsort(-(-(row * np.log(row + 1e-12)).sum(1))))   # highest entropy first
    elif strategy == "margin":
        part = np.sort(row, 1)[:, ::-1]
        marg = part[:, 0] - part[:, 1] if nt > 1 else np.ones(ns)
        order = list(np.argsort(marg))                                     # smallest margin first
    else:
        order = list(rng.permutation(ns))
    ti = {t: j for j, t in enumerate(tn)}
    n_gold = len(gold)
    f1s = []
    for K in range(ns + 1):
        rev = set(order[:K])
        pred, rev_t = {}, set()
        for i in rev:                              # answered queries -> correct, hard-fixed
            pred[i] = gold[sn[i]]
            if gold[sn[i]] in ti:
                rev_t.add(ti[gold[sn[i]]])
        rem_s = [i for i in range(ns) if i not in rev]
        rem_t = [j for j in range(nt) if j not in rev_t]
        if rem_s and rem_t:                        # re-Sinkhorn on the remainder (constraint sharpens it)
            sub = M[np.ix_(rem_s, rem_t)]
            Ps = _sinkhorn(sub, eps); Ps = Ps / (Ps.max() + 1e-12)
            rb, cb = Ps.argmax(1), Ps.argmax(0)
            for a, i in enumerate(rem_s):
                j = int(rb[a])
                if int(cb[j]) == a:                # mutual-top emission
                    pred[i] = tn[rem_t[j]]
        correct = sum(1 for i, tname in pred.items() if gold.get(sn[i]) == tname)
        prec = correct / max(len(pred), 1); rec = correct / max(n_gold, 1)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    return np.array(f1s)


def resample_to_grid(f1s, grid):
    """Map F1 over K=0..ns onto a fixed fraction grid in [0,1] so curves of different sizes average."""
    ns = len(f1s) - 1
    x = np.linspace(0, 1, ns + 1)
    return np.interp(grid, x, f1s)


# --------------------------- run ---------------------------
def main():
    ap = argparse.ArgumentParser(description="Phase 2: active-learning F1(K) curves vs cryptic-fraction.")
    ap.add_argument("--data", default=None, help="Valentine root; uses CLEAN pairs' source schemas as bases")
    ap.add_argument("--synthetic", action="store_true", help="generate bases (no data needed; self-test)")
    ap.add_argument("--out-prefix", default="active_learning")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    if args.synthetic or not args.data:
        bases = synthetic_bases(N_BASES, rng)
        src = "synthetic"
    else:
        bases = clean_valentine_bases(args.data, N_BASES, rng)
        src = f"clean Valentine ({args.data})"
    if not bases:
        raise SystemExit("[no base schemas] use --synthetic, or check --data path.")
    print(f"bases: {len(bases)} ({src})\n")

    grid = np.linspace(0, 1, 21)                   # 0%,5%,...,100% of columns queried
    # results[rho][strategy] -> list of curves (on grid)
    results = {rho: {s: [] for s in STRATEGIES} for rho in RHOS}
    for rho in RHOS:
        for (names, values) in bases:
            for cs in range(CORRUPT_SEEDS):
                crng = np.random.default_rng(1000 * cs + 7)
                tn, tv, gold = make_mixed_pair(names, values, rho, crng)
                for strat in STRATEGIES:
                    if strat == "random":
                        for rs in range(RANDOM_SEEDS):
                            c = f1_curve(names, values, tn, tv, gold, "random",
                                         EPS, np.random.default_rng(50 * rs + 3))
                            results[rho]["random"].append(resample_to_grid(c, grid))
                    else:
                        c = f1_curve(names, values, tn, tv, gold, strat, EPS, crng)
                        results[rho][strat].append(resample_to_grid(c, grid))

    # report: K (as % of columns) to reach F1>=0.95, per rho per strategy
    print("=== queries (% of columns) to reach F1 >= 0.95 ===")
    print("rho".ljust(6) + "".join(s.rjust(10) for s in STRATEGIES))
    summary = {}
    for rho in RHOS:
        line = f"{rho:<6}"
        summary[rho] = {}
        for s in STRATEGIES:
            mean_curve = np.mean(results[rho][s], axis=0)
            hit = np.where(mean_curve >= 0.95)[0]
            frac = grid[hit[0]] if len(hit) else 1.0
            summary[rho][s] = float(frac)
            line += f"{frac:>10.2f}"
        print(line)
    print("\n(lower = fewer questions to near-perfect. active should be <= margin <= random where AL helps;")
    print(" all ~equal at low rho; active losing its edge at high rho is a real, reportable boundary.)")

    np.save(f"{args.out_prefix}_results.npy",
            {rho: {s: np.mean(results[rho][s], axis=0).tolist() for s in STRATEGIES} for rho in RHOS},
            allow_pickle=True)

    try:                                           # turnkey figure: one panel per rho
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        col = {"active": "#16a085", "margin": "#2980b9", "random": "#e67e22"}
        fig, axes = plt.subplots(1, len(RHOS), figsize=(4.2 * len(RHOS), 4.2), sharey=True)
        for ax, rho in zip(axes, RHOS):
            for s in STRATEGIES:
                curve = np.mean(results[rho][s], axis=0)
                ax.plot(grid * 100, curve, color=col[s], lw=2, marker="o", ms=3, label=s)
                if s == "random":
                    lo = np.percentile(results[rho][s], 25, axis=0)
                    hi = np.percentile(results[rho][s], 75, axis=0)
                    ax.fill_between(grid * 100, lo, hi, color=col[s], alpha=0.15)
            ax.axhline(0.95, ls=":", color="#888", lw=1)
            ax.set_title(f"cryptic fraction ρ={rho}"); ax.set_xlabel("% of columns queried")
            ax.set_ylim(0, 1.02); ax.grid(alpha=0.25)
        axes[0].set_ylabel("F1 of final mapping"); axes[0].legend(fontsize=9)
        fig.suptitle("Active learning on OT uncertainty: F1 vs queries, by cryptic fraction", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(f"{args.out_prefix}.png", dpi=130)
        print(f"\nsaved {args.out_prefix}.png and {args.out_prefix}_results.npy")
    except Exception as e:
        print(f"(figure skipped: {e})")


if __name__ == "__main__":
    main()
