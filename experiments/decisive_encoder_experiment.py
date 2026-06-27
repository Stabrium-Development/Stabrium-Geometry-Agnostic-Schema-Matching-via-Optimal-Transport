"""
Decisive experiment — encoder side. Do real text/LLM encoders survive scale drift?

Same pool + scale-drift sweep as the value-side experiment, but the matcher is a real text
encoder applied to a serialized column (name and/or sample values) — the way LLM-based schema
matchers work. We test two drift conditions and compare against the affine-invariant in-house
signals (skew/kurt and z-normalized EMD) on the SAME columns.

Conditions
  - name_stable : values rescaled v -> a*v, the column NAME is unchanged.
  - renamed     : values rescaled AND the name replaced by an opaque token (f_0001) — the true
                  "invisible drift" case where both signals an encoder relies on are gone.

Encoders
  --encoder minilm   sentence-transformers all-MiniLM-L6-v2     (pip install sentence-transformers)
  --encoder openai   OpenAI text-embedding-3-small              (pip install openai; OPENAI_API_KEY)
  --encoder mock     deterministic char-trigram hash embedding  (offline SELF-TEST of the harness only)

Run locally:
  python decisive_encoder_experiment.py --encoder minilm
  python decisive_encoder_experiment.py --encoder openai --seeds 3

Honesty notes are printed at the end. Standard LLM-matchers serialize RAW values; a practitioner
who z-normalized values before serializing would inherit the affine-invariance of EMD(z) below —
that alternative is exactly the point of including the z-EMD baseline.
"""
import argparse
import numpy as np
from scipy.stats import wasserstein_distance, skew, kurtosis

N_COLS = 40
N_SAMPLES = 300
K_SHOW = 20                       # how many sample values get serialized into the text
SCALES = [1, 1.5, 2, 3, 5, 10, 30, 100]


# ----------------------------- data: same pool + drift as the value-side run -----------------------------
def make_pool(rng, n):
    cols, names = [], []
    fam_name = ["normal", "expo", "lognorm", "uniform", "gamma", "beta", "bimodal", "studentt"]
    for i in range(n):
        fam = i % 8
        m = rng.uniform(1, 50)
        if fam == 0:   v = rng.normal(m, m * 0.3, N_SAMPLES)
        elif fam == 1: v = rng.exponential(m, N_SAMPLES)
        elif fam == 2: v = rng.lognormal(np.log(m), rng.uniform(0.3, 0.8), N_SAMPLES)
        elif fam == 3: v = rng.uniform(0, m, N_SAMPLES)
        elif fam == 4: v = rng.gamma(rng.uniform(1.5, 6), m / 3, N_SAMPLES)
        elif fam == 5: v = rng.beta(rng.uniform(0.5, 3), rng.uniform(0.5, 3), N_SAMPLES) * m
        elif fam == 6: v = np.concatenate([rng.normal(m, 3, N_SAMPLES // 2),
                                           rng.normal(m * 2.5, 3, N_SAMPLES - N_SAMPLES // 2)])
        else:          v = rng.standard_t(rng.uniform(3, 12), N_SAMPLES) * m * 0.2 + m
        cols.append(v.astype(float))
        names.append(f"col_{i:02d}_{fam_name[fam]}")          # plausible, semi-informative names
    return cols, names


def serialize(name, values, mode):
    sval = ", ".join(f"{x:.4g}" for x in values[:K_SHOW])
    if mode == "name":   return name
    if mode == "values": return sval
    return f"column name: {name}; sample values: {sval}"      # name+values (LLM-matcher style)


# ----------------------------- encoders -----------------------------
def get_encoder(kind, model=None):
    if kind == "mock":
        DIM = 256
        def enc(texts):
            out = np.zeros((len(texts), DIM))
            for r, t in enumerate(texts):
                s = f"  {t.lower()}  "
                for i in range(len(s) - 2):
                    out[r, hash(s[i:i + 3]) % DIM] += 1.0
            n = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
            return out / n
        return enc
    if kind == "minilm":
        from sentence_transformers import SentenceTransformer
        sm = SentenceTransformer(model or "all-MiniLM-L6-v2")
        return lambda texts: np.asarray(sm.encode(list(texts), normalize_embeddings=True))
    if kind == "openai":
        from openai import OpenAI
        client = OpenAI()
        mdl = model or "text-embedding-3-small"
        def enc(texts):
            r = client.embeddings.create(model=mdl, input=list(texts))
            e = np.asarray([d.embedding for d in r.data])
            return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        return enc
    raise ValueError(kind)


def cosine_dist(Es, Et):
    return 1.0 - Es @ Et.T                                    # rows already L2-normalized


# ----------------------------- affine-invariant in-house baselines (same pool) -----------------------------
def _feat_dist(fs, ft):
    pooled = np.vstack([fs, ft]); mu = pooled.mean(0); sd = pooled.std(0) + 1e-9
    return np.linalg.norm(((fs - mu) / sd)[:, None, :] - ((ft - mu) / sd)[None, :, :], axis=2)


def skewkurt_dist(src, tgt):
    fs = np.array([[skew(v), kurtosis(v)] for v in src])
    ft = np.array([[skew(v), kurtosis(v)] for v in tgt])
    return _feat_dist(fs, ft)


def emd_z_dist(src, tgt):
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    sz, tz = [z(v) for v in src], [z(v) for v in tgt]
    D = np.zeros((len(src), len(tgt)))
    for i in range(len(src)):
        for j in range(len(tgt)): D[i, j] = wasserstein_distance(sz[i], tz[j])
    return D


def accuracy(D):
    return float(np.mean(D.argmin(1) == np.arange(D.shape[0])))


# ----------------------------- run -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="mock", choices=["mock", "minilm", "openai"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out-prefix", default="encoder_drift")
    args = ap.parse_args()

    enc = get_encoder(args.encoder, args.model)
    ser_modes = ["name", "name_values", "values"]
    ser_key = {"name": "name", "name_values": "name_values", "values": "values"}
    conditions = ["name_stable", "renamed"]
    rows = ser_modes + ["skew_kurt", "emd_z"]
    acc = {c: {r: {a: [] for a in SCALES} for r in rows} for c in conditions}

    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        src, names = make_pool(rng, N_COLS)
        # cache source embeddings (source is fixed across scales) per serialization
        Es = {m: enc([serialize(n, v, "name_values" if m == "name_values" else m)
                      for n, v in zip(names, src)]) for m in ser_modes}
        for cond in conditions:
            tnames = names if cond == "name_stable" else [f"f_{i:04d}" for i in range(N_COLS)]
            for a in SCALES:
                tgt = [a * v for v in src]
                for m in ser_modes:
                    Et = enc([serialize(tn, v, "name_values" if m == "name_values" else m)
                              for tn, v in zip(tnames, tgt)])
                    acc[cond][m][a].append(accuracy(cosine_dist(Es[m], Et)))
                acc[cond]["skew_kurt"][a].append(accuracy(skewkurt_dist(src, tgt)))
                acc[cond]["emd_z"][a].append(accuracy(emd_z_dist(src, tgt)))

    label = {"name": "encoder: name only", "name_values": "encoder: name+values",
             "values": "encoder: values only", "skew_kurt": "skew/kurt (affine-VDP)",
             "emd_z": "EMD (z-normalized)"}
    for cond in conditions:
        print(f"\n=== condition: {cond} === encoder={args.encoder}  "
              f"(n={N_COLS}, chance={1/N_COLS:.3f}, mean over {args.seeds} seeds)")
        head = "scale a:".ljust(26) + "".join(f"{a:>7}" for a in SCALES)
        print(head); print("-" * len(head))
        for r in rows:
            print(label[r].ljust(26) + "".join(f"{np.mean(acc[cond][r][a]):>7.2f}" for a in SCALES))

    summ = {c: {r: {a: float(np.mean(acc[c][r][a])) for a in SCALES} for r in rows} for c in conditions}
    np.save(f"{args.out_prefix}_results.npy", summ, allow_pickle=True)
    print(f"\nsaved {args.out_prefix}_results.npy")

    try:                                                       # best-effort turnkey figure
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        sty = {"name": ("#9b59b6", "o"), "name_values": ("#c0392b", "s"), "values": ("#e67e22", "^"),
               "emd_z": ("#2980b9", "D"), "skew_kurt": ("#16a085", "*")}
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, cond in zip(axes, conditions):
            for r in rows:
                c, mk = sty[r]
                ax.plot(SCALES, [summ[cond][r][a] for a in SCALES], marker=mk, color=c, lw=2,
                        ms=10 if mk == "*" else 6, label=label[r],
                        zorder=3 if r in ("skew_kurt", "emd_z") else 2)
            ax.axhline(1 / N_COLS, ls=":", color="#888", lw=1)
            ax.set_xscale("log"); ax.set_xticks(SCALES); ax.set_xticklabels([str(s) for s in SCALES])
            ax.set_xlabel("scale factor a  (values v -> a*v)"); ax.set_ylim(-0.03, 1.06)
            ax.set_title(f"{cond}  (encoder={args.encoder})"); ax.grid(alpha=0.25, which="both")
        axes[0].set_ylabel("column-matching accuracy"); axes[0].legend(fontsize=8, loc="center right")
        fig.suptitle("Decisive experiment (encoder side): do real text encoders survive scale drift?",
                     fontsize=12)
        fig.tight_layout(); fig.savefig(f"{args.out_prefix}.png", dpi=130)
        print(f"saved {args.out_prefix}.png")
    except Exception as e:
        print(f"(figure skipped: {e})")
    print("\nExpected pattern to look for:")
    print("  renamed + rescaled: every encoder serialization collapses toward chance, while")
    print("    skew/kurt and EMD(z) stay flat -> confirms affine-VDP catches drift encoders miss.")
    print("  name_stable: name-only 'matches' trivially but is BLIND to the semantic shift")
    print("    (it never inspects values); name+values shows whether rescaled numbers break it.")
    print("  If an encoder stays high on RAW rescaled values, the unique edge weakens -> report it.")


if __name__ == "__main__":
    main()
