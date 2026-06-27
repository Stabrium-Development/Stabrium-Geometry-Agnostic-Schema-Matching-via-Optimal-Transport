"""
Decisive experiment (value side): does scale/affine drift blind value-based column matching?

Setup: a pool of n numeric columns with diverse distribution shapes. The "drifted" target is
the SAME columns under an affine transform v -> a*v + b. Task: match each source column to its
drifted self. We sweep the scale factor a and measure matching accuracy for several signals.

Honest design: besides the naive raw-value matchers (what production drift tests actually use),
we include a z-NORMALIZED EMD baseline — a smart affine-invariant competitor — so we don't beat
a strawman. If skew/kurt are not uniquely required to survive scale drift, that is the result.
"""
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance, skew, kurtosis

N_COLS = 40
N_SAMPLES = 300
SCALES = [1, 1.5, 2, 3, 5, 10, 30, 100]
SEEDS = range(12)


def make_pool(rng, n):
    """n numeric columns with varied shapes (so matching is non-trivial)."""
    cols = []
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
    return cols


def drift(cols, a, rng):
    """Pure multiplicative scale drift v -> a*v (the unit-change case: cents->dollars, C->F scale).
    a=1 is the true no-drift baseline. Affine offset b only makes raw methods fail harder."""
    return [a * v for v in cols]


def _z(v):
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else v - v.mean()


def _feat_dist(fs, ft):
    """Euclidean distance between feature rows, standardized jointly over source+target."""
    pooled = np.vstack([fs, ft]); mu = pooled.mean(0); sd = pooled.std(0) + 1e-9
    fs = (fs - mu) / sd; ft = (ft - mu) / sd
    return np.linalg.norm(fs[:, None, :] - ft[None, :, :], axis=2)


def dist_matrix(method, src, tgt):
    n, m = len(src), len(tgt)
    if method == "mean_std":
        fs = np.array([[v.mean(), v.std()] for v in src])
        ft = np.array([[v.mean(), v.std()] for v in tgt])
        return _feat_dist(fs, ft)
    if method == "skew_kurt":                                  # affine-invariant (2 moments)
        fs = np.array([[skew(v), kurtosis(v)] for v in src])
        ft = np.array([[skew(v), kurtosis(v)] for v in tgt])
        return _feat_dist(fs, ft)
    D = np.zeros((n, m))
    if method == "ks_raw":
        for i in range(n):
            for j in range(m): D[i, j] = ks_2samp(src[i], tgt[j], method="asymp").statistic
    elif method == "emd_raw":
        for i in range(n):
            for j in range(m): D[i, j] = wasserstein_distance(src[i], tgt[j])
    elif method == "emd_z":                                    # affine-invariant (full z-dist)
        sz = [_z(v) for v in src]; tz = [_z(v) for v in tgt]
        for i in range(n):
            for j in range(m): D[i, j] = wasserstein_distance(sz[i], tz[j])
    return D


def accuracy(D):
    """Nearest-neighbour matching accuracy (identity is ground truth)."""
    pred = D.argmin(1)
    return np.mean(pred == np.arange(D.shape[0]))


METHODS = ["mean_std", "ks_raw", "emd_raw", "emd_z", "skew_kurt"]
LABEL = {"mean_std": "mean/std (raw)", "ks_raw": "KS test (raw)", "emd_raw": "EMD (raw)",
         "emd_z": "EMD (z-normalized)", "skew_kurt": "skew/kurt (affine-VDP)"}

results = {m: {a: [] for a in SCALES} for m in METHODS}
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    src = make_pool(rng, N_COLS)
    for a in SCALES:
        tgt = drift(src, a, rng)
        for m in METHODS:
            results[m][a].append(accuracy(dist_matrix(m, src, tgt)))

print(f"Matching accuracy under affine drift  (n={N_COLS} columns, chance={1/N_COLS:.3f}, "
      f"mean over {len(list(SEEDS))} seeds)\n")
header = "scale a:".ljust(22) + "".join(f"{a:>8}" for a in SCALES)
print(header); print("-" * len(header))
for m in METHODS:
    row = LABEL[m].ljust(22) + "".join(f"{np.mean(results[m][a]):>8.2f}" for a in SCALES)
    print(row)

print("\nRead: raw-value methods should decay toward chance as a grows (production drift tests")
print("go blind under scale drift). z-normalized EMD and skew/kurt are affine-invariant -> flat.")
print("If skew/kurt < emd_z but both flat: skew/kurt is a COMPACT affine fingerprint, not unique.")

# save curve data for the figure
np.save("/tmp/drift_results.npy", {m: {a: float(np.mean(results[m][a])) for a in SCALES} for m in METHODS},
        allow_pickle=True)
