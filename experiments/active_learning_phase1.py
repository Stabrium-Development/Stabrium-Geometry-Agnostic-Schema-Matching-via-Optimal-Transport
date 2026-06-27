"""
Active-Learning experiment, PHASE 1 (cheap filter — no Sinkhorn, no torch, no valentine).

Goal: decide the lexical-similarity threshold tau below which a column name is "cryptic"
(uninformative for matching), so Phase 2 can split pairs into Clean vs Cryptic-heavy buckets.

For every Valentine pair we compute, for each ground-truth (source, target) column pair, the
char-3gram TF-IDF cosine similarity of their names — the SAME lexical signal the matcher uses
(reused from hard_eval.LexicalNameScorer). "cryptic" = similarity < tau. The pair's
cryptic-fraction is the share of its true pairs that are cryptic.

We print, for tau in {0.4, 0.6, 0.8}: the bucket split (Cryptic-heavy = fraction >= 0.30 vs
Clean), the distribution (deciles) of cryptic-fraction, and a per-family breakdown — so you can
pick a tau that yields a statistically usable count in BOTH buckets. Stop here and read the
numbers before running Phase 2.

Run:
    python active_learning_phase1.py --data ./Valentine-datasets
"""
import argparse, os, glob, json
import numpy as np
import pandas as pd
from collections import namedtuple
from hard_eval import LexicalNameScorer

TAUS = [0.4, 0.6, 0.8]
BUCKET = 0.30                       # Cryptic-heavy if cryptic-fraction >= BUCKET
FAMILIES = ["ChEMBL", "OpenData", "TPC-DI", "TPC_DI", "Magellan", "WikiData", "Wikidata"]
Col = namedtuple("Col", ["name", "table"])
scorer = LexicalNameScorer()


def discover_pairs(data_dir):
    """Recursively find folders holding (source, target, mapping) — native Valentine layout."""
    def one(d, *pats):
        for p in pats:
            hits = sorted(glob.glob(os.path.join(d, p)))
            if hits:
                return hits[0]
        return None
    pairs = []
    for root, _dirs, _files in os.walk(data_dir):
        s = one(root, "*_source.csv", "source_table.csv", "*source*.csv")
        t = one(root, "*_target.csv", "target_table.csv", "*target*.csv")
        g = one(root, "*_mapping.json", "ground_truth.json", "*mapping*.json")
        if s and t and g:
            pairs.append((root, s, t, g))
    return sorted(pairs)


def family_of(path):
    for f in FAMILIES:
        if f"{os.sep}{f}{os.sep}" in path or path.endswith(f"{os.sep}{f}"):
            return f.replace("TPC_DI", "TPC-DI").replace("Wikidata", "WikiData")
    return "other"


def pair_similarities(src_csv, tgt_csv, gt_json):
    """Return the array of name-similarities over the pair's ground-truth column pairs."""
    sdf = pd.read_csv(src_csv, nrows=5)          # names only -> read a few rows
    tdf = pd.read_csv(tgt_csv, nrows=5)
    raw = json.load(open(gt_json))
    matches = raw["matches"] if isinstance(raw, dict) and "matches" in raw else raw
    src_names, tgt_names = list(sdf.columns), list(tdf.columns)
    # name-only docs (no "source"/"target" table prefix): cryptic detection uses an ABSOLUTE
    # threshold, so the constant table token — harmless to the matcher's relative ranking — must
    # be dropped here, else even identical names fall below tau.
    scols = [Col(str(n), "") for n in src_names]
    tcols = [Col(str(n), "") for n in tgt_names]
    if not scols or not tcols:
        return None
    sim = 1.0 - scorer.cost(scols, tcols)        # [ns, nt] cosine in [0,1]
    si = {str(n): i for i, n in enumerate(src_names)}
    ti = {str(n): j for j, n in enumerate(tgt_names)}
    sims = []
    for m in matches:
        s, t = str(m["source_column"]), str(m["target_column"])
        if s in si and t in ti:
            sims.append(float(sim[si[s], ti[t]]))
    return np.array(sims) if sims else None


def main():
    ap = argparse.ArgumentParser(description="Phase 1: cryptic-fraction distribution for tau selection.")
    ap.add_argument("--data", default="./Valentine-datasets")
    args = ap.parse_args()
    if not os.path.isdir(args.data):
        raise SystemExit(f"[data not found] '{args.data}'. Zenodo DOI 10.5281/zenodo.5084605.")

    pairs = discover_pairs(args.data)
    if not pairs:
        raise SystemExit(f"[no pairs under '{args.data}'] expected <pair>_source.csv/_target.csv/_mapping.json.")
    print(f"found {len(pairs)} pairs under '{args.data}'\n")

    rows = []                                    # (family, {tau: cryptic_fraction})
    skipped = 0
    for root, s, t, g in pairs:
        try:
            sims = pair_similarities(s, t, g)
        except Exception as e:
            skipped += 1
            continue
        if sims is None or len(sims) == 0:
            skipped += 1
            continue
        frac = {tau: float(np.mean(sims < tau)) for tau in TAUS}
        rows.append((family_of(root), frac))
    if not rows:
        raise SystemExit("[no usable pairs] could not compute similarities. Check the data layout.")
    print(f"usable pairs: {len(rows)}  (skipped {skipped})\n")

    # 1) bucket split per tau
    print("=== bucket split per tau (Cryptic-heavy = cryptic-fraction >= 0.30) ===")
    print("tau".ljust(6) + "Cryptic-heavy".rjust(15) + "Clean".rjust(10) + "  (of %d)" % len(rows))
    for tau in TAUS:
        ch = sum(1 for _, fr in rows if fr[tau] >= BUCKET)
        print(f"{tau:<6}{ch:>15}{len(rows)-ch:>10}")

    # 2) distribution (deciles) of cryptic-fraction per tau
    print("\n=== cryptic-fraction distribution (deciles) per tau ===")
    qs = [0, 10, 25, 50, 75, 90, 100]
    print("tau".ljust(6) + "".join(f"p{q}".rjust(8) for q in qs))
    for tau in TAUS:
        vals = np.array([fr[tau] for _, fr in rows])
        print(f"{tau:<6}" + "".join(f"{np.percentile(vals, q):>8.2f}" for q in qs))

    # 3) per-family mean cryptic-fraction
    fams = sorted(set(f for f, _ in rows))
    print("\n=== mean cryptic-fraction by family (shows the benchmark's skew) ===")
    print("family".ljust(12) + "n".rjust(5) + "".join(f"tau={tau}".rjust(10) for tau in TAUS))
    for fam in fams:
        sub = [fr for f, fr in rows if f == fam]
        line = fam.ljust(12) + f"{len(sub):>5}"
        for tau in TAUS:
            line += f"{np.mean([fr[tau] for fr in sub]):>10.2f}"
        print(line)

    # 4) THREE buckets at tau=0.6 — the design question for Phase 2.
    #    Active learning is expected to help on MIXED pairs (readable anchors + cryptic gaps,
    #    where pi genuinely wavers); Clean needs no AL; All-cryptic has no anchors to exploit.
    TAU_MAIN = 0.6
    vals = np.array([fr[TAU_MAIN] for _, fr in rows])
    clean = int(np.sum(vals < 0.20))
    mixed = int(np.sum((vals >= 0.20) & (vals <= 0.80)))
    allc = int(np.sum(vals > 0.80))
    print(f"\n=== THREE buckets at tau={TAU_MAIN} (the Phase-2 split) ===")
    print(f"  Clean        (cryptic-fraction < 0.20):  {clean:>4}   (AL not needed — control)")
    print(f"  Mixed   (0.20 <= fraction <= 0.80):       {mixed:>4}   (AL should help — main bucket)")
    print(f"  All-cryptic  (fraction > 0.80):          {allc:>4}   (no anchors — AL may stall)")
    print(f"  total: {clean + mixed + allc}")
    # per-family Mixed counts, so we see where the usable Mixed pairs live
    print("  Mixed by family:", {fam: int(np.sum([(0.20 <= fr[TAU_MAIN] <= 0.80) for f, fr in rows if f == fam]))
                                  for fam in fams})
    if mixed < 15:
        print("  -> Mixed is tiny: Valentine has few 'mixed' schemas. Phase 2 should GENERATE mixed")
        print("     pairs via schema_corruptor (controlled cryptic fraction) rather than rely on Valentine.")
    else:
        print(f"  -> Mixed has {mixed} pairs: enough to run Phase 2 on the three buckets directly.")

    print("\nRead: pick the tau whose split gives a usable count in BOTH buckets (e.g. Cryptic-heavy")
    print(">= ~30-40 pairs), not 5. The per-family table shows where cryptic names concentrate.")


if __name__ == "__main__":
    main()
