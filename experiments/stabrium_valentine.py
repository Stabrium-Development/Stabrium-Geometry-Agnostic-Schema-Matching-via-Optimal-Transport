"""Stabrium как valentine BaseMatcher: content (lexical) + VDP-признаки (вкл. shift-инвариантные
skew/kurt) на плоской паре таблиц, без FK-графа, unsupervised. Метрики считаются нативным
valentine_match → get_metrics (идентично бейзлайнам)."""
import os, json, time, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
from valentine import valentine_match
from valentine.algorithms.base_matcher import BaseMatcher
from valentine.algorithms.match import Match
from real_schema_loader import Column
from latent_relation_discovery import vdp_features
from hard_eval import LexicalNameScorer
import argparse

class StabriumMatcher(BaseMatcher):
    def __init__(self, alpha=0.5, shift_invariant=True, ot=False, emit="dense", margin=0.05):
        self.alpha = alpha            # вес имени vs распределения
        self.si = shift_invariant     # вкл. skew/kurt (dim 11) или нет (dim 9)
        self.ot = ot                  # энтропийный OT на стоимости вместо сырой
        assert emit in ("dense", "mutual_top", "mutual_margin")
        self.emit = emit              # правило эмиссии = операционная точка P-R фронтира
        self.margin = float(margin)   # top1-top2 порог для mutual_margin
        self.content = LexicalNameScorer()
    def _cols(self, table):
        out = []
        for c in table.get_columns():
            out.append(Column(id=f"{table.name}.{c.name}", table=table.name, name=str(c.name),
                              concept=f"{table.name}.{c.name}", values=list(c.data), dtype_hint=""))
        return out
    def _sinkhorn(self, M, eps=0.05, it=50):
        K = -M / eps; f = np.zeros(M.shape[0]); g = np.zeros(M.shape[1])
        lp = np.log(np.full(M.shape[0], 1/M.shape[0])); lq = np.log(np.full(M.shape[1], 1/M.shape[1]))
        for _ in range(it):
            f = eps*(lp - _lse(K + (g/eps)[None,:], 1)); g = eps*(lq - _lse(K.T + (f/eps)[None,:], 1))
        return np.exp(K + (f/eps)[:,None] + (g/eps)[None,:])
    def get_matches(self, source_input, target_input):
        src, tgt = self._cols(source_input), self._cols(target_input)
        if not src or not tgt: return {}
        m_sem = np.asarray(self.content.cost(src, tgt), dtype=float)  # [ns,nt] in [0,1] (уже numpy)
        m_sem = np.nan_to_num(m_sem, nan=1.0, posinf=1.0, neginf=1.0)
        fs, ft = vdp_features(src, tgt)
        fs, ft = fs.cpu().numpy(), ft.cpu().numpy()
        fs = np.nan_to_num(fs, nan=0.0, posinf=0.0, neginf=0.0)        # inf/огромные значения → NaN в VDP
        ft = np.nan_to_num(ft, nan=0.0, posinf=0.0, neginf=0.0)
        if not self.si: fs, ft = fs[:, :9], ft[:, :9]                 # убрать skew/kurt
        d = np.linalg.norm(fs[:, None, :] - ft[None, :, :], axis=2)
        d = d / (d.max() + 1e-9)
        cost = self.alpha * m_sem + (1 - self.alpha) * d
        cost = np.nan_to_num(cost, nan=1.0, posinf=1.0, neginf=1.0)
        if self.ot:
            pi = self._sinkhorn(cost); score = pi / (pi.max() + 1e-12)
        else:
            score = 1.0 - cost
        score = np.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0)
        out = {}
        if self.emit == "dense":                              # full matrix (recall-max); valentine assigns
            for i, cs in enumerate(src):
                for j, ct in enumerate(tgt):
                    out.update(Match(target_input.name, ct.name, source_input.name, cs.name,
                                     float(score[i, j])).to_dict)
            return out
        row_best = score.argmax(1)                            # one-to-one mutual emission
        col_best = score.argmax(0)
        for i, cs in enumerate(src):
            j = int(row_best[i])
            if int(col_best[j]) != i:                         # not mutually best -> drop
                continue
            if self.emit == "mutual_margin" and score.shape[1] > 1:
                second = np.partition(score[i], -2)[-2]
                if score[i, j] - second < self.margin:        # not confident enough -> drop
                    continue
            out.update(Match(target_input.name, tgt[j].name, source_input.name, cs.name,
                             float(score[i, j])).to_dict)
        return out

def _lse(a, ax):
    m = a.max(axis=ax, keepdims=True); return (m + np.log(np.exp(a - m).sum(axis=ax, keepdims=True))).squeeze(ax)

def discover_pairs(data_dir):
    """Recursively find every folder holding a (source, target, mapping) triple. Works with the
    native Valentine layout FAMILY/TYPE/PAIR/<pair>_source.csv and with any extra nesting (e.g. a
    doubled top-level folder), and with a normalized source_table.csv/ground_truth.json layout."""
    import glob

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
            pairs.append((os.path.basename(root), s, t, g))
    return sorted(pairs)


def load_pair(src, tgt, gtf):
    import pandas as pd
    raw = json.load(open(gtf))
    matches = raw["matches"] if isinstance(raw, dict) and "matches" in raw else raw
    gt = [(m["source_column"], m["target_column"]) for m in matches]
    return pd.read_csv(src), pd.read_csv(tgt), gt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Reproduce the Stabrium Valentine leaderboard (Table 1 / LEADERBOARD.md).")
    ap.add_argument("--data", default="./Valentine-datasets",
                    help="root folder of the Valentine datasets (any nesting). Each scenario pair is a "
                         "folder with <pair>_source.csv, <pair>_target.csv, <pair>_mapping.json. "
                         "Zenodo DOI 10.5281/zenodo.5084605.")
    ap.add_argument("--out", default="valentine_all_results.json", help="results JSON output path")
    ap.add_argument("--baselines", default=None,
                    help="optional JSON of precomputed baseline results to merge into the output")
    ap.add_argument("--with-baselines", action="store_true",
                    help="also run the Valentine baselines (COMA schema+instance, JaccardDistance, "
                         "DistributionBased) on the SAME pairs and metrics. COMA requires Java (JRE).")
    ap.add_argument("--ablation", action="store_true",
                    help="instead of the three table operating points, run the five ablation configs "
                         "(name-only / VDP +/- skew-kurt / name+VDP / name+VDP+OT).")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(
            f"\n[data not found] '{args.data}' does not exist.\n"
            f"Download the Valentine datasets (Zenodo DOI 10.5281/zenodo.5084605) and unpack them, then\n"
            f"point --data at the unpacked root. See experiments/README.md.\n")

    pairs = discover_pairs(args.data)
    if not pairs:
        raise SystemExit(
            f"\n[no scenario pairs found under '{args.data}']\n"
            f"Expected, at any depth, folders each containing a triple:\n"
            f"  <pair>_source.csv  <pair>_target.csv  <pair>_mapping.json\n"
            f"(the native Valentine layout, Zenodo DOI 10.5281/zenodo.5084605). See experiments/README.md.\n")
    print(f"found {len(pairs)} scenario pairs under '{args.data}'")

    loaded = []                                    # load once, reuse across all configs
    for nm, s, t, g in pairs:
        try:
            loaded.append((nm, *load_pair(s, t, g)))
        except Exception as e:
            print(f"  skip {nm[:30]}: {str(e)[:50]}")
    if not loaded:
        raise SystemExit("[no readable pairs] all candidate folders failed to load. See experiments/README.md.")

    res = {}
    if args.baselines and os.path.exists(args.baselines):
        res = json.load(open(args.baselines))

    # Default: the three operating points of the canonical model (name+VDP+OT) = the leaderboard rows.
    CANON = dict(alpha=0.5, shift_invariant=True, ot=True)
    table_configs = {
        "Stabrium (dense)":         dict(**CANON, emit="dense"),
        "Stabrium (mutual-top)":    dict(**CANON, emit="mutual_top"),
        "Stabrium (mutual+margin)": dict(**CANON, emit="mutual_margin"),
    }
    ablation_configs = {                                       # research ablation (under --ablation)
        "Stabrium (name only)":        dict(alpha=1.0, shift_invariant=True),
        "Stabrium (VDP, no skew/kurt)": dict(alpha=0.0, shift_invariant=False),
        "Stabrium (VDP+skew/kurt)":    dict(alpha=0.0, shift_invariant=True),
        "Stabrium (name+VDP)":         dict(alpha=0.5, shift_invariant=True),
        "Stabrium (name+VDP+OT)":      dict(alpha=0.5, shift_invariant=True, ot=True),
    }
    configs = ablation_configs if args.ablation else table_configs
    for name, kw in configs.items():
        f1 = []; p = []; r = []; rg = []; t0 = time.time()
        for nm, ds, dt, gt in loaded:
            try:
                R = valentine_match([ds, dt], StabriumMatcher(**kw), ["source", "target"])
                m = R.get_metrics(gt)
                f1.append(m["F1Score"]); p.append(m["Precision"])
                r.append(m["Recall"]); rg.append(m["RecallAtSizeofGroundTruth"])
            except Exception as e:
                print(f"  {name} {nm[:22]} FAIL {str(e)[:55]}")
        if f1:
            res[name] = dict(F1=float(np.mean(f1)), Recall=float(np.mean(r)),
                             Precision=float(np.mean(p)), RecallAtGT=float(np.mean(rg)),
                             n=len(f1), sec=time.time() - t0)
            print(f"{name:30s} F1={np.mean(f1):.3f} P={np.mean(p):.3f} R={np.mean(r):.3f} "
                  f"R@GT={np.mean(rg):.3f} ({len(f1)}/{len(loaded)})")

    if args.with_baselines:
        try:
            from valentine.algorithms import Coma, JaccardDistanceMatcher, DistributionBased
        except Exception as e:
            raise SystemExit(f"[--with-baselines] cannot import valentine algorithms: {e}\n"
                             f"Install the benchmark extra:  pip install valentine")
        baselines = {                                          # same names as LEADERBOARD.md
            "COMA (schema+instance)": lambda: Coma(use_instances=True),
            "JaccardDistance":        lambda: JaccardDistanceMatcher(),
            "DistributionBased":      lambda: DistributionBased(),
        }
        print("\n-- baselines on the same pairs (metrics via valentine, apples-to-apples) --")
        for name, make in baselines.items():
            f1 = []; p = []; r = []; rg = []; t0 = time.time(); fails = 0
            for nm, ds, dt, gt in loaded:
                try:
                    R = valentine_match([ds, dt], make(), ["source", "target"])
                    m = R.get_metrics(gt)
                    f1.append(m["F1Score"]); p.append(m["Precision"])
                    r.append(m["Recall"]); rg.append(m["RecallAtSizeofGroundTruth"])
                except Exception as e:
                    fails += 1
                    if fails <= 2:
                        print(f"  {name} {nm[:22]} FAIL {str(e)[:55]}")
            if f1:
                res[name] = dict(F1=float(np.mean(f1)), Recall=float(np.mean(r)),
                                 Precision=float(np.mean(p)), RecallAtGT=float(np.mean(rg)),
                                 n=len(f1), sec=time.time() - t0)
                print(f"{name:30s} F1={np.mean(f1):.3f} P={np.mean(p):.3f} R={np.mean(r):.3f} "
                      f"R@GT={np.mean(rg):.3f} ({len(f1)}/{len(loaded)})")
            else:
                hint = " (COMA needs Java — install a JRE)" if name.startswith("COMA") else ""
                print(f"{name:30s} -- all {fails} pairs failed{hint}")

    json.dump(res, open(args.out, "w"), indent=2)
    print(f"\nsaved {args.out}")
