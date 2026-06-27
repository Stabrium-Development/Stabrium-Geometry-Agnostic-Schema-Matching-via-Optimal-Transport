# hyperbolic_omop_test.py — последний честный тест гиперболики на ГЛУБОКОЙ клинической онтологии.
# Условие A (древесность) уже подтверждено δ-гиперболичностью HPO. Здесь — условие B:
# metric-direct задача (reconstruction is-a иерархии) на низкой размерности, Poincaré vs Euclidean.
import obonet, networkx as nx, numpy as np, torch, random, time
import geoopt
import os, urllib.request
random.seed(0); np.random.seed(0); torch.manual_seed(0)

HPO_PATH = "hp.obo"
HPO_URL = "https://purl.obolibrary.org/obo/hp.obo"
if not os.path.exists(HPO_PATH):
    print(f"hp.obo не найден — скачиваю с {HPO_URL} (~13 МБ, один раз)...")
    try:
        urllib.request.urlretrieve(HPO_URL, HPO_PATH)
        print("скачано.")
    except Exception as e:
        raise SystemExit(f"[не удалось скачать hp.obo: {e}]\n"
                         f"Скачай вручную:  wget {HPO_URL}\nи положи рядом со скриптом.")

print("грузим HPO, строим is_a-подграф с полной глубиной...")
g = obonet.read_obo(HPO_PATH)
H = nx.DiGraph()                                    # child -> parent
for u, v, k in g.edges(keys=True):
    if k == "is_a": H.add_edge(u, v)
root = [n for n in H.nodes if H.out_degree(n) == 0][0]
leaves = [n for n in H.nodes if H.in_degree(n) == 0]
random.shuffle(leaves)
keep = set()
for lf in leaves:                                   # листья + все предки до корня = сохраняем глубину
    keep |= nx.descendants(H, lf) | {lf}            # в H "вниз" = к корню
    if len(keep) >= 3000: break
keep.add(root)
S = H.subgraph(keep).copy()
nodes = list(S.nodes); idx = {n: i for i, n in enumerate(nodes)}; N = len(nodes)
edges = [(idx[u], idx[v]) for u, v in S.edges()]    # (child, parent) положительные пары
und = S.to_undirected()
depth = max(nx.single_source_shortest_path_length(und, root).values())
print(f"подграф: {N} узлов, {len(edges)} is_a-рёбер, глубина={depth}\n")

# negatives: для узла-ребёнка u — случайные НЕ-родители
parents = {}
for c, p in edges: parents.setdefault(c, set()).add(p)
def neg_sample(c, k):
    out = []
    while len(out) < k:
        j = random.randrange(N)
        if j != c and j not in parents.get(c, ()): out.append(j)
    return out

def train(manifold, dim, epochs=250, nneg=10, lr=0.1, burn_in=30):
    ball = manifold == "poincare"
    if ball:
        M = geoopt.PoincareBall()
        emb = geoopt.ManifoldParameter(M.expmap0(torch.randn(N, dim) * 1e-3), manifold=M)
        opt = geoopt.optim.RiemannianAdam([emb], lr=lr)
        dist = lambda a, b: M.dist(a, b)
    else:
        emb = torch.nn.Parameter(torch.randn(N, dim) * 1e-3)
        opt = torch.optim.Adam([emb], lr=lr)
        dist = lambda a, b: (a - b).norm(dim=-1)
    ec = torch.tensor([c for c, _ in edges]); ep = torch.tensor([p for _, p in edges])
    for ep_i in range(epochs):
        for grp in opt.param_groups:                                   # burn-in: lr/10 первые burn_in эпох
            grp["lr"] = lr * 0.1 if ep_i < burn_in else lr
        negs = torch.tensor([neg_sample(int(c), nneg) for c in ec])     # [E,nneg]
        opt.zero_grad()
        u = emb[ec]                                                     # [E,dim]
        dp = dist(u, emb[ep])                                           # [E] до родителя
        dn = dist(u.unsqueeze(1), emb[negs])                            # [E,nneg] до негативов
        logits = -torch.cat([dp.unsqueeze(1), dn], 1)                  # [E,1+nneg]
        loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(ec), dtype=torch.long))
        loss.backward(); opt.step()
    # --- reconstruction: ранг истинного родителя среди ВСЕХ узлов ---
    with torch.no_grad():
        E = emb.detach()
        ranks = []; APs = []
        for c, ps in parents.items():
            if ball:
                d = geoopt.PoincareBall().dist(E[c].unsqueeze(0), E).numpy()
            else:
                d = (E - E[c]).norm(dim=1).numpy()
            d[c] = 1e9
            order = np.argsort(d)
            pos = [np.where(order == p)[0][0] + 1 for p in ps]          # ранги родителей (1-based)
            ranks.append(min(pos))
            # average precision для набора родителей
            hits = 0; ap = 0.0
            for rk, o in enumerate(order, 1):
                if o in ps:
                    hits += 1; ap += hits / rk
                    if hits == len(ps): break
            APs.append(ap / len(ps))
    return float(np.mean(ranks)), float(np.median(ranks)), float(np.mean(APs))

print(f"{'geometry':12s}{'dim':>5s}{'mean_rank':>11s}{'med_rank':>10s}{'MAP':>8s}{'sec':>7s}")
results = {}
dims = [2, 3, 5, 10]
for dim in dims:
    for geo in ["euclidean", "poincare"]:
        t0 = time.time(); mr, md, mapv = train(geo, dim); dt = time.time() - t0
        results[(geo, dim)] = (mr, md, mapv)
        print(f"{geo:12s}{dim:>5d}{mr:>11.1f}{md:>10.0f}{mapv:>8.3f}{dt:>7.1f}")

print("\nИНТЕРПРЕТАЦИЯ (с burn-in, низкие dim — лучший шанс гиперболики):")
for dim in dims:
    e = results[("euclidean", dim)]; p = results[("poincare", dim)]
    win = "POINCARE" if p[2] > e[2] else "euclidean"
    print(f"  dim={dim}: MAP poincare={p[2]:.3f} vs euclidean={e[2]:.3f} "
          f"(Δ={p[2]-e[2]:+.3f}) → {win}")
print("\nГиперболика побеждает (особенно на низкой dim) → у неё есть реальный дом: OMOP vocabulary.")
print("Если ≈ Euclidean даже здесь (глубокая древесная онтология + metric-direct) → хоронить навсегда.")

# ---- РОБАСТНОСТЬ ПО СИДАМ (dim=5 — победа Poincaré; dim=10 — победа Euclidean) ----
def seed_check():
    print("\n=== робастность по 3 сидам ===")
    print(f"{'dim':>4s}{'seed':>6s}{'euc_MAP':>9s}{'poin_MAP':>10s}{'Δ':>8s}")
    for dim in [5, 10]:
        deltas=[]
        for sd in [1,2,3]:
            random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
            _,_,em=train('euclidean',dim)
            random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
            _,_,pm=train('poincare',dim)
            deltas.append(pm-em); print(f"{dim:>4d}{sd:>6d}{em:>9.3f}{pm:>10.3f}{pm-em:>+8.3f}")
        md = float(np.mean(deltas))
        verdict = "Poincaré стабильно лучше" if md > 0 else "Euclidean стабильно лучше"
        print(f"   dim={dim}: средняя Δ(poin-euc) по сидам = {md:+.3f}  ({'>' if md>0 else '<'}0 → {verdict})")
seed_check()
