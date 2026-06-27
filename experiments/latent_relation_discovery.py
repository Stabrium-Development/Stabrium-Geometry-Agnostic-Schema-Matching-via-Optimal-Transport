#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stabrium HSA — Latent Relation Discovery Engine
Module: latent_relation_discovery.py
Compliance: Paper v2.2 (§3.5 OOD Ceilings, §4 Morphism Factorization, §22.2 Bit-Determinism)
"""

import logging
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import geoopt

# Настройка журналирования в соответствии со стандартами ELS (Audit Log)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Stabrium.LatentRelation")


# ─── Hyperbolic Linear (replaces missing geoopt.nn.MobiusLinear) ──────────────

class HyperbolicLinear(nn.Module):
    """
    Гиперболический линейный слой на модели Пуанкаре.
    Алгоритм: projx → log₀ → nn.Linear → exp₀.
    Заменяет geoopt.nn.MobiusLinear, которого нет в стандартном geoopt ≥ 0.5.
    """
    def __init__(self, in_features: int, out_features: int, manifold: geoopt.manifolds.PoincareBall):
        super().__init__()
        self.manifold = manifold
        self.linear   = nn.Linear(in_features, out_features, bias=False)
        nn.init.kaiming_uniform_(self.linear.weight, a=math.sqrt(5))

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x   = self.manifold.projx(x.float())   # snap to open ball
        tan = self.manifold.logmap0(x)          # → tangent space at origin
        out = self.linear(tan)                  # Euclidean linear transform
        return self.manifold.expmap0(out)       # → back onto manifold


# ─── Product HGCN Layer ───────────────────────────────────────────────────────

class ProductHGCNLayer(nn.Module):
    """
    Один слой GCN на произведении многообразий (Poincaré × ℝ × S^d).
    Принимает конкатенированный тензор x: (n, dim_h + dim_e + dim_s).
    Возвращает конкатенированный тензор той же формы.
    """
    def __init__(self, in_dims: dict, out_dims: dict, manifold: geoopt.manifolds.ProductManifold):
        super().__init__()
        self.manifold = manifold
        self._h_in = in_dims['h']
        self._e_in = in_dims['e']
        self._s_in = in_dims['s']

        # FIX: используем HyperbolicLinear вместо несуществующего geoopt.nn.MobiusLinear
        self.lin_h = HyperbolicLinear(in_dims['h'], out_dims['h'], manifold=manifold.manifolds[0])
        self.lin_e = nn.Linear(in_dims['e'], out_dims['e'])
        self.lin_s = nn.Linear(in_dims['s'], out_dims['s'])

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # FIX: принимает tensor, а не dict; возвращает единый tensor (не тройку).
        # Используем @ вместо torch.spmm — работает как с плотными, так и с разреженными adj.
        x_h, x_e, x_s = torch.split(x, [self._h_in, self._e_in, self._s_in], dim=1)

        h_out = self.manifold.manifolds[0].projx(adj @ self.lin_h(x_h))
        e_out = adj @ self.lin_e(x_e)
        s_out = self.manifold.manifolds[2].projx(adj @ self.lin_s(x_s))

        return torch.cat([h_out, e_out, s_out], dim=1)


@dataclass(frozen=True)
class ProductManifoldSpec:
    """
    Геометрический контракт Stabrium HSA.
    Обеспечивает валидацию OOD-потолков размерностей на этапе компиляции графа.
    """
    d_h: int  # Гиперболическая размерность H^d (8 <= d_h <= 32)
    d_e: int  # Евклидова размерность R^d     (0 <= d_e <= 16)
    d_s: int  # Сферическая размерность S^d    (0 <= d_s <= 8)

    def __post_init__(self):
        # Жесткие ограничения против переобучения под топологию графа (Paper §3.5)
        assert 8 <= self.d_h <= 32, f"Критическое нарушение: d_h={self.d_h} выходит за лимит [8, 32]"
        assert 0 <= self.d_e <= 16, f"Критическое нарушение: d_e={self.d_e} выходит за лимит [0, 16]"
        assert 0 <= self.d_s <= 8,  f"Критическое нарушение: d_s={self.d_s} выходит за лимит [0, 8]"

    @property
    def total_dim(self) -> int:
        # +1 для временной координаты x_0 в модели Лоренца (гиперболоид)
        # +1 для эмбиентного пространства вложенной сферы S^d
        s_dim = (self.d_s + 1) if self.d_s > 0 else 0
        return (self.d_h + 1) + self.d_e + s_dim

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Мандаторное разделение компонентов вектора без утечки градиентов между пространствами."""
        assert x.shape[-1] == self.total_dim, \
            f"Mismatched dimension: ожидалось {self.total_dim}, получено {x.shape[-1]}"
        h_end = self.d_h + 1
        e_end = h_end + self.d_e
        return x[..., :h_end], x[..., h_end:e_end], x[..., e_end:]

    def concat(self, h: torch.Tensor, e: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Безопасная рекомбинация преобразованных слоев многообразия."""
        return torch.cat([h, e, s], dim=-1)


class CompositeMorphism(nn.Module):
    """
    Φ_r = (Λ_r, A_r, t_r, R_r) — оператор преобразования сущностей на Product Manifold.
    Блокирует уязвимость 'Morphism Operator Factorization Leak'.
    """
    def __init__(self, spec: ProductManifoldSpec, name: str):
        super().__init__()
        self.spec = spec
        self.name = name
        
        # Вся инициализация строго на float64 для обеспечения побитового State Replay
        self.Lambda = nn.Parameter(torch.eye(spec.d_h + 1, dtype=torch.float64))
        
        if spec.d_e > 0:
            self.A = nn.Parameter(torch.eye(spec.d_e, dtype=torch.float64))
            self.t = nn.Parameter(torch.zeros(spec.d_e, dtype=torch.float64))
        else:
            self.register_parameter('A', None)
            self.register_parameter('t', None)
            
        if spec.d_s > 0:
            self.R = nn.Parameter(torch.eye(spec.d_s + 1, dtype=torch.float64))
        else:
            self.register_parameter('R', None)

    def _safe_lorentz_projection(self, x: torch.Tensor) -> torch.Tensor:
        """Проекция SafeProjectionLayer: принудительное удержание на гиперболоиде <x,x>_L = -1."""
        narrowed = x[..., 1:]
        x0 = torch.sqrt(1.0 + torch.sum(narrowed ** 2, dim=-1, keepdim=True))
        return torch.cat([x0, narrowed], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float64:
            x = x.to(torch.float64)

        x_h, x_e, x_s = self.spec.split(x)

        # Lorentz Boost (умножение справа через транспонирование для батч-безопасности)
        y_h_raw = x_h @ self.Lambda.T
        y_h = self._safe_lorentz_projection(y_h_raw)

        # Евклидово аффинное преобразование
        if self.spec.d_e > 0:
            y_e = (x_e @ self.A.T) + self.t
        else:
            y_e = x_e

        # Сферическое вращение с сохранением нормы S^d
        if self.spec.d_s > 0:
            y_s_raw = x_s @ self.R.T
            y_s = y_s_raw / (y_s_raw.norm(dim=-1, keepdim=True) + 1e-15)
        else:
            y_s = x_s

        return self.spec.concat(y_h, y_e, y_s)

    def enforce_constraints(self):
        """Регуляризация геометрии (Minkowski Gram-Schmidt + QR-декомпозиция)."""
        with torch.no_grad():
            if self.A is not None:
                q, _ = torch.linalg.qr(self.A)
                self.A.copy_(q)
                
            if self.R is not None:
                q, _ = torch.linalg.qr(self.R)
                self.R.copy_(q)
                
            dim_l = self.Lambda.shape[0]
            V = self.Lambda.clone()
            for i in range(dim_l):
                ui = V[:, i].clone()
                for j in range(i):
                    uj = V[:, j]
                    inner_prod = -ui[0] * uj[0] + torch.dot(ui[1:], uj[1:])
                    norm_j = -uj[0]**2 + torch.dot(uj[1:], uj[1:])
                    ui = ui - (inner_prod / (norm_j + 1e-15)) * uj
                
                v_norm_sq = -ui[0]**2 + torch.dot(ui[1:], ui[1:])
                if i == 0 and ui[0] < 0:
                    ui = -ui
                    
                scale = torch.sqrt(torch.abs(v_norm_sq) + 1e-15)
                V[:, i] = ui / scale
                
            self.Lambda.copy_(V)


class ProductManifoldDistance(nn.Module):
    """Вычислительное ядро неевклидовых расстояний на многообразии произведений."""
    def __init__(self, spec: ProductManifoldSpec):
        super().__init__()
        self.spec = spec

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_h, x_e, x_s = self.spec.split(x)
        y_h, y_e, y_s = self.spec.split(y)

        # 1. Гиперболическая дистанция Лоренца
        minkowski_dot = -x_h[..., 0] * y_h[..., 0] + torch.sum(x_h[..., 1:] * y_h[..., 1:], dim=-1)
        cosh_dist = torch.clamp(-minkowski_dot, min=1.0 + 1e-15)
        dist_h = torch.acosh(cosh_dist)

        # 2. Евклидова дистанция
        dist_e = torch.tensor(0.0, dtype=torch.float64, device=x.device)
        if self.spec.d_e > 0:
            dist_e = torch.norm(x_e - y_e, p=2, dim=-1)

        # 3. Сферическая дистанция
        dist_s = torch.tensor(0.0, dtype=torch.float64, device=x.device)
        if self.spec.d_s > 0:
            cos_sim = torch.sum(x_s * y_s, dim=-1)
            dist_s = torch.acos(torch.clamp(cos_sim, min=-1.0 + 1e-15, max=1.0 - 1e-15))

        return dist_h + dist_e + dist_s


class LatentRelationDiscovery(nn.Module):
    """Основной модуль обнаружения скрытых связей Stabrium."""
    def __init__(self, spec: ProductManifoldSpec, relation_names: list[str]):
        super().__init__()
        self.spec = spec
        self.distance_kernel = ProductManifoldDistance(spec)
        self.morphisms = nn.ModuleDict({
            rel: CompositeMorphism(spec, name=rel) for rel in relation_names
        })

    def score(self, source_nodes: torch.Tensor, relation_name: str, target_nodes: torch.Tensor) -> torch.Tensor:
        assert relation_name in self.morphisms, f"Неизвестный тип бизнес-морфизма: {relation_name}"
        transformed_source = self.morphisms[relation_name](source_nodes)
        return self.distance_kernel(transformed_source, target_nodes)

    def enforce_all_constraints(self):
        for morphism in self.morphisms.values():
            morphism.enforce_constraints()


def build_schema_graph(nodes_metadata, spec=None, seed: int = 42):
    """Контентные узловые признаки из VDP-профилей значений колонок.

    КЛЮЧЕВОЕ ОТЛИЧИЕ ОТ MVE v1:
      Раньше для списка колонок генерировались torch.randn-фичи под фиксированный seed.
      Из-за torch.manual_seed(seed) перед каждым вызовом узел i источника и узел i цели
      получали ИДЕНТИЧНЫЕ случайные векторы — структурный канал кодировал ответ через
      выравнивание индексов, а не через содержимое схемы. На перестановке порядка колонок
      цели сигнал падал до случайного (1/N). Это была утечка меток.

      Теперь признаки строятся из value-distribution profile (VDP) каждой колонки:
      доли numeric/date/id, null-ratio, uniqueness, log-кардинальность, статистики значений.
      Признак колонки зависит ТОЛЬКО от её собственных значений и НЕ зависит от позиции —
      функция permutation-equivariant. Тот же концепт -> те же признаки, где бы он ни стоял.

    Поведение по входу:
      - torch.Tensor  -> возвращается как есть (путь предвычисленных эмбеддингов, Scenario A).
      - список Column -> (n, 9) сырых VDP-признаков (без межсторонней стандартизации;
        для общей шкалы src+tgt используйте vdp_features(src, tgt)).
    """
    if isinstance(nodes_metadata, torch.Tensor):
        return nodes_metadata.to(torch.float64)

    from hard_eval import profile_column  # локальный импорт: без циклов на уровне модуля
    rows = []
    for c in nodes_metadata:
        p = profile_column(c)
        rows.append([
            p["is_numeric"], p["is_date"], p["is_id"], p["null_ratio"], p["uniqueness"],
            p["log_card"], p["num_mean"], p["num_std"], p["str_len_mean"],
        ])
    feats = torch.tensor(rows, dtype=torch.float64)
    logger.info(
        f"[MVE Bridge] VDP-признаки схемы: {feats.shape[0]} узлов x {feats.shape[1]} "
        f"контентных фичей (permutation-equivariant, без seed-утечки)."
    )
    return feats


# Размерность сырого VDP-вектора из build_schema_graph (5 bounded + 4 unbounded).
VDP_FEATURE_DIM = 11   # 5 bounded + 6 unbounded (вкл. shift-инвариантные num_skew/num_kurt)


def vdp_features(src_cols, tgt_cols):
    """VDP-признаки src и tgt с ОБЩЕЙ стандартизацией (fit на объединении src+tgt).

    Возвращает (S, T): тензоры (n_src, 9) и (n_tgt, 9) в float64.
    Стандартизация симметрична относительно сторон и НЕ зависит от меток — утечки нет.
    Это основной путь для structural-канала в run_core.
    """
    from hard_eval import build_vdp_matrix
    S, T = build_vdp_matrix(src_cols, tgt_cols)  # numpy (n,11), общая шкала
    assert S.shape[1] == VDP_FEATURE_DIM, f"VDP dim {S.shape[1]} != VDP_FEATURE_DIM {VDP_FEATURE_DIM}"
    return (torch.as_tensor(S, dtype=torch.float64),
            torch.as_tensor(T, dtype=torch.float64))


# ─── Schema Graph Model ───────────────────────────────────────────────────────

class SchemaGraphModel(nn.Module):
    """2-слойный residual GCN поверх КОНТЕНТНЫХ VDP-признаков.

    Вход:
        feats : (n, in_dim)  — VDP-признаки из vdp_features / build_schema_graph
        adj   : (n, n)       — row-нормализованная матрица смежности (блоки по таблицам)
    Выход:
        (n, out_dim)         — внутренние координаты product-manifold (raw_dim из spec).
                               Подъём на гиперболоид и нормировка на сферу — в geometry_scorers.

    Параметры разделяются между ВСЕМИ парами схем -> модель учит ОБЩЕЕ отображение
    VDP -> геометрия и проверяется на held-out парах (см. run_core), а не запоминает индексы.
    """

    def __init__(self, in_dim: int, out_dim: int, hidden=None):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        hidden = hidden or max(2 * out_dim, 32)

        # Проекция контентных признаков в координаты многообразия.
        self.proj = nn.Linear(in_dim, out_dim)
        self.conv1 = nn.Linear(out_dim, hidden, bias=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = nn.Linear(hidden, out_dim, bias=True)
        self.norm2 = nn.LayerNorm(out_dim)

        # Малая инициализация второго слоя: старт около спроецированных признаков
        # (не нулевой residual, т.к. структура теперь несёт реальный сигнал).
        nn.init.xavier_uniform_(self.conv2.weight, gain=0.1)
        nn.init.zeros_(self.conv2.bias)
        self.double()   # FP64 целиком: согласовано с §numerical-stability и убирает
                        # перестановочный дрейф ~1e-7 (float32) -> ~1e-15 в perm-тесте

    def forward(self, feats: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = self.proj(feats.double())                    # (n, out_dim), float64
        adj = adj.to(x.dtype)                            # выравниваем dtype для matmul
        h = torch.relu(self.norm1(self.conv1(adj @ x)))
        h = self.norm2(self.conv2(adj @ h))
        return x + h



# =====================================================================
# Контрольно-проверочный рантайм (CI-тест)
# =====================================================================
if __name__ == "__main__":
    logger.info("Инициализация контрольного прогона LatentRelationDiscovery...")
    test_spec = ProductManifoldSpec(d_h=16, d_e=8, d_s=4)
    relations = ["triggers", "owns", "binds"]
    model = LatentRelationDiscovery(test_spec, relations)
    
    # Имитируем уже спроецированные на multi-manifold эмбеддинги (passthrough-путь).
    mock_embeddings = torch.randn(5, test_spec.total_dim, dtype=torch.float64)

    # build_schema_graph для тензора возвращает его как есть (Scenario A).
    src_nodes = build_schema_graph(mock_embeddings, spec=test_spec)
    tgt_nodes = build_schema_graph(mock_embeddings, spec=test_spec)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    
    scores = model.score(src_nodes, "triggers", tgt_nodes)
    loss = scores.mean()
    loss.backward()
    optimizer.step()
    model.enforce_all_constraints()
    
    logger.info(f"CI Самотестирование завершено успешно. Loss: {loss.item():.4f}")