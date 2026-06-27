"""
schema_corruptor.py — Генератор пар схем из реальной базы.

Реализует подход из Paper §22.4 / CHANGELOG §4 ("Schema Corruptor"):
  - Берём реальную схему как SOURCE.
  - Строим TARGET как искажённую копию: 40% FK обрывается,
    30% имён обфускируется, 15% дистрибуций сдвигается.
  - Gold — позиционное соответствие src[i] ↔ tgt[i] (кроме "no-match").
  - Bucket = тип искажения (clean/synonym/cryptic/shifted/cryptic_shift/no_match).

Применяется к BIRD Financial:
    sg = load_sqlite("financial.sqlite")
    pair = corrupt_schema(sg)
    src, tgt, gold, bucket = pair

Также поддерживает построение cross-schema пар для MIMIC→OMOP
через gold_mapping_file (OHDSI ETL-спецификация).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from real_schema_loader import Column, SchemaGraph, build_fk_adjacency


# ──────────────────────────────────────────────────────────────────────────────
# Schema Corruptor (self-alignment test)
# ──────────────────────────────────────────────────────────────────────────────

def corrupt_schema(
    sg: SchemaGraph,
    seed: int = 42,
    fk_drop_rate: float = 0.40,
    cryptic_rate: float = 0.30,
    shift_rate: float = 0.15,
    no_match_rate: float = 0.10,
) -> tuple[list[Column], list[Column], set, dict]:
    """
    Создаёт (src_cols, tgt_cols, gold, bucket) из реальной схемы.

    Ставки трансформации (sum ≤ 1.0, остаток = clean):
        cryptic_rate  — переименовать в f_NNNN (имя бесполезно, VDP нужен)
        shift_rate    — сдвинуть дистрибуцию numeric/date (VDP деградирует)
        no_match_rate — не добавлять в target ("src_only"; никогда не в gold)
        остаток       — clean (оба копируют без изменений)

    fk_drop_rate применяется к FK-рёбрам target отдельно.

    Параметры соответствуют CHANGELOG §4:
        "обрыв 40% FK + 30% мусорных имён"
    """
    rng = np.random.default_rng(seed)
    src_cols = sg.columns      # source = оригинал
    gold: set[tuple[str, str]] = set()
    bucket: dict[tuple[str, str], str] = {}
    tgt_cols: list[Column] = []
    cryptic_counter = [0]

    # FK-рёбра target после обрыва 40%
    fk_keep = [
        e for e in sg.fk_edges
        if rng.random() > fk_drop_rate
    ]

    for i, src_c in enumerate(src_cols):
        r = rng.random()

        # Решаем трансформацию
        if r < no_match_rate:
            # src_only — колонка не попадает в target; не в gold
            continue

        # Определяем бакет
        is_shiftable = src_c.dtype_hint in ("num", "date")

        if r < no_match_rate + cryptic_rate + shift_rate and is_shiftable:
            # cryptic_shift: и имя испорчено, и дистрибуция сдвинута
            tgt_name = f"f_{cryptic_counter[0]:04d}"
            cryptic_counter[0] += 1
            tgt_vals = _apply_shift(src_c.values, rng, src_c.dtype_hint)
            bkt = "cryptic_shift"

        elif r < no_match_rate + cryptic_rate:
            # cryptic: только имя испорчено
            tgt_name = f"f_{cryptic_counter[0]:04d}"
            cryptic_counter[0] += 1
            tgt_vals = list(src_c.values)
            bkt = "cryptic"

        elif r < no_match_rate + cryptic_rate + shift_rate and is_shiftable:
            # shifted: только дистрибуция сдвинута
            tgt_name = src_c.name
            tgt_vals = _apply_shift(src_c.values, rng, src_c.dtype_hint)
            bkt = "shifted"

        elif r < no_match_rate + cryptic_rate + shift_rate * 0.5:
            # synonym: camelCase / аббревиатура
            tgt_name = _synonym_name(src_c.name, rng)
            tgt_vals = list(src_c.values)
            bkt = "synonym"

        else:
            # clean: без изменений
            tgt_name = src_c.name
            tgt_vals = list(src_c.values)
            bkt = "clean"

        tgt_c = Column(
            id=f"T.{src_c.id}",
            table=src_c.table,
            name=tgt_name,
            concept=src_c.concept,
            values=tgt_vals,
            dtype_hint=src_c.dtype_hint,
            is_pk=src_c.is_pk,
            fk_target=src_c.fk_target if rng.random() > fk_drop_rate else None,
        )
        tgt_cols.append(tgt_c)
        gold.add((src_c.id, tgt_c.id))
        bucket[(src_c.id, tgt_c.id)] = bkt

    return src_cols, tgt_cols, gold, bucket


# ──────────────────────────────────────────────────────────────────────────────
# Cross-schema pair: MIMIC-III → OMOP CDM (по файлу маппинга)
# ──────────────────────────────────────────────────────────────────────────────

def mimic_omop_pair(
    src_sg: SchemaGraph,
    tgt_sg: SchemaGraph,
    mapping_file: str,
) -> tuple[list[Column], list[Column], set, dict]:
    """
    Строит пару (MIMIC-src, OMOP-tgt, gold, bucket) из файла ETL-маппинга OHDSI.

    mapping_file формат TSV (два столбца):
        mimic_table.mimic_col    omop_table.omop_col

    Публичный источник маппинга:
        https://github.com/OHDSI/ETL-CMS/blob/master/docs/mimic_omop_mapping.tsv
        (или аналог из вашей ETL-документации)

    gold = множество пар (src_col_id, tgt_col_id) из файла.
    bucket = все пары помечены "etl_mapping" (реальные FK-иерархические данные).

    Пары, у которых src или tgt не найден в загруженных схемах, пропускаются с
    предупреждением — неполная загрузка таблиц не ломает пайплайн.
    """
    src_index = src_sg.col_by_id()
    tgt_index = tgt_sg.col_by_id()
    gold: set[tuple[str, str]] = set()
    bucket: dict[tuple[str, str], str] = {}
    missing = 0

    with open(mapping_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            src_id, tgt_id = parts[0].strip(), parts[1].strip()
            if src_id not in src_index:
                missing += 1
                continue
            if tgt_id not in tgt_index:
                missing += 1
                continue
            gold.add((src_id, tgt_id))
            bucket[(src_id, tgt_id)] = "etl_mapping"

    # src_cols = только те, что встречаются в gold или имеют совпадение по таблице
    src_tables = {sid.split(".")[0] for sid, _ in gold}
    tgt_tables = {tid.split(".")[0] for _, tid in gold}
    src_cols = [c for c in src_sg.columns if c.table in src_tables]
    tgt_cols = [c for c in tgt_sg.columns if c.table in tgt_tables]

    if missing:
        print(f"[cross_schema_pair] {missing} строк маппинга пропущено "
              f"(колонки не загружены / имена расходятся).")
    print(f"  src_cols={len(src_cols)}, tgt_cols={len(tgt_cols)}, gold pairs={len(gold)}")
    return src_cols, tgt_cols, gold, bucket


# ──────────────────────────────────────────────────────────────────────────────
# Bird Financial: готовый набор пар через self-corruption
# ──────────────────────────────────────────────────────────────────────────────

BIRD_FINANCIAL_TABLES = [
    "account", "card", "client", "disp", "district", "loan", "order", "trans"
]

def bird_financial_pairs(
    sqlite_path: str,
    seeds: list[int],
    n_rows: int = 500,
    **corrupt_kwargs,
) -> list[dict]:
    """
    Генерирует список пар из BIRD financial для train/test split.

    Каждый seed порождает независимую (src, tgt, gold, bucket) через corrupt_schema
    с разным rng → разный набор обфускаций при той же структуре схемы.

    Пример:
        train_pairs = bird_financial_pairs("financial.sqlite",
                                           seeds=[11,22,33,44,55,66])
        test_pairs  = bird_financial_pairs("financial.sqlite",
                                           seeds=[101,202,303,404])
    """
    from real_schema_loader import load_sqlite, build_fk_adjacency
    from latent_relation_discovery import vdp_features

    sg = load_sqlite(sqlite_path, n_rows=n_rows, tables=BIRD_FINANCIAL_TABLES)

    pairs = []
    for seed in seeds:
        src, tgt, gold, bucket_map = corrupt_schema(sg, seed=seed, **corrupt_kwargs)

        src_fks = [(a, b) for a, b in sg.fk_edges
                   if any(a.startswith(c.table + ".") for c in src)
                   and any(b.startswith(c.table + ".") for c in src)]
        tgt_fks = [(f"T.{a}", f"T.{b}") for a, b in src_fks]

        adj_s = build_fk_adjacency(src, src_fks)
        adj_t = build_fk_adjacency(tgt, tgt_fks)
        feats_s, feats_t = vdp_features(src, tgt)

        gold_mask = _make_gold_mask(src, tgt, gold)

        pairs.append(dict(
            seed=seed, src=src, tgt=tgt, gold=gold, bucket=bucket_map,
            feats_s=feats_s, feats_t=feats_t,
            adj_s=adj_s, adj_t=adj_t,
            gold_mask=gold_mask,
        ))
        print(f"  seed={seed}: src={len(src)}, tgt={len(tgt)}, gold={len(gold)}, "
              f"buckets={set(bucket_map.values())}")
    return pairs


def _make_gold_mask(src, tgt, gold):
    import torch
    smap = {c.id: i for i, c in enumerate(src)}
    tmap = {c.id: j for j, c in enumerate(tgt)}
    mask = torch.zeros(len(src), len(tgt), dtype=torch.float64)
    for s_id, t_id in gold:
        if s_id in smap and t_id in tmap:
            mask[smap[s_id], tmap[t_id]] = 1.0
    return mask


# ──────────────────────────────────────────────────────────────────────────────
# Вспомогательные преобразования
# ──────────────────────────────────────────────────────────────────────────────

def _apply_shift(values: list, rng: np.random.Generator, dtype_hint: str) -> list:
    """Дистрибуционный сдвиг (unit change / date offset)."""
    if dtype_hint == "date":
        offset_years = int(rng.integers(2, 7))
        out = []
        for v in values:
            if v is None:
                out.append(None)
            else:
                try:
                    y, m, d = str(v).split("-")
                    out.append(f"{int(y)+offset_years:04d}-{m}-{d}")
                except Exception:
                    out.append(v)
        return out

    # Numeric: масштаб + смещение
    scale = float(rng.uniform(1.5, 3.0))
    shift = float(rng.normal(0, 500))
    out = []
    for v in values:
        if v is None:
            out.append(None)
        else:
            try:
                out.append(round(float(v) * scale + shift, 2))
            except (TypeError, ValueError):
                out.append(v)
    return out


def _synonym_name(name: str, rng: np.random.Generator) -> str:
    """camelCase или аббревиатура — частичное пересечение триграмм с оригиналом."""
    if rng.random() < 0.5:
        # camelCase
        return re.sub(r"_([a-z])", lambda m: m.group(1).upper(), name)
    else:
        # Аббревиатура: первые 3 символа каждого слова
        return "_".join(p[:3] for p in name.split("_"))
