"""
real_schema_loader.py — Загрузчик реальных схем для MVE v2.

Создаёт Column-объекты (hard_eval.Column-совместимые) из SQLite или PostgreSQL,
включая FK-граф для adjacency-матрицы глубиной 2–3, а не 1 как в синтетике.

Это ключевое требование CHANGELOG §4 ("Данные с реальной иерархией"):
  синтетика depth=1 (table→cols), BIRD financial depth≈2 (trans→account→district),
  MIMIC-OMOP depth≈3 — именно на этом Lorentz должен обогнать Euclidean.

Использование:
    # BIRD Financial (SQLite):
    schema = load_sqlite("financial.sqlite")
    print_schema_summary(schema)

    # MIMIC→OMOP (PostgreSQL):
    schema_src = load_postgres(mimic_dsn)
    schema_tgt = load_postgres(omop_dsn)
    pair = cross_schema_pair(schema_src, schema_tgt, gold_mapping)
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Column и SchemaGraph — тот же интерфейс, что в hard_eval, плюс FK-метаданные.
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Column:
    """Совместим с hard_eval.Column: те же поля id/table/name/concept/values."""
    id: str           # "table.column" — уникальный ключ в рамках одной базы
    table: str
    name: str
    concept: str      # для реальных схем = id (нет внешней метки)
    values: list = field(repr=False)
    dtype_hint: str = ""          # "num", "date", "id", "cat", "" — из PRAGMA/pg_type
    is_pk: bool = False
    fk_target: Optional[str] = None  # "other_table.other_col" если FK


@dataclass
class SchemaGraph:
    """Загруженная база: список Column + FK-рёбра."""
    db_name: str
    columns: list[Column]
    fk_edges: list[tuple[str, str]]   # (child_col_id, parent_col_id)

    def col_by_id(self) -> dict[str, Column]:
        return {c.id: c for c in self.columns}


# ──────────────────────────────────────────────────────────────────────────────
# 1. SQLite-загрузчик (BIRD Financial, Czech, любой .sqlite/.db)
# ──────────────────────────────────────────────────────────────────────────────

def load_sqlite(
    db_path: str,
    n_rows: int = 500,
    seed: int = 42,
    tables: Optional[list[str]] = None,
    exclude_tables: Optional[list[str]] = None,
) -> SchemaGraph:
    """
    Читает SQLite-базу, возвращает SchemaGraph.

    BIRD financial:
        schema = load_sqlite("path/to/financial.sqlite")
        # Таблицы: account, card, client, disp, district, loan, order, trans
        # FK-иерархия глубиной 2: trans→account→district

    Параметры:
        n_rows   — сколько строк семплировать на таблицу (для VDP-профиля)
        seed     — для воспроизводимости семплирования
        tables   — только эти таблицы (None = все)
        exclude_tables — исключить (логи, словари, служебные)
    """
    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Список таблиц
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    all_tables = [r[0] for r in cur.fetchall()]
    if tables:
        all_tables = [t for t in all_tables if t in tables]
    if exclude_tables:
        all_tables = [t for t in all_tables if t not in exclude_tables]

    columns: list[Column] = []
    fk_edges: list[tuple[str, str]] = []

    for table in all_tables:
        # FK-информация
        cur.execute(f'PRAGMA foreign_key_list("{table}")')
        fk_raw = cur.fetchall()
        # fk_raw: (id, seq, ref_table, from_col, to_col, ...)
        fk_map: dict[str, str] = {
            row[3]: f"{row[2]}.{row[4]}" for row in fk_raw
        }  # from_col → ref_table.to_col

        # Колонки
        cur.execute(f'PRAGMA table_info("{table}")')
        col_info = cur.fetchall()
        # (cid, name, type, notnull, dflt_value, pk)
        pk_cols = {row[1] for row in col_info if row[5]}

        # Семплирование значений
        cur.execute(f"SELECT COUNT(*) FROM \"{table}\"")
        total = cur.fetchone()[0]
        sample_n = min(n_rows, total)
        if total > n_rows:
            offset = int(rng.integers(0, max(1, total - n_rows)))
            cur.execute(f"SELECT * FROM \"{table}\" LIMIT {n_rows} OFFSET {offset}")
        else:
            cur.execute(f"SELECT * FROM \"{table}\"")
        rows = cur.fetchall()
        col_names = [desc[0] for desc in cur.description]

        for ci, col_name in enumerate(col_names):
            vals = [row[ci] for row in rows]
            col_type = col_info[ci][2].lower() if ci < len(col_info) else ""
            dtype_hint = _sqlite_type_hint(col_type, vals)
            col_id = f"{table}.{col_name}"

            col = Column(
                id=col_id,
                table=table,
                name=col_name,
                concept=col_id,   # реальный концепт неизвестен — заглушка
                values=vals,
                dtype_hint=dtype_hint,
                is_pk=(col_name in pk_cols),
                fk_target=fk_map.get(col_name),
            )
            columns.append(col)

            if col_name in fk_map:
                fk_edges.append((col_id, fk_map[col_name]))

    conn.close()
    return SchemaGraph(db_name=db_path, columns=columns, fk_edges=fk_edges)


def _sqlite_type_hint(type_str: str, vals: list) -> str:
    if "int" in type_str:
        return "num"
    if any(t in type_str for t in ("real", "float", "double", "numeric", "decimal")):
        return "num"
    if "date" in type_str or "time" in type_str:
        return "date"
    # Угадываем по значениям
    non_null = [v for v in vals if v is not None]
    if not non_null:
        return ""
    if all(isinstance(v, (int, float)) for v in non_null):
        return "num"
    return "cat"


# ──────────────────────────────────────────────────────────────────────────────
# 2. PostgreSQL-загрузчик (MIMIC-III, OMOP CDM)
# ──────────────────────────────────────────────────────────────────────────────

def load_postgres(
    dsn: str,
    schema: str = "public",
    n_rows: int = 500,
    seed: int = 42,
    tables: Optional[list[str]] = None,
    exclude_tables: Optional[list[str]] = None,
) -> SchemaGraph:
    """
    Читает PostgreSQL-схему (MIMIC-III, OMOP CDM, любой PG).

    Пример DSN: "host=localhost dbname=mimic user=postgres password=..."

    Требует: pip install psycopg2-binary
    """
    try:
        import psycopg2
    except ImportError:
        raise ImportError("pip install psycopg2-binary")

    rng = np.random.default_rng(seed)
    conn = psycopg2.connect(dsn)
    cur = conn.cursor()

    # Список таблиц
    cur.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = %s AND table_type = 'BASE TABLE' "
        "ORDER BY table_name",
        (schema,)
    )
    all_tables = [r[0] for r in cur.fetchall()]
    if tables:
        all_tables = [t for t in all_tables if t in tables]
    if exclude_tables:
        all_tables = [t for t in all_tables if t not in exclude_tables]

    # FK-граф
    cur.execute(
        """
        SELECT kcu.table_name, kcu.column_name,
               ccu.table_name AS ref_table, ccu.column_name AS ref_col
        FROM   information_schema.table_constraints AS tc
        JOIN   information_schema.key_column_usage  AS kcu
               ON tc.constraint_name = kcu.constraint_name
               AND tc.table_schema   = kcu.table_schema
        JOIN   information_schema.constraint_column_usage AS ccu
               ON ccu.constraint_name = tc.constraint_name
               AND ccu.table_schema   = tc.table_schema
        WHERE  tc.constraint_type = 'FOREIGN KEY'
        AND    tc.table_schema    = %s
        """,
        (schema,)
    )
    fk_raw = cur.fetchall()
    fk_edges = [
        (f"{t}.{c}", f"{rt}.{rc}") for t, c, rt, rc in fk_raw
    ]

    columns: list[Column] = []

    for table in all_tables:
        # Схема колонок
        cur.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position",
            (schema, table)
        )
        col_info = cur.fetchall()  # [(name, data_type), ...]

        # Семплирование
        cur.execute(f"SELECT COUNT(*) FROM {schema}.{table}")
        total = cur.fetchone()[0]
        if total == 0:
            continue
        sample_n = min(n_rows, total)
        offset = int(rng.integers(0, max(1, total - sample_n))) if total > n_rows else 0
        cur.execute(
            f"SELECT {', '.join(c[0] for c in col_info)} "
            f"FROM {schema}.{table} LIMIT %s OFFSET %s",
            (sample_n, offset)
        )
        rows = cur.fetchall()

        for ci, (col_name, data_type) in enumerate(col_info):
            vals = [row[ci] for row in rows]
            dtype_hint = _pg_type_hint(data_type)
            col_id = f"{table}.{col_name}"
            columns.append(Column(
                id=col_id, table=table, name=col_name,
                concept=col_id, values=vals,
                dtype_hint=dtype_hint,
            ))

    cur.close()
    conn.close()
    return SchemaGraph(db_name=schema, columns=columns, fk_edges=fk_edges)


def _pg_type_hint(pg_type: str) -> str:
    pg_type = pg_type.lower()
    if any(t in pg_type for t in ("int", "serial", "numeric", "decimal", "float", "double", "real")):
        return "num"
    if any(t in pg_type for t in ("date", "time", "timestamp", "interval")):
        return "date"
    return "cat"


# ──────────────────────────────────────────────────────────────────────────────
# 3. FK-aware adjacency (глубина 2+ vs depth=1 в run_core.build_adjacency)
# ──────────────────────────────────────────────────────────────────────────────

def build_fk_adjacency(cols: list[Column], fk_edges: list[tuple[str, str]]) -> torch.Tensor:
    """
    Row-нормализованная adjacency с FK-рёбрами.

    run_core.build_adjacency соединяет только колонки одной таблицы (depth=1).
    Здесь добавляем FK-рёбра → колонки смежных таблиц получают
    общий контекст (depth=2): trans.account_id ↔ account.account_id ↔ district.*

    Это КЛЮЧЕВОЕ отличие от синтетики: GCN видит иерархию, а не плоские блоки.
    Именно на ней гиперболическое вложение обязано показать Δ ≥ +0.10.
    """
    id_to_idx = {c.id: i for i, c in enumerate(cols)}
    n = len(cols)
    adj = torch.eye(n, dtype=torch.float64)

    # same-table рёбра (как в run_core)
    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            if i != j and ci.table == cj.table:
                adj[i, j] = 1.0

    # FK-рёбра: child_col ↔ parent_col (двунаправленные)
    for child_id, parent_id in fk_edges:
        if child_id in id_to_idx and parent_id in id_to_idx:
            ci, pi = id_to_idx[child_id], id_to_idx[parent_id]
            adj[ci, pi] = 1.0
            adj[pi, ci] = 1.0

    return adj / adj.sum(dim=1, keepdim=True).clamp(min=1.0)


# ──────────────────────────────────────────────────────────────────────────────
# 4. Утилиты
# ──────────────────────────────────────────────────────────────────────────────

def print_schema_summary(sg: SchemaGraph) -> None:
    tables = {}
    for c in sg.columns:
        tables.setdefault(c.table, []).append(c.name)
    print(f"\nSchema: {sg.db_name}")
    print(f"  Tables: {len(tables)}, Columns: {len(sg.columns)}, FK edges: {len(sg.fk_edges)}")
    for t, cols in sorted(tables.items()):
        fk_in = sum(1 for c, p in sg.fk_edges if c.startswith(f"{t}."))
        print(f"  {t:20s} ({len(cols):2d} cols, {fk_in} FK-out)")
    print()


def columns_for_tables(sg: SchemaGraph, table_list: list[str]) -> list[Column]:
    """Фильтр: взять только колонки указанных таблиц."""
    return [c for c in sg.columns if c.table in table_list]


def fk_edges_for_columns(sg: SchemaGraph, cols: list[Column]) -> list[tuple[str, str]]:
    """Оставить только FK-рёбра, у которых ОБА конца в cols."""
    ids = {c.id for c in cols}
    return [(a, b) for a, b in sg.fk_edges if a in ids and b in ids]
